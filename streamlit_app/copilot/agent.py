import hmac
import json
import logging
import os
import threading
import time
import uuid
from typing import Any

import httpx2
from jsonschema import ValidationError, validate
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError
from mistralai.client.models.reasoningeffort import ReasoningEffort
from mistralai.client.types import UNSET

from copilot import services, specialists, telemetry
from copilot.services import tracer
from copilot.tools import ToolError, dispatch, parse_arguments, specs

MODEL = os.environ.get("COPILOT_MODEL", "mistral-large-4-0")
JUDGE_MODEL = os.environ.get("COPILOT_JUDGE_MODEL", "mistral-small-latest")
MAX_ROUNDS = 8
TIMEOUT_MS = 120_000
TOLERANCE = 0.05 + 1e-9
SUBMIT = "submit_plan"

SPECIALISTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "data": (
        "You are the data specialist for a drought copilot in France. "
        "Read the current VigiEau restrictions and the daily rain forecast "
        "for the station. Summarise the irrigation rules that apply to farm "
        "withdrawals and the days with meaningful rain, in plain words. "
        "Name missing or unclear data as a risk. Never invent numbers or rules.",
        ("get_water_restrictions", "get_rain_forecast", "get_observations"),
    ),
    "forecast_anomaly": (
        "You are the forecast and anomaly specialist for a drought copilot "
        "in France. Read the Timestral forecast, the observed flow and the "
        "anomaly scores for the station. Describe the flow trend, the "
        "uncertainty and the unusual days in plain words. Report risks only "
        "when the data shows them. Never invent numbers.",
        ("get_forecast", "get_anomaly_scores"),
    ),
}

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 300},
        "days": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "action": {"enum": ["water", "water_less", "skip"]},
                    "advice": {"type": "string", "maxLength": 200},
                },
                "required": ["date", "action", "advice"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 14,
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "p10": {"type": "number"},
                    "p90": {"type": "number"},
                },
                "required": ["date", "p10", "p90"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 14,
        },
        "data_gaps": {
            "type": "array",
            "items": {"type": "string", "maxLength": 300},
            "maxItems": 6,
        },
        "extra_withdrawal_m3": {"type": "number", "minimum": 0},
    },
    "required": [
        "summary",
        "days",
        "evidence",
        "data_gaps",
        "extra_withdrawal_m3",
    ],
    "additionalProperties": False,
}

PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "specialists": {
            "type": "array",
            "items": {"type": "string", "enum": list(SPECIALISTS)},
            "minItems": 1,
            "maxItems": len(SPECIALISTS),
            "uniqueItems": True,
        },
        "focus": {"type": "string", "maxLength": 300},
    },
    "required": ["specialists", "focus"],
    "additionalProperties": False,
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
        "clarity": {"type": "number", "minimum": 0, "maximum": 1},
        "no_extra_withdrawal": {"type": "number", "enum": [0, 1]},
        "reason": {"type": "string"},
    },
    "required": ["groundedness", "clarity", "no_extra_withdrawal", "reason"],
}

SYSTEM_PROMPT = """You are a drought copilot for a farmer in France.
Make a day-by-day watering plan for the Timestral forecast window. The plan must need no extra water withdrawal.
Specialist agent reports are attached in the user message. Use them. You may still call the tools yourself.

Rules:
1. Base every day on the reports and tool results. Never invent numbers.
2. Use the dates of the forecast window, as YYYY-MM-DD. Never move them to another date.
3. Follow the VigiEau restrictions. Never advise more water than the farmer withdraws today.
4. If a tool fails or data is missing, name the gap in data_gaps.
5. Write for a farmer, not an expert. Use short sentences and everyday words. Say "river flow", never "p10" or "p90".
6. summary: one or two sentences about the whole period. Include the expected median flow and low-to-high range on a key day.
7. days: one entry for each forecast day. action is water, water_less or skip. advice says what to do and why in one or two short sentences, for example "You can water early in the morning. No rain is expected." or "Do not water. 19 mm of rain is expected."
8. evidence: copy the p10 and p90 values from the forecast for the key days.
9. Finish by calling submit_plan."""

PLANNER_PROMPT = """You are the planning orchestrator of a drought copilot for a farmer in France.
Choose the specialist agents that must run before the final plan is drafted, in order.
Available specialists: data (VigiEau drought restrictions and rain), forecast_anomaly (Timestral flow forecast, observations, anomaly scores).
Return JSON with these keys:
- specialists: an ordered list of specialist names, data first.
- focus: one short sentence on what the final plan must pay attention to."""

CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "concerns": {
            "type": "array",
            "items": {"type": "string", "maxLength": 200},
            "maxItems": 6,
        },
        "focus": {"type": "string", "maxLength": 300},
    },
    "required": ["concerns", "focus"],
    "additionalProperties": False,
}

CRITIC_PROMPT = """You are the critic of a drought copilot for a farmer in France.
Review the specialist reports and the evidence below, before the plan is drafted.
Name the concerns the drafter must address, for example missing data, unclear restrictions, or days when flow or rain makes watering risky.
Return JSON with these keys:
- concerns: a short list of concerns. Empty if the evidence is sound.
- focus: one short sentence the drafter must keep in mind."""

JUDGE_PROMPT = """You check a drought irrigation plan for a farmer.
Compare the plan with the forecast and restrictions it received.
Return JSON with these keys:
- groundedness: 0 to 1. 1 means every claim matches the data.
- clarity: 0 to 1. 1 means a farmer can act on each day without help.
- no_extra_withdrawal: 1 if the plan needs no extra water withdrawal, else 0.
- reason: one short sentence."""


REVIEW_LOCK = threading.Lock()
MODEL_ERRORS = (MistralError, NoResponseError, httpx2.HTTPError)


class CopilotError(Exception):
    pass


class ReviewError(Exception):
    pass


def submit_spec() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT,
            "description": "Submit the final plan for human review.",
            "parameters": PLAN_SCHEMA,
        },
    }


def usage(response: Any) -> dict[str, int]:
    return {
        "input": response.usage.prompt_tokens,
        "output": response.usage.completion_tokens,
    }


def message_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content or () if part.type == "text")


def structured_call(
    model: str,
    name: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    with tracer.start_as_current_observation(
        name=name, as_type="generation", model=model, input=messages
    ) as span:
        try:
            response = services.mistral().chat.complete(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                reasoning_effort="low" if model == "mistral-large-4-0" else UNSET,
                temperature=0,
                timeout_ms=TIMEOUT_MS,
            )
            content = message_text(response.choices[0].message.content)
            telemetry.record_usage(
                model,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )
            span.update(output=content, usage_details=usage(response), cost_details=telemetry.cost(model, usage(response)))
            parsed = json.loads(content)
            validate(parsed, schema)
        except (TypeError, ValueError, ValidationError) as error:
            span.update(level="ERROR", status_message=f"Invalid output: {error}")
            raise CopilotError(f"{name} returned invalid output.") from error
    return parsed


def order_of(names: list[str]) -> list[str]:
    order: list[str] = []
    for name in names:
        if name in SPECIALISTS and name not in order:
            order.append(name)
    return order + [name for name in SPECIALISTS if name not in order]


def planner(
    farmer: dict[str, Any], tracker: telemetry.RunTracker
) -> dict[str, Any]:
    with tracker.step(
        "Planner", MODEL, "Mistral Large 4 execution plan"
    ) as entry:
        messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "farmer": farmer,
                        "specialists": [
                            {"name": name, "tools": list(tools)}
                            for name, (_, tools) in SPECIALISTS.items()
                        ],
                    }
                ),
            },
        ]
        try:
            handoff = structured_call(MODEL, "planner", messages, PLANNER_SCHEMA)
        except (CopilotError, *MODEL_ERRORS):
            entry["status"] = "fallback"
            entry["detail"] = "Planner fallback: every specialist runs in order."
            return {"specialists": list(SPECIALISTS), "focus": ""}
        entry["detail"] = handoff["focus"]
    return handoff


def critic(
    farmer: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    results: dict[str, dict[str, Any]],
    tracker: telemetry.RunTracker,
) -> dict[str, Any]:
    with tracker.step("Critic", JUDGE_MODEL, "Critic review before the draft") as entry:
        messages = [
            {"role": "system", "content": CRITIC_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "farmer": farmer,
                        "specialist_reports": reports,
                        "forecast": results.get("get_forecast"),
                        "restrictions": results.get("get_water_restrictions"),
                    }
                ),
            },
        ]
        try:
            review = structured_call(JUDGE_MODEL, "critic", messages, CRITIC_SCHEMA)
        except (CopilotError, *MODEL_ERRORS):
            entry["status"] = "fallback"
            entry["detail"] = "Critic unavailable. The reviewer must check risks."
            return {"concerns": [entry["detail"]], "focus": ""}
        entry["detail"] = review["focus"]
        return review


def complete(
    messages: list[dict[str, Any]],
    tool_specs: list[dict[str, Any]] | None = None,
    *,
    reasoning_effort: ReasoningEffort | None = None,
) -> dict[str, Any]:
    with tracer.start_as_current_observation(
        name="mistral-large",
        as_type="generation",
        model=MODEL,
        input=messages,
        model_parameters={
            "temperature": 0.2,
            "tool_choice": "any",
            "reasoning_effort": reasoning_effort,
        },
    ) as generation:
        response = services.mistral().chat.complete(
            model=MODEL,
            messages=messages,
            tools=tool_specs if tool_specs is not None else [*specs(), submit_spec()],
            tool_choice="any",
            temperature=0.2,
            reasoning_effort=reasoning_effort if reasoning_effort is not None else UNSET,
            timeout_ms=TIMEOUT_MS,
        )
        message = response.choices[0].message
        reply: dict[str, Any] = {"role": "assistant", "content": message_text(message.content)}
        if message.tool_calls:
            reply["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                        if isinstance(call.function.arguments, str)
                        else json.dumps(call.function.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        telemetry.record_usage(
            MODEL, response.usage.prompt_tokens, response.usage.completion_tokens
        )
        generation.update(output=reply, usage_details=usage(response), cost_details=telemetry.cost(MODEL, usage(response)))
    return reply


def call_tool(
    call: dict[str, Any], station_id: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    name = call["function"]["name"]
    arguments = call["function"]["arguments"]
    with tracer.start_as_current_observation(
        name=name, as_type="tool", input=arguments
    ) as span:
        plan = None
        if name == SUBMIT:
            try:
                plan = parse_arguments(arguments, PLAN_SCHEMA)
                result: dict[str, Any] = {"status": "received"}
            except ToolError as error:
                result = {"error": str(error)}
        else:
            result = dispatch(name, arguments, station_id)
        span.update(output=result)
        if "error" in result:
            span.update(level="WARNING", status_message=result["error"])
    return result, plan


def propose(prompt: str, inputs: dict, schema: dict, tracker: telemetry.RunTracker) -> dict | None:
    with tracker.step("Drafter", JUDGE_MODEL, "Prepare a daily draft using the critic review") as entry:
        instructions = prompt.partition("9. Finish")[0].partition("Finish with submit_plan")[0].rstrip()
        messages = [
            {"role": "system", "content": instructions + " Return exactly one JSON object. Use only keys in the supplied schema."},
            {"role": "user", "content": json.dumps({"inputs": inputs, "draft_schema": schema})},
        ]
        try:
            return structured_call(JUDGE_MODEL, "draft-proposal", messages, schema)
        except (CopilotError, *MODEL_ERRORS):
            entry["status"] = "fallback"
            entry["detail"] = "The orchestrator will draft from the source evidence."
            return None


def draft_plan(
    station_id: str,
    farmer: dict[str, Any],
    reports: dict[str, dict[str, Any]] | None = None,
    critique: dict[str, Any] | None = None,
    evidence: dict | None = None,
    proposal: dict | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    user: dict[str, Any] = {"Farmer profile": farmer}
    if reports:
        user["Specialist reports"] = reports
    if critique:
        user["Critic review"] = critique
    if evidence:
        user["Tool results"] = evidence
    if proposal:
        user["Drafter proposal"] = proposal
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user)},
    ]
    results: dict[str, dict[str, Any]] = {}
    for _ in range(MAX_ROUNDS):
        effort = "low" if MODEL == "mistral-large-4-0" else None
        try:
            reply = complete(messages, [submit_spec()] if evidence else None, reasoning_effort=effort)
        except MistralError as error:
            if error.status_code != 520:
                raise
            time.sleep(2)
            reply = complete(messages, [submit_spec()] if evidence else None, reasoning_effort=effort)
        messages.append(reply)
        if "tool_calls" not in reply:
            messages.append(
                {"role": "user", "content": "Use the tools, then call submit_plan."}
            )
            continue
        plan = None
        for call in reply["tool_calls"]:
            result, submitted = call_tool(call, station_id)
            if submitted is not None:
                plan = submitted
            elif call["function"]["name"] != SUBMIT:
                results[call["function"]["name"]] = result
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["function"]["name"],
                    "content": json.dumps(result),
                }
            )
        if plan is not None:
            return plan, results
    raise CopilotError(f"The model did not submit a plan in {MAX_ROUNDS} rounds.")


def missing_data(results: dict[str, dict[str, Any]]) -> list[str]:
    gaps = [
        f"{name}: {result['error']}"
        for name, result in results.items()
        if "error" in result
    ]
    if "get_water_restrictions" not in results:
        gaps.append("VigiEau restrictions were not checked.")
    return gaps


def rule_checks(
    plan: dict[str, Any], results: dict[str, dict[str, Any]]
) -> dict[str, float]:
    forecast = {
        step["date"]: step for step in results.get("get_forecast", {}).get("steps", [])
    }
    grounded = sorted(day["date"] for day in plan["days"]) == sorted(forecast) and all(
        item["date"] in forecast
        and abs(forecast[item["date"]]["p10"] - item["p10"]) <= TOLERANCE
        and abs(forecast[item["date"]]["p90"] - item["p90"]) <= TOLERANCE
        for item in plan["evidence"]
    )
    restrictions = results.get("get_water_restrictions", {"error": "not checked"})
    return {
        "rule_grounded": float(grounded),
        "rule_no_extra_withdrawal": float(plan["extra_withdrawal_m3"] == 0),
        "rule_checked_restrictions": float("error" not in restrictions),
        "rule_reports_gaps": float(
            not missing_data(results) or bool(plan["data_gaps"])
        ),
    }


def risk_gates(
    plan: dict[str, Any],
    results: dict[str, dict[str, Any]],
    planned: list[str],
    reported: dict[str, dict[str, Any]],
) -> dict[str, float]:
    dates = {
        step["date"]
        for step in results.get("get_forecast", {}).get("steps", [])
    }
    return {
        "gate_forecast_available": float(bool(dates)),
        "gate_specialists_reported": float(
            bool(planned) and all(reported.get(name, {}).get("findings") for name in planned)
        ),
        "gate_days_in_window": float(
            bool(plan["days"]) and all(day["date"] in dates for day in plan["days"])
        ),
    }


def judge(
    plan: dict[str, Any],
    results: dict[str, dict[str, Any]],
    *,
    prompt: str = JUDGE_PROMPT,
    schema: dict[str, Any] = VERDICT_SCHEMA,
    scores: tuple[str, ...] = (
        "groundedness",
        "clarity",
        "no_extra_withdrawal",
    ),
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if evidence is None:
        evidence = {
            "plan": plan,
            "forecast": results.get("get_forecast"),
            "restrictions": results.get("get_water_restrictions"),
        }
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(evidence)},
    ]
    with tracer.start_as_current_observation(
        name="judge", as_type="generation", model=JUDGE_MODEL, input=messages
    ) as generation:
        try:
            response = services.mistral().chat.complete(
                model=JUDGE_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
                timeout_ms=TIMEOUT_MS,
            )
            content = message_text(response.choices[0].message.content)
            telemetry.record_usage(
                JUDGE_MODEL,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )
            generation.update(output=content, usage_details=usage(response), cost_details=telemetry.cost(JUDGE_MODEL, usage(response)))
            verdict = json.loads(content)
            validate(verdict, schema)
        except MODEL_ERRORS as error:
            generation.update(level="ERROR", status_message=type(error).__name__)
            return None
        except (TypeError, ValueError, ValidationError):
            generation.update(level="ERROR", status_message="Invalid verdict")
            return None
    return {name: verdict[name] for name in scores} | {
        "reason": verdict["reason"]
    }


def run(station_id: str, farmer: dict[str, Any]) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    tracker = telemetry.RunTracker()
    token = telemetry.bind(tracker)
    try:
        with tracer.start_as_current_observation(
            name="orchestrator",
            as_type="agent",
            input={"farmer": farmer},
            metadata={"run_id": run_id, "station_id": station_id},
        ) as root:
            handoff = planner(farmer, tracker)
            results: dict[str, dict[str, Any]] = {}
            reports: dict[str, dict[str, Any]] = {}
            for name in order_of(handoff["specialists"]):
                prompt, tool_names = SPECIALISTS[name]
                report, tool_results = specialists.run(
                    "Data" if name == "data" else "Forecast & Anomaly",
                    prompt, tool_names, station_id, tracker
                )
                results.update(tool_results)
                reports[name] = report
            review = critic(farmer, reports, results, tracker)
            proposal = propose(SYSTEM_PROMPT, {"farm": farmer, "results": results, "critic": review},
                               PLAN_SCHEMA, tracker)
            with tracker.step("Final decision", MODEL, "Check the proposal and submit it for human review"):
                plan, decision_results = draft_plan(station_id, farmer, reports, review, results, proposal)
            for name, result in decision_results.items():
                results.setdefault(name, result)
            if not results.get("get_forecast", {}).get("steps"):
                raise CopilotError("A stored Timestral-28M forecast is required to draft a plan.")
            checks = rule_checks(plan, results)
            gates = risk_gates(plan, results, order_of(handoff["specialists"]), reports)
            for name, value in {**checks, **gates}.items():
                root.score_trace(name=name, value=value)
            with tracker.step("Judge", JUDGE_MODEL, "Rule gates and judge scores"):
                verdict = judge(plan, results)
            if verdict:
                for name in (
                    "groundedness",
                    "clarity",
                    "no_extra_withdrawal",
                ):
                    root.score_trace(
                        name=f"judge_{name}",
                        value=float(verdict[name]),
                        comment=verdict["reason"],
                    )
            forecast = results.get("get_forecast", {})
            forecast_rows = [
                {
                    "date": step["date"],
                    "p10": step["p10"],
                    "estimate": step["p50"],
                    "p90": step["p90"],
                }
                for step in forecast.get("steps", [])
            ]
            evaluations = {**checks, **gates}
            if verdict:
                evaluations.update(
                    {
                        f"judge_{name}": float(verdict[name])
                        for name in (
                            "groundedness",
                            "clarity",
                            "no_extra_withdrawal",
                        )
                    }
                )
            record = {
                "plan_type": "water",
                "status": "draft",
                "execution_plan": handoff,
                "orchestrator_span_id": root.id,
                "forecast": forecast_rows,
                "observed": [
                    {"date": day["date"], "observed": day["flow_m3s"]}
                    for day in results.get("get_observations", {}).get("days", [])
                ],
                "rain": results.get("get_rain_forecast", {}).get("days", []),
                **plan,
                "data_gaps": plan["data_gaps"] + missing_data(results),
                "forecast_issued_at": forecast.get("issued_at"),
                "forecast_model": forecast.get("model"),
                "incident": farmer.get("incident"),
                "horizon_days": forecast.get("horizon_days"),
                "specialist_reports": reports,
                "critic": review,
                "checks": checks,
                "gates": gates,
                "judge": verdict,
                "workflow": tracker.workflow,
                "metrics": tracker.metrics(),
                "trace_url": telemetry.trace_url(root.trace_id),
                "queries": tracker.queries,
                "evaluations": evaluations,
            }
            services.save_output(
                run_id, station_id, "plan", json.dumps(record), "draft", root.trace_id
            )
            root.update(output=record, metadata={"metrics": record["metrics"]})
        return {
            "run_id": run_id,
            "station_id": station_id,
            "trace_id": root.trace_id,
            **record,
        }
    finally:
        telemetry.unbind(token)
        tracer.flush()


def review(draft: dict[str, Any], approved: bool, reviewer: str, passcode: str) -> str:
    designated = os.environ.get("COPILOT_REVIEWER", "").strip()
    expected = os.environ.get("COPILOT_REVIEWER_PASSCODE", "")
    if not designated or not expected:
        raise ReviewError(
            "Set COPILOT_REVIEWER and COPILOT_REVIEWER_PASSCODE to enable review."
        )
    if reviewer.strip().casefold() != designated.casefold() or not hmac.compare_digest(
        passcode.encode(), expected.encode()
    ):
        raise ReviewError("Only the designated reviewer can approve or reject.")
    status = "approved" if approved else "rejected"
    trace_context = {"trace_id": draft["trace_id"]}
    if draft.get("orchestrator_span_id"):
        trace_context["parent_span_id"] = draft["orchestrator_span_id"]
    with (
        REVIEW_LOCK,
        tracer.start_as_current_observation(
            trace_context=trace_context,
            name="review",
            input={"run_id": draft["run_id"], "status": status},
        ),
    ):
        if services.decision(draft["run_id"]):
            raise ReviewError("This draft already has a decision.")
        services.save_output(
            draft["run_id"],
            draft["station_id"],
            "decision",
            status,
            status,
            draft["trace_id"],
            reviewer=designated,
        )
    try:
        tracer.create_score(
            name="reviewer_decision", value=float(approved), trace_id=draft["trace_id"]
        )
        tracer.flush()
    except Exception as error:
        logging.getLogger(__name__).warning("Could not trace the saved review: %s", type(error).__name__)
    return status

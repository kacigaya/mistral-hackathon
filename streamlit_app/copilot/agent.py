import hmac
import json
import logging
import os
import threading
import uuid
from typing import Any

import httpx2
from jsonschema import ValidationError, validate
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError
from mistralai.client.models.reasoningeffort import ReasoningEffort
from mistralai.client.types import UNSET

from copilot import services
from copilot.services import tracer
from copilot.tools import ToolError, dispatch, parse_arguments, specs

MODEL = os.environ.get("COPILOT_MODEL", "mistral-large-4-0")
JUDGE_MODEL = os.environ.get("COPILOT_JUDGE_MODEL", "mistral-small-latest")
MAX_ROUNDS = 8
TIMEOUT_MS = 120_000
TOLERANCE = 0.05 + 1e-9
SUBMIT = "submit_plan"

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

Rules:
1. Call get_forecast, get_water_restrictions and get_rain_forecast first. Use the other tools when they help.
2. Base every day on tool results. Never invent numbers.
3. Use the dates of the forecast window, as YYYY-MM-DD. Never move them to another date.
4. Follow the VigiEau restrictions. Never advise more water than the farmer withdraws today.
5. If a tool fails or data is missing, name the gap in data_gaps.
6. Write for a farmer, not an expert. Use short sentences and everyday words. Say "river flow", never "p10" or "p90".
7. summary: one or two sentences about the whole period.
8. days: one entry for each forecast day. action is water, water_less or skip. advice says what to do and why in one or two short sentences, for example "You can water early in the morning. No rain is expected." or "Do not water. 19 mm of rain is expected."
9. evidence: copy the p10 and p90 values from get_forecast for the key days.
10. Finish by calling submit_plan."""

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
        reply: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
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
        generation.update(output=reply, usage_details=usage(response))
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


def draft_plan(
    station_id: str, farmer: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Farmer profile: {json.dumps(farmer)}",
        },
    ]
    results: dict[str, dict[str, Any]] = {}
    for _ in range(MAX_ROUNDS):
        reply = complete(messages)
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
    grounded = all(day["date"] in forecast for day in plan["days"]) and all(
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


def judge(
    plan: dict[str, Any], results: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    evidence = {
        "plan": plan,
        "forecast": results.get("get_forecast"),
        "restrictions": results.get("get_water_restrictions"),
    }
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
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
            content = response.choices[0].message.content
            generation.update(output=content, usage_details=usage(response))
            verdict = json.loads(content)
            validate(verdict, VERDICT_SCHEMA)
        except MODEL_ERRORS as error:
            generation.update(level="ERROR", status_message=type(error).__name__)
            return None
        except (TypeError, ValueError, ValidationError):
            generation.update(level="ERROR", status_message="Invalid verdict")
            return None
    return verdict


def run(station_id: str, farmer: dict[str, Any]) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    with tracer.start_as_current_observation(
        name="copilot",
        as_type="agent",
        input={"farmer": farmer},
        metadata={"run_id": run_id, "station_id": station_id},
    ) as root:
        plan, results = draft_plan(station_id, farmer)
        checks = rule_checks(plan, results)
        for name, value in checks.items():
            root.score_trace(name=name, value=value)
        verdict = judge(plan, results)
        if verdict:
            for name in ("groundedness", "clarity", "no_extra_withdrawal"):
                root.score_trace(
                    name=f"judge_{name}",
                    value=float(verdict[name]),
                    comment=verdict["reason"],
                )
        forecast = results.get("get_forecast", {})
        record = {
            "plan_type": "water",
            "forecast": [
                {
                    "date": step["date"],
                    "p10": step["p10"],
                    "estimate": step["p50"],
                    "p90": step["p90"],
                }
                for step in forecast.get("steps", [])
            ],
            "observed": [
                {"date": day["date"], "observed": day["flow_m3s"]}
                for day in results.get("get_observations", {}).get("days", [])
            ],
            "rain": results.get("get_rain_forecast", {}).get("days", []),
            **plan,
            "data_gaps": plan["data_gaps"] + missing_data(results),
            "forecast_issued_at": forecast.get("issued_at"),
            "horizon_days": forecast.get("horizon_days"),
            "checks": checks,
            "judge": verdict,
        }
        services.save_output(
            run_id, station_id, "plan", json.dumps(record), "draft", root.trace_id
        )
        root.update(output=record)
    tracer.flush()
    return {
        "run_id": run_id,
        "station_id": station_id,
        "trace_id": root.trace_id,
        **record,
    }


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
    with (
        REVIEW_LOCK,
        tracer.start_as_current_observation(
            trace_context={"trace_id": draft["trace_id"]},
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

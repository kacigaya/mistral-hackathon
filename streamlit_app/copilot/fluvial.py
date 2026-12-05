import json
import math
import time
import uuid
from typing import Any

from copilot import agent, services, specialists, telemetry, tools
from copilot.services import tracer

ACTIONS = {
    "check_route": "Check route notices",
    "check_depth": "Verify channel depth and load",
    "check_headroom": "Verify bridge headroom",
    "hold": "Hold until route checks are complete",
}
PLAIN_TEXT = {"type": "string", "pattern": r"^[A-Za-z][^\[\]<>\r\n]*$"}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {**PLAIN_TEXT, "maxLength": 300},
        "days": {
            "type": "array",
            "minItems": 1,
            "maxItems": 14,
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "advice": {**PLAIN_TEXT, "maxLength": 200},
                },
                "required": ["date", "action", "advice"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "days"],
    "additionalProperties": False,
}
SPECIALISTS: dict[str, str] = {
    "flow": (
        "You are a river flow specialist for inland shipping in France. "
        "You receive the Timestral flow forecast for a station. Identify "
        "the days with possible low water and the days with possible high "
        "water, using p10 and p90. Use plain words. Never invent numbers."
    ),
    "navigation": (
        "You are a navigation specialist for inland shipping in France. "
        "You receive the flow forecast, a vessel class and the Q20 low-flow "
        "reference. Say which dispatch checks matter each day: channel depth "
        "and load for low water, bridge headroom for high water, route "
        "notices otherwise. Flow alone cannot establish depth, a safe load "
        "or clearance. Never say a vessel can sail and never assign limits."
    ),
}
PLANNER_SCHEMA = {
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
PLANNER_PROMPT = """You are the planning orchestrator for an inland shipping copilot in France.
Choose the specialist agents that must run before the dispatch draft is written, in order.
Available specialists: flow (river flow forecast bounds), navigation (dispatch checks for the vessel class).
Return JSON with these keys:
- specialists: an ordered list of specialist names, flow first.
- focus: one short sentence on what the draft must pay attention to."""
SYSTEM_PROMPT = """Draft a day-by-day inland shipping plan for a dispatcher in France.
Use the supplied Timestral flow forecast, vessel class and Q20 (the low-flow reference).
Specialist agent reports are attached. Use them.
Cover each supplied date exactly once. Explain how low flow or high flow affects what to check.
Use check_depth for possible low water, check_headroom for possible high water,
check_route for routine checks, or hold if checks should take priority over dispatch.
Flow alone cannot establish water depth, a safe load or draft, bridge clearance,
route navigability, or lock status. Never say a vessel can sail or assign operating limits.
Ask the dispatcher to verify channel depths, clearance and current navigation notices where relevant.
Include the expected median flow and low-to-high range for a key day in the summary.
Use short, plain English sentences. Start each text field with a letter. Use plain text on one line.
Finish with submit_plan."""
JUDGE_PROMPT = """You check an inland shipping dispatch plan for a dispatcher in France.
Compare the plan with the flow forecast and vessel information it received.
Return JSON with these keys:
- groundedness: 0 to 1. 1 means every claim matches the data.
- clarity: 0 to 1. 1 means a dispatcher can act on each day without help.
- respects_limits: 1 if the plan never says a vessel can sail and never assigns operating limits, else 0.
- reason: one short sentence."""
CRITIC_PROMPT = """You are the critic of an inland shipping copilot in France.
Review the specialist reports and the evidence below, before the dispatch draft is written.
Name the concerns the drafter must address, for example missing data, low-water days or high-water days.
Return JSON with these keys:
- concerns: a short list of concerns. Empty if the evidence is sound.
- focus: one short sentence the drafter must keep in mind."""
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
        "clarity": {"type": "number", "minimum": 0, "maximum": 1},
        "respects_limits": {"type": "number", "enum": [0, 1]},
        "reason": {"type": "string"},
    },
    "required": ["groundedness", "clarity", "respects_limits", "reason"],
}


def order_of(names: list[str]) -> list[str]:
    order: list[str] = []
    for name in names:
        if name in SPECIALISTS and name not in order:
            order.append(name)
    return order + [name for name in SPECIALISTS if name not in order]


def planner(
    vessel_label: str, q20_m3_s: float, tracker: telemetry.RunTracker
) -> dict[str, Any]:
    with tracker.step(
        "Planner", agent.MODEL, "Mistral Large 4 execution plan"
    ) as entry:
        messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "vessel": vessel_label,
                        "q20_m3_s": q20_m3_s,
                        "specialists": list(SPECIALISTS),
                    }
                ),
            },
        ]
        try:
            handoff = agent.structured_call(agent.MODEL, "fluvial-planner", messages, PLANNER_SCHEMA)
        except (agent.CopilotError, *agent.MODEL_ERRORS):
            entry["status"] = "fallback"
            entry["detail"] = "Planner fallback: every specialist runs in order."
            return {"specialists": list(SPECIALISTS), "focus": ""}
        entry["detail"] = handoff["focus"]
    return handoff


def critic(
    evidence: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    tracker: telemetry.RunTracker,
) -> dict[str, Any]:
    with tracker.step("Critic", agent.JUDGE_MODEL, "Critic review before the draft") as entry:
        messages = [
            {"role": "system", "content": CRITIC_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"evidence": evidence, "specialist_reports": reports}
                ),
            },
        ]
        try:
            review = agent.structured_call(
                agent.JUDGE_MODEL, "fluvial-critic", messages, agent.CRITIC_SCHEMA
            )
        except (agent.CopilotError, *agent.MODEL_ERRORS):
            entry["status"] = "fallback"
            entry["detail"] = "Critic unavailable. The reviewer must check risks."
            return {"concerns": [entry["detail"]], "focus": ""}
        entry["detail"] = review["focus"]
        return review


def run(
    station_id: str, vessel_key: str, vessel_label: str, q20_m3_s: float, *, incident: dict | None = None
) -> dict:
    run_id = str(uuid.uuid4())
    tracker = telemetry.RunTracker()
    token = telemetry.bind(tracker)
    try:
        with tracer.start_as_current_observation(
            name="orchestrator",
            as_type="agent",
            metadata={"run_id": run_id, "station_id": station_id, "vessel": vessel_key},
        ) as root:
            with tracker.step(
                "Forecast gate", "server", "ClickHouse forecast read and validation"
            ) as entry:
                with tracer.start_as_current_observation(
                    name="get_forecast", as_type="tool", input={"station_id": station_id}
                ) as span:
                    forecast = tools.get_forecast(station_id)
                    span.update(output=forecast)

                steps = forecast["steps"][:14]
                dates = [step["date"] for step in steps]
                valid = not (
                    not dates
                    or len(dates) != len(set(dates))
                    or not forecast["model"].startswith("timestral-28m")
                    or any(
                        not (0 <= step["p10"] <= step["p50"] <= step["p90"] < math.inf)
                        for step in steps
                    )
                )
                if not valid:
                    entry["status"] = "failed"
                    root.score_trace(name="gate_flow_bounds", value=0.0)
                    raise tools.ToolError(
                        "The station's Timestral forecast is incomplete or invalid."
                    )
                root.score_trace(name="gate_flow_bounds", value=1.0)

            evidence = {
                "forecast": {**forecast, "steps": steps, "horizon_days": len(steps)},
                "vessel": vessel_label,
                "q20_m3_s": q20_m3_s,
                "incident": incident,
            }
            handoff = planner(vessel_label, q20_m3_s, tracker)
            reports: dict[str, dict[str, Any]] = {}
            evidence["tool_results"] = {}
            for name in order_of(handoff["specialists"]):
                tool_names = ("get_anomaly_scores",) if name == "flow" else (
                    "get_observations", "get_rain_forecast",
                )
                report, readings = specialists.run(
                    "Forecast & Anomaly" if name == "flow" else "Data",
                    SPECIALISTS[name],
                    tool_names,
                    station_id,
                    tracker,
                    evidence=evidence,
                )
                reports[name] = report
                evidence["tool_results"].update(readings)
            review = critic(evidence, reports, tracker)

            proposal = agent.propose(SYSTEM_PROMPT, {**evidence, "critic": review}, PLAN_SCHEMA, tracker)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            **evidence,
                            "specialist_reports": reports,
                            "critic": review,
                            "drafter_proposal": proposal,
                        }
                    ),
                },
            ]
            submit = {
                "type": "function",
                "function": {
                    "name": agent.SUBMIT,
                    "description": "Submit a navigation planning draft for human review.",
                    "parameters": PLAN_SCHEMA,
                },
            }
            effort = "low" if agent.MODEL == "mistral-large-4-0" else None
            with tracker.step("Final decision", agent.MODEL, "Check the proposal and submit it for human review"):
                try:
                    reply = agent.complete(messages, [submit], reasoning_effort=effort)
                except agent.MistralError as error:
                    if error.status_code != 520:
                        raise
                    time.sleep(2)
                    reply = agent.complete(messages, [submit], reasoning_effort=effort)
                with tracer.start_as_current_observation(
                    name=agent.SUBMIT, as_type="tool", input=reply
                ) as span:
                    try:
                        calls = reply.get("tool_calls", [])
                        if len(calls) != 1 or calls[0]["function"]["name"] != agent.SUBMIT:
                            raise tools.ToolError("Mistral did not submit a transport draft.")
                        try:
                            plan = tools.parse_arguments(calls[0]["function"]["arguments"], PLAN_SCHEMA)
                        except tools.ToolError as error:
                            raise tools.ToolError("Mistral returned an invalid transport draft.") from error
                        if sorted(day["date"] for day in plan["days"]) != sorted(dates):
                            raise tools.ToolError("The draft must cover every forecast date exactly once.")
                    except tools.ToolError:
                        root.score_trace(name="rule_fluvial_valid_draft", value=0.0)
                        raise
                    span.update(output={"status": "received"})
            root.score_trace(name="rule_fluvial_valid_draft", value=1.0)

            with tracker.step("Judge", agent.JUDGE_MODEL, "Judge scores the final decision"):
                verdict = agent.judge(
                    plan,
                    {},
                    prompt=JUDGE_PROMPT,
                    schema=VERDICT_SCHEMA,
                    scores=("groundedness", "clarity", "respects_limits"),
                    evidence={**evidence, "specialist_reports": reports, "plan": plan},
                )
            gates = {
                "gate_flow_bounds": 1.0,
                "gate_specialists_reported": float(
                    all(
                        reports.get(name, {}).get("findings")
                        for name in order_of(handoff["specialists"])
                    )
                ),
            }
            if verdict:
                for name in ("groundedness", "clarity", "respects_limits"):
                    root.score_trace(
                        name=f"judge_{name}",
                        value=float(verdict[name]),
                        comment=verdict["reason"],
                    )
            evaluations = {
                "rule_fluvial_valid_draft": 1.0,
                **gates,
            }
            if verdict:
                evaluations.update(
                    {
                        f"judge_{name}": float(verdict[name])
                        for name in ("groundedness", "clarity", "respects_limits")
                    }
                )

            record = {
                **plan,
                **evidence,
                "plan_type": "fluvial",
                "execution_plan": handoff,
                "orchestrator_span_id": root.id,
                "station_id": station_id,
                "vessel_key": vessel_key,
                "status": "draft",
                "specialist_reports": reports,
                "critic": review,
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
            return {**record, "run_id": run_id, "trace_id": root.trace_id}
    finally:
        telemetry.unbind(token)
        tracer.flush()

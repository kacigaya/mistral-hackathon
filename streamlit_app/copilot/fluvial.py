import json
import math
import uuid

from copilot import agent, services, tools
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
SYSTEM_PROMPT = """Draft a day-by-day inland shipping plan for a dispatcher in France.
Use the supplied Timestral flow forecast, vessel class and Q20 (the low-flow reference).
Cover each supplied date exactly once. Explain how low flow or high flow affects what to check.
Use check_depth for possible low water, check_headroom for possible high water,
check_route for routine checks, or hold if checks should take priority over dispatch.
Flow alone cannot establish water depth, a safe load or draft, bridge clearance,
route navigability, or lock status. Never say a vessel can sail or assign operating limits.
Ask the dispatcher to verify channel depths, clearance and current navigation notices where relevant.
Use short, plain English sentences. Start each text field with a letter. Use plain text on one line.
Finish with submit_plan."""


def run(station_id: str, vessel_key: str, vessel_label: str, q20_m3_s: float) -> dict:
    run_id = str(uuid.uuid4())
    try:
        with tracer.start_as_current_observation(
            name="fluvial-copilot",
            as_type="agent",
            metadata={"run_id": run_id, "station_id": station_id, "vessel": vessel_key},
        ) as root:
            with tracer.start_as_current_observation(
                name="get_forecast", as_type="tool", input={"station_id": station_id}
            ) as span:
                forecast = tools.get_forecast(station_id)
                span.update(output=forecast)

            steps = forecast["steps"][:14]
            dates = [step["date"] for step in steps]
            if (
                not dates
                or len(dates) != len(set(dates))
                or not forecast["model"].lower().startswith("timestral")
                or any(
                    not (0 <= step["p10"] <= step["p50"] <= step["p90"] < math.inf)
                    for step in steps
                )
            ):
                raise tools.ToolError("The station's Timestral forecast is incomplete or invalid.")

            evidence = {
                "forecast": {**forecast, "steps": steps, "horizon_days": len(steps)},
                "vessel": vessel_label,
                "q20_m3_s": q20_m3_s,
            }
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(evidence)},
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
            try:
                reply = agent.complete(messages, [submit], reasoning_effort=effort)
            except agent.MistralError as error:
                if error.status_code != 520:
                    raise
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

            record = {
                **plan,
                **evidence,
                "plan_type": "fluvial",
                "station_id": station_id,
                "vessel_key": vessel_key,
                "status": "draft",
            }
            services.save_output(
                run_id, station_id, "plan", json.dumps(record), "draft", root.trace_id
            )
            root.update(output=record)
            return {**record, "run_id": run_id, "trace_id": root.trace_id}
    finally:
        tracer.flush()

import json
import os
from typing import Any

import httpx2
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError

from copilot import services, telemetry, tools
from copilot.services import tracer

SPECIALIST_MODEL = os.environ.get("COPILOT_SPECIALIST_MODEL", "mistral-small-latest")
MODEL_ERRORS = (MistralError, NoResponseError, httpx2.HTTPError)
MAX_ROUNDS = 6
SUBMIT = "submit_report"
TIMEOUT_MS = 120_000

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {"type": "string", "maxLength": 600},
        "risks": {
            "type": "array",
            "items": {"type": "string", "maxLength": 200},
            "maxItems": 6,
        },
    },
    "required": ["findings", "risks"],
    "additionalProperties": False,
}


def report_spec() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT,
            "description": "Submit the specialist report.",
            "parameters": REPORT_SCHEMA,
        },
    }


def complete(
    messages: list[dict[str, Any]], tool_specs: list[dict[str, Any]]
) -> dict[str, Any]:
    with tracer.start_as_current_observation(
        name="specialist-model",
        as_type="generation",
        model=SPECIALIST_MODEL,
        input=messages,
        model_parameters={"temperature": 0, "tool_choice": "any"},
    ) as generation:
        response = services.mistral().chat.complete(
            model=SPECIALIST_MODEL,
            messages=messages,
            tools=tool_specs,
            tool_choice="any",
            temperature=0,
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
        telemetry.record_usage(
            SPECIALIST_MODEL,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
        usage = {"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens}
        generation.update(output=reply, usage_details=usage, cost_details=telemetry.cost(SPECIALIST_MODEL, usage))
    return reply


def fallback(name: str, reason: str) -> dict[str, Any]:
    return {"findings": "", "risks": [f"The {name} specialist did not report: {reason}"]}


def run(
    name: str,
    prompt: str,
    tool_names: tuple[str, ...],
    station_id: str,
    tracker: telemetry.RunTracker,
    evidence: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    with tracer.start_as_current_observation(
        name=f"specialist:{name}", as_type="agent", input={"tools": list(tool_names)}
    ) as span:
        with tracker.step(f"{name} specialist", SPECIALIST_MODEL) as entry:
            results = {}
            for tool_name in tool_names:
                arguments = {"days": 14} if tool_name == "get_observations" else {}
                with tracer.start_as_current_observation(name=tool_name, as_type="tool", input=arguments) as tool_span:
                    result = tools.dispatch(tool_name, arguments, station_id)
                    results[tool_name] = result
                    tool_span.update(output=result)
            messages = [
                {"role": "system", "content": prompt + " Use the supplied tool results, then submit your report."},
                {"role": "user", "content": user_message(station_id, {**(evidence or {}), "tool_results": results})},
            ]
            tool_specs = [report_spec()]
            for _ in range(MAX_ROUNDS):
                try:
                    reply = complete(messages, tool_specs)
                except MODEL_ERRORS as error:
                    span.update(level="WARNING", status_message=type(error).__name__)
                    report = fallback(name, type(error).__name__)
                    span.update(output={"report": report, "tools": sorted(results)})
                    entry["status"] = "fallback"
                    entry["detail"] = report["risks"][0]
                    return report, results
                messages.append(reply)
                calls = reply.get("tool_calls") or []
                if not calls:
                    messages.append(
                        {"role": "user", "content": f"Use the tools, then call {SUBMIT}."}
                    )
                    continue
                report = None
                for call in calls:
                    tool_name = call["function"]["name"]
                    arguments = call["function"]["arguments"]
                    with tracer.start_as_current_observation(
                        name=tool_name, as_type="tool", input=arguments
                    ) as tool_span:
                        if tool_name == SUBMIT:
                            try:
                                report = tools.parse_arguments(arguments, REPORT_SCHEMA)
                                result: dict[str, Any] = {"status": "received"}
                            except tools.ToolError as error:
                                result = {"error": str(error)}
                        else:
                            result = {"error": f"Tool not allowed: {tool_name}"}
                        tool_span.update(output=result)
                        if "error" in result:
                            tool_span.update(
                                level="WARNING", status_message=result["error"]
                            )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": tool_name,
                            "content": json.dumps(result),
                        }
                    )
                if report is not None:
                    span.update(output={"report": report, "tools": sorted(results)})
                    entry["detail"] = report["findings"][:200]
                    return report, results
            span.update(level="WARNING", status_message="No report submitted")
            report = fallback(name, "no report was submitted")
            span.update(output={"report": report, "tools": sorted(results)})
            entry["status"] = "fallback"
            entry["detail"] = report["risks"][0]
            return report, results


def user_message(station_id: str, evidence: dict[str, Any] | None) -> str:
    payload: dict[str, Any] = {"station_id": station_id}
    if evidence:
        payload["evidence"] = evidence
    return json.dumps(payload)

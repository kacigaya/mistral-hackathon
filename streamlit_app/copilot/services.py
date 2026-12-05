import json
import os
import uuid
from functools import lru_cache
from typing import Any

import clickhouse_connect
from clickhouse_connect.driver.client import Client
from dotenv import load_dotenv
from langfuse import Langfuse
from mistralai.client import Mistral

from copilot import telemetry

load_dotenv()

LIVE_SETTINGS = (
    "MISTRAL_API_KEY",
    "CLICKHOUSE_HOST",
    "CLICKHOUSE_PASSWORD",
)

tracer = Langfuse(tracing_enabled=bool(os.environ.get("LANGFUSE_PUBLIC_KEY")))


def live() -> bool:
    return all(os.environ.get(name) for name in LIVE_SETTINGS)


@lru_cache(maxsize=1)
def mistral() -> Mistral:
    return Mistral(api_key=os.environ["MISTRAL_API_KEY"])


@lru_cache(maxsize=1)
def clickhouse() -> Client:
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
        autogenerate_session_id=False,
    )


def query(sql: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    with tracer.start_as_current_observation(
        name="clickhouse-query", input={"sql": sql, "parameters": parameters}
    ) as span:
        rows = list(clickhouse().query(sql, parameters=parameters).named_results())
        span.update(output={"rows": len(rows)})
    telemetry.record_query(sql, parameters, len(rows))
    return rows


def save_output(
    run_id: str,
    station_id: str,
    kind: str,
    content: str,
    status: str,
    trace_id: str,
    reviewer: str = "",
) -> None:
    row = {
        "run_id": uuid.UUID(run_id),
        "station_id": station_id,
        "kind": kind,
        "content": content,
        "status": status,
        "reviewer": reviewer,
        "langfuse_trace_id": trace_id,
    }
    traced = {key: str(value) for key, value in row.items() if key != "reviewer"}
    with tracer.start_as_current_observation(
        name="clickhouse-insert", input={"table": "agent_outputs", "row": traced}
    ):
        clickhouse().insert(
            "agent_outputs", [list(row.values())], column_names=list(row)
        )


def latest_draft(station_id: str, vessel_key: str = "") -> dict[str, Any] | None:
    plan_type = "fluvial" if vessel_key else "water"
    rows = query(
        "SELECT toString(run_id) AS draft_id, station_id, langfuse_trace_id, content "
        "FROM agent_outputs WHERE station_id = {station_id:String} "
        "AND kind = 'plan' AND status = 'draft' "
        "AND coalesce(nullIf(JSONExtractString(content, 'plan_type'), ''), 'water') "
        "= {plan_type:String} "
        "AND ({plan_type:String} = 'water' OR JSONExtractString(content, 'vessel_key') = {vessel_key:String}) "
        "ORDER BY run_id IN (SELECT run_id FROM agent_outputs "
        "WHERE station_id = {station_id:String} AND kind = 'decision'), "
        "created_at DESC, run_id DESC LIMIT 1",
        {"station_id": station_id, "plan_type": plan_type, "vessel_key": vessel_key},
    )
    if not rows:
        return None
    row = rows[0]
    content = json.loads(row["content"])
    if not isinstance(content, dict) or row["station_id"] != station_id:
        raise ValueError("Invalid saved draft.")
    return {
        **content,
        "run_id": row["draft_id"],
        "station_id": row["station_id"],
        "trace_id": row["langfuse_trace_id"],
    }


def decision(run_id: str) -> dict[str, Any] | None:
    rows = query(
        "SELECT toString(status) AS status, reviewer FROM agent_outputs "
        "WHERE run_id = {run_id:UUID} AND kind = 'decision' "
        "ORDER BY created_at LIMIT 1",
        {"run_id": run_id},
    )
    return rows[0] if rows else None

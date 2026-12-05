import json
from collections.abc import Callable
from datetime import date
from typing import Any

import requests
from clickhouse_connect.driver.exceptions import ClickHouseError
from jsonschema import ValidationError, validate

from copilot.services import query

TIMEOUT_SECONDS = 15
HEADERS = {"User-Agent": "drought-bulletin-copilot"}
NO_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}


class ToolError(Exception):
    pass


def latest_run(table: str) -> str:
    extra = " AND NOT endsWith(model, '+meteo-obs')" if table == "forecasts" else ""
    return (
        f"run_id = (SELECT run_id FROM {table} "
        "WHERE station_id = {station_id:String} AND startsWith(model, 'timestral-28m')"
        f"{extra} ORDER BY issued_at DESC, created_at DESC, run_id DESC LIMIT 1) "
        "AND station_id = {station_id:String}"
    )


def get_forecast(station_id: str) -> dict[str, Any]:
    rows = query(
        "SELECT toString(issued_at) AS issued_at, toString(target_date) AS date, "
        "round(p10, 2) AS p10, round(p50, 2) AS p50, round(p90, 2) AS p90, model "
        f"FROM forecasts WHERE {latest_run('forecasts')} "
        "ORDER BY target_date LIMIT 14",
        {"station_id": station_id},
    )
    if not rows:
        raise ToolError("No Timestral forecast is stored for this station.")
    return {
        "issued_at": rows[0]["issued_at"],
        "horizon_days": len(rows),
        "model": rows[0]["model"],
        "unit": "m3/s",
        "steps": [
            {key: row[key] for key in ("date", "p10", "p50", "p90")} for row in rows
        ],
    }


def get_observations(station_id: str, days: int) -> dict[str, Any]:
    rows = query(
        "SELECT toString(date) AS date, round(flow_m3s, 2) AS flow_m3s, precip_mm "
        "FROM observations FINAL WHERE station_id = {station_id:String} "
        "AND flow_m3s IS NOT NULL AND observations.date <= "
        "(SELECT max(issued_at) FROM forecasts WHERE station_id = {station_id:String}) "
        "ORDER BY date DESC LIMIT {days:UInt32}",
        {"station_id": station_id, "days": days},
    )
    if not rows:
        raise ToolError("No observed flow is stored up to the forecast date.")
    return {"unit": "m3/s", "days": rows[::-1]}


def get_anomaly_scores(station_id: str) -> dict[str, Any]:
    rows = query(
        "SELECT toString(date) AS date, round(observed, 2) AS observed, "
        "round(p10, 2) AS p10, round(p50, 2) AS p50, round(p90, 2) AS p90, "
        "round(score, 2) AS score, model, toString(issued_at) AS issued_at "
        f"FROM anomaly_scores WHERE {latest_run('anomaly_scores')} "
        "ORDER BY date",
        {"station_id": station_id},
    )
    if not rows:
        raise ToolError("No Timestral anomaly score is stored for this station.")
    return {
        "meaning": "0 inside p10-p90; negative is drier, positive is wetter; "
        "1 is one interval width beyond the bound",
        "days": rows,
    }


def station_location(station_id: str) -> dict[str, Any]:
    rows = query(
        "SELECT lat, lon FROM stations FINAL WHERE station_id = {station_id:String}",
        {"station_id": station_id},
    )
    if not rows:
        raise ToolError("The station location is missing.")
    return rows[0]


def fetch_json(url: str, params: dict[str, Any]) -> Any:
    response = requests.get(
        url, params=params, headers=HEADERS, timeout=TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def get_water_restrictions(station_id: str) -> dict[str, Any]:
    location = station_location(station_id)
    zones = fetch_json(
        "https://api.vigieau.gouv.fr/api/zones",
        {
            "lat": location["lat"],
            "lon": location["lon"],
            "profil": "exploitation",
            "zoneType": "SUP",
        },
    )
    if not isinstance(zones, list):
        raise ToolError("VigiEau returned an unexpected answer.")
    return {
        "source": "VigiEau",
        "zones": [
            {
                "name": zone.get("nom"),
                "level": zone.get("niveauGravite"),
                "valid_from": (zone.get("arrete") or {}).get("dateDebutValidite"),
                "valid_until": (zone.get("arrete") or {}).get("dateFinValidite"),
                "irrigation_rules": [
                    {
                        "use": usage.get("nom"),
                        "rule": usage.get("description", ""),
                    }
                    for usage in zone.get("usages", [])
                    if usage.get("thematique") == "Irriguer"
                ],
            }
            for zone in zones
        ],
    }


def get_rain_forecast(station_id: str) -> dict[str, Any]:
    window = query(
        "SELECT count() AS days, toString(min(target_date)) AS start, "
        "toString(max(target_date)) AS end "
        f"FROM (SELECT target_date FROM forecasts WHERE {latest_run('forecasts')} "
        "ORDER BY target_date LIMIT 14)",
        {"station_id": station_id},
    )[0]
    if not window["days"]:
        raise ToolError(
            "No Timestral forecast is stored, so the rain window is unknown."
        )
    past = date.fromisoformat(window["end"]) < date.today()
    location = station_location(station_id)
    data = fetch_json(
        "https://archive-api.open-meteo.com/v1/archive"
        if past
        else "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": location["lat"],
            "longitude": location["lon"],
            "daily": "precipitation_sum",
            "start_date": window["start"],
            "end_date": window["end"],
            "timezone": "Europe/Paris",
        },
    )
    daily = data["daily"]
    return {
        "source": "Open-Meteo archive: observed rain, because the forecast window is past"
        if past
        else "Open-Meteo forecast",
        "unit": "mm",
        "days": [
            {"date": day, "precipitation": rain}
            for day, rain in zip(daily["time"], daily["precipitation_sum"])
        ],
    }


TOOLS: dict[str, tuple[Callable[..., dict[str, Any]], str, dict[str, Any]]] = {
    "get_forecast": (
        get_forecast,
        "Latest Timestral river flow forecast with daily p10, p50, and p90.",
        NO_ARGUMENTS,
    ),
    "get_observations": (
        get_observations,
        "Observed daily river flow up to the forecast issue date.",
        {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 90}},
            "required": ["days"],
            "additionalProperties": False,
        },
    ),
    "get_anomaly_scores": (
        get_anomaly_scores,
        "Latest Timestral anomaly scores for recent observed days.",
        NO_ARGUMENTS,
    ),
    "get_water_restrictions": (
        get_water_restrictions,
        "Current VigiEau drought restrictions for farm withdrawals at the station.",
        NO_ARGUMENTS,
    ),
    "get_rain_forecast": (
        get_rain_forecast,
        "Open-Meteo daily rain at the station for the Timestral forecast window.",
        NO_ARGUMENTS,
    ),
}


def specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": text, "parameters": schema},
        }
        for name, (_, text, schema) in TOOLS.items()
    ]


def parse_arguments(
    arguments: str | dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        validate(parsed, schema)
    except (ValueError, ValidationError) as error:
        message = error.message if isinstance(error, ValidationError) else str(error)
        raise ToolError(f"Invalid arguments: {message}") from error
    return parsed


def dispatch(
    name: str, arguments: str | dict[str, Any], station_id: str
) -> dict[str, Any]:
    if name not in TOOLS:
        return {"error": f"Unknown tool: {name}"}
    function, _, schema = TOOLS[name]
    try:
        return function(station_id, **parse_arguments(arguments, schema))
    except ToolError as error:
        return {"error": str(error)}
    except (ClickHouseError, requests.RequestException, KeyError, ValueError) as error:
        return {"error": f"{name} failed: {type(error).__name__}"}

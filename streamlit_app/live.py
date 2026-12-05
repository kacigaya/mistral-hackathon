"""Read Timestral results from ClickHouse in the same shape as data/samples/river.json."""

import os
from pathlib import Path

import clickhouse_connect
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def configured() -> bool:
    return bool(os.environ.get("CLICKHOUSE_HOST") and os.environ.get("CLICKHOUSE_PASSWORD"))


@st.cache_resource
def _client():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
    )


@st.cache_data(ttl=300)
def forecast_stations() -> list[dict]:
    """Stations with at least one forecast, newest run first."""
    rows = _client().query(
        "SELECT f.station_id, any(s.name), max(f.created_at) AS last_run "
        "FROM forecasts f LEFT JOIN stations s FINAL ON s.station_id = f.station_id "
        "GROUP BY f.station_id ORDER BY last_run DESC"
    ).result_rows
    return [{"station_id": r[0], "name": r[1] or r[0]} for r in rows]


@st.cache_data(ttl=300)
def load(station_id: str) -> dict:
    """Latest Timestral run for a station, plus the observations around it."""
    ch = _client()
    params = {"s": station_id}
    run = ch.query(
        "SELECT run_id, issued_at, model FROM forecasts WHERE station_id = {s:String} "
        "ORDER BY created_at DESC LIMIT 1",
        parameters=params,
    ).first_row
    run_id, issued_at, model = run
    params |= {"r": run_id, "d": issued_at}

    forecast = [
        {"date": d.isoformat(), "p10": p10, "estimate": p50, "p90": p90}
        for d, p10, p50, p90 in ch.query(
            "SELECT target_date, p10, p50, p90 FROM forecasts "
            "WHERE run_id = {r:UUID} ORDER BY target_date",
            parameters=params,
        ).result_rows
    ]
    observed = [
        {"date": d.isoformat(), "observed": q}
        for d, q in ch.query(
            "SELECT date, flow_m3s FROM observations FINAL WHERE station_id = {s:String} "
            "AND date BETWEEN {d:Date} - 13 AND {d:Date} AND flow_m3s IS NOT NULL ORDER BY date",
            parameters=params,
        ).result_rows
    ]
    # Backtest: the same run against what was later observed (only if those days exist).
    backtest = [
        {"date": d.isoformat(), "observed": q, "p10": p10, "estimate": p50, "p90": p90}
        for d, q, p10, p50, p90 in ch.query(
            "SELECT f.target_date, o.flow_m3s, f.p10, f.p50, f.p90 FROM forecasts f "
            "JOIN (SELECT date, flow_m3s FROM observations FINAL WHERE station_id = {s:String}) o "
            "ON o.date = f.target_date "
            "WHERE f.run_id = {r:UUID} AND o.flow_m3s IS NOT NULL ORDER BY f.target_date",
            parameters=params,
        ).result_rows
    ]
    anomaly = ch.query(
        "SELECT date, score FROM anomaly_scores WHERE station_id = {s:String} "
        "ORDER BY created_at DESC, date DESC LIMIT 1",
        parameters=params,
    ).result_rows
    return {
        "issued_at": issued_at.isoformat(),
        "model": model,
        "observed": observed,
        "forecast": forecast,
        "backtest": backtest,
        "anomaly_score": anomaly[0][1] if anomaly else None,
        "anomaly_date": anomaly[0][0].isoformat() if anomaly else None,
    }

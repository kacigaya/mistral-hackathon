"""Read Timestral results from ClickHouse in the same shape as data/samples/river.json."""

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import clickhouse_connect
import pandas as pd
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
        autogenerate_session_id=False,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def forecast_stations() -> list[dict]:
    """Stations with at least one forecast, newest run first."""
    rows = _client().query(
        "SELECT f.station_id, any(s.name), max(f.created_at) AS last_run "
        "FROM forecasts f LEFT JOIN stations s FINAL ON s.station_id = f.station_id "
        "GROUP BY f.station_id ORDER BY last_run DESC"
    ).result_rows
    return [{"station_id": r[0], "name": r[1] or r[0]} for r in rows]


@st.cache_data(ttl=300)
def benchmarks_available() -> bool:
    row = _client().query("EXISTS TABLE benchmarks").first_row
    return bool(row and row[0])


@st.cache_data(ttl=3600, show_spinner=False)
def load(station_id: str) -> dict | None:
    """Latest Timestral run for a station, plus the observations around it."""
    ch = _client()
    params = {"s": station_id}
    run = ch.query(
        "SELECT run_id, issued_at, model FROM forecasts WHERE station_id = {s:String} "
        "ORDER BY created_at DESC LIMIT 1",
        parameters=params,
    ).first_row
    if run is None:
        return None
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


# ---------------------------------------------------------------- backtest comparison

REPO = Path(__file__).resolve().parents[1]
GR6J_SECONDS = 90


@st.cache_data(ttl=3600, show_spinner=False)
def last_observed(station_id: str):
    return _client().query(
        "SELECT max(date) FROM observations FINAL WHERE station_id = {s:String} "
        "AND flow_m3s IS NOT NULL",
        parameters={"s": station_id},
    ).first_row[0]


@st.cache_data(ttl=3600, show_spinner=False)
def latest_past_run(station_id: str) -> tuple | None:
    """(issued_at, horizon) of the newest Timestral or GR6J run that already has observed days."""
    row = _client().query(
        "SELECT issued_at, horizon FROM ("
        " SELECT issued_at, max(target_date) - issued_at AS horizon, max(created_at) AS t"
        " FROM forecasts WHERE station_id = {s:String} GROUP BY run_id, issued_at"
        " UNION ALL"
        " SELECT issued_at, max(target_date) - issued_at, max(created_at)"
        " FROM benchmarks WHERE station_id = {s:String} GROUP BY run_id, issued_at"
        ") WHERE issued_at < {d:Date} ORDER BY t DESC LIMIT 1",
        parameters={"s": station_id, "d": last_observed(station_id)},
    ).result_rows
    return (row[0][0], int(row[0][1])) if row else None


@st.cache_data(ttl=3600, show_spinner=False)
def past_runs(station_id: str) -> list[tuple]:
    """(issued_at, horizon) of every stored Timestral or GR6J run with observed days, newest
    issue first. The horizon is cut at the last observed day."""
    last = last_observed(station_id)
    gr6j = (" UNION ALL SELECT issued_at, max(target_date) - issued_at FROM benchmarks"
            " WHERE station_id = {s:String} GROUP BY run_id, issued_at") if benchmarks_available() else ""
    rows = _client().query(
        "SELECT issued_at, max(h) FROM ("
        " SELECT issued_at, max(target_date) - issued_at AS h FROM forecasts"
        " WHERE station_id = {s:String} GROUP BY run_id, issued_at"
        f"{gr6j}) WHERE issued_at < {{d:Date}} GROUP BY issued_at ORDER BY issued_at DESC",
        parameters={"s": station_id, "d": last},
    ).result_rows
    return [(d, int(min(h, (last - d).days))) for d, h in rows if 1 <= min(h, (last - d).days) <= 90]


@st.cache_data(ttl=3600, show_spinner=False)
def window_runs(station_id: str, start, end) -> dict:
    """Observed flow plus, for each Timestral model and for GR6J, the run issued the day before start.

    Runs that reach `end` win over shorter ones; among those the newest wins.
    """
    ch = _client()
    p = {"s": station_id, "a": start, "b": end}
    observed = ch.query_df(
        "SELECT date, flow_m3s AS flow FROM observations FINAL WHERE station_id = {s:String} "
        "AND date BETWEEN {a:Date} - 14 AND {b:Date} AND flow_m3s IS NOT NULL ORDER BY date",
        parameters=p,
    )
    timestral = ch.query_df(
        "SELECT model, target_date AS date, p10, p50 AS estimate, p90 FROM forecasts "
        "WHERE station_id = {s:String} AND issued_at = {a:Date} - 1 "
        "AND target_date BETWEEN {a:Date} AND {b:Date} "
        "AND run_id IN (SELECT argMax(run_id, (covers, t)) FROM ("
        "  SELECT model, run_id, max(target_date) >= {b:Date} AS covers, max(created_at) AS t"
        "  FROM forecasts WHERE station_id = {s:String} AND issued_at = {a:Date} - 1"
        "  GROUP BY model, run_id) GROUP BY model) "
        "ORDER BY model, date",
        parameters=p,
    )
    gr6j = ch.query_df(
        "SELECT model, target_date AS date, q_sim AS estimate, calib_kge FROM benchmarks "
        "WHERE station_id = {s:String} AND issued_at = {a:Date} - 1 "
        "AND target_date BETWEEN {a:Date} AND {b:Date} "
        "AND run_id = (SELECT argMax(run_id, (covers, t)) FROM ("
        "  SELECT run_id, max(target_date) >= {b:Date} AS covers, max(created_at) AS t"
        "  FROM benchmarks WHERE station_id = {s:String} AND issued_at = {a:Date} - 1"
        "  GROUP BY run_id)) "
        "ORDER BY date",
        parameters=p,
    )
    out = {}
    for name, df, cols in (("observed", observed, ["date", "flow"]),
                           ("timestral", timestral, ["model", "date", "p10", "estimate", "p90"]),
                           ("gr6j", gr6j, ["model", "date", "estimate", "calib_kge"])):
        df = df if not df.empty else pd.DataFrame(columns=cols)
        out[name] = df.assign(date=pd.to_datetime(df["date"]))
    return out


def _forecast_sql() -> str:
    """The /forecast statement from sql/forecast.sql, with a parameterized horizon."""
    text = (REPO / "sql" / "forecast.sql").read_text(encoding="utf-8")
    stmt = next(s for s in text.split(";") if "/forecast?" in s)
    stmt = "\n".join(line for line in stmt.splitlines() if not line.strip().startswith("--"))
    fixed = "'&horizon=14'"
    if fixed not in stmt:
        raise RuntimeError("sql/forecast.sql changed: horizon is no longer '&horizon=14'")
    return stmt.replace(
        fixed, "'&horizon=', toString({horizon:UInt16}), '&model=', {model:String}"
    ).strip()


def tunnel_configured() -> bool:
    return bool(os.environ.get("FORECAST_TUNNEL") and os.environ.get("FORECAST_TOKEN"))


def _run_timestral(station_id: str, issued_at, horizon: int, model: str = "timestral") -> None:
    # Own client: the cached one may be serving the page from another thread.
    ch = clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
        send_receive_timeout=600,
    )
    ch.command(
        _forecast_sql(),
        parameters={
            "tunnel": os.environ["FORECAST_TUNNEL"].removeprefix("https://").rstrip("/"),
            "token": os.environ["FORECAST_TOKEN"],
            "station": station_id,
            "issued": issued_at.isoformat(),
            "horizon": horizon,
            "model": model,
        },
        settings={"http_receive_timeout": 300},
    )


@st.cache_resource
def _jobs() -> dict:
    """Backtest jobs shared by every session: (station, issued_at, horizon) -> job handles."""
    return {}


@st.cache_resource
def _executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2)


def start_backtest(station_id: str, issued_at, horizon: int, timestral: bool, gr6j: bool) -> dict:
    """Start the missing runs in the background; returns the job entry."""
    key = (station_id, issued_at, horizon)
    job = _jobs().setdefault(key, {})
    if timestral and "timestral" not in job:
        job["timestral"] = _executor().submit(_run_timestral, station_id, issued_at, horizon)
    if gr6j and "gr6j" not in job:
        log = Path(tempfile.gettempdir()) / f"gr6j_{station_id}_{issued_at}_{horizon}.log"
        with log.open("w") as out:
            job["gr6j"] = subprocess.Popen(
                [sys.executable, "-m", "benchmark.run", station_id, issued_at.isoformat(),
                 str(horizon), "--save"],
                cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
            )
        job["gr6j_log"] = log
        job["gr6j_started"] = time.time()
    return job


def job_status(station_id: str, issued_at, horizon: int) -> dict | None:
    """{'running': [...], 'errors': [...]} for the job of this window, or None."""
    job = _jobs().get((station_id, issued_at, horizon))
    if not job:
        return None
    running, errors = [], []
    fut = job.get("timestral")
    if fut is not None:
        if not fut.done():
            running.append("Timestral")
        elif fut.exception() is not None:
            errors.append(f"Timestral: {fut.exception()}")
    proc = job.get("gr6j")
    if proc is not None:
        code = proc.poll()
        if code is None:
            running.append("GR6J-CemaNeige")
        elif code != 0:
            tail = job["gr6j_log"].read_text(errors="replace").strip().splitlines()[-1:]
            errors.append(f"GR6J-CemaNeige: {tail[0] if tail else f'exit code {code}'}")
    return {"running": running, "errors": errors,
            "elapsed": time.time() - job.get("gr6j_started", time.time())}


def forget_job(station_id: str, issued_at, horizon: int) -> None:
    _jobs().pop((station_id, issued_at, horizon), None)


# ---------------------------------------------------------------- forecast for x days

@st.cache_data(ttl=3600, show_spinner=False)
def weather_forecast_end(station_id: str):
    """Last day covered by the stored Open-Meteo forecast, or None."""
    return _client().query(
        "SELECT max(date) FROM weather FINAL WHERE station_id = {s:String} AND kind = 'forecast'",
        parameters={"s": station_id},
    ).first_row[0]


def stored_forecast(station_id: str, issued_at, horizon: int, chateau: bool | None) -> dict | None:
    """Newest stored run issued at `issued_at` with exactly `horizon` days, or None.

    chateau=None accepts any model (a chateau request beyond the rain forecast runs plain
    Timestral, so its stored model name has no "chateau")."""
    p = {"s": station_id, "d": issued_at, "h": horizon}
    like = {True: "AND model LIKE '%chateau%'", False: "AND model NOT LIKE '%chateau%'",
            None: ""}[chateau]
    row = _client().query(
        "SELECT run_id, any(model) FROM forecasts WHERE station_id = {s:String} "
        f"AND issued_at = {{d:Date}} {like} GROUP BY run_id "
        "HAVING count() = {h:UInt16} ORDER BY max(created_at) DESC LIMIT 1",
        parameters=p,
    ).result_rows
    if not row:
        return None
    run_id, model = row[0]
    forecast = [
        {"date": d.isoformat(), "p10": a, "estimate": b, "p90": c}
        for d, a, b, c in _client().query(
            "SELECT target_date, p10, p50, p90 FROM forecasts WHERE run_id = {r:UUID} "
            "ORDER BY target_date", parameters={"r": run_id}).result_rows
    ]
    observed = [
        {"date": d.isoformat(), "observed": q}
        for d, q in _client().query(
            "SELECT date, flow_m3s FROM observations FINAL WHERE station_id = {s:String} "
            "AND date BETWEEN {d:Date} - 29 AND {d:Date} AND flow_m3s IS NOT NULL ORDER BY date",
            parameters=p).result_rows
    ]
    return {"model": model, "forecast": forecast, "observed": observed}


def run_forecast(station_id: str, issued_at, horizon: int, chateau: bool) -> None:
    """Run Timestral (or chateau) from ClickHouse SQL through the tunnel; blocks until stored."""
    _run_timestral(station_id, issued_at, horizon, "chateau" if chateau else "timestral")

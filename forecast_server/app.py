"""Timestral forecast server, called from ClickHouse Cloud through the url() table function.

ClickHouse cannot run Timestral itself in Cloud, so SQL calls this server over HTTP:

    INSERT INTO forecasts
    SELECT * FROM url('https://<tunnel>/forecast?station_id=X&issued_at=2025-06-01&horizon=14',
                      JSONEachRow, headers('X-Token' = '<FORECAST_TOKEN>'))

The server reads the history (only dates <= issued_at, so backtests have no leakage)
from ClickHouse, runs Timestral zero-shot on CPU, and returns one row per horizon step.
"""

import os
import uuid
from datetime import date, timedelta
from functools import lru_cache

import clickhouse_connect
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse
from timestral import TimestralForecaster

MODEL_ID = os.environ.get("TIMESTRAL_MODEL", "mistralai/Timestral-209M")
TOKEN = os.environ.get("FORECAST_TOKEN", "")
MAX_CONTEXT_DAYS = int(os.environ.get("MAX_CONTEXT_DAYS", "3650"))

app = FastAPI(title="Timestral forecast server")


@lru_cache(maxsize=1)
def forecaster() -> TimestralForecaster:
    return TimestralForecaster.from_pretrained(MODEL_ID)  # CPU by default


@lru_cache(maxsize=1)
def clickhouse():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
    )


def check_token(token: str | None) -> None:
    if TOKEN and token != TOKEN:
        raise HTTPException(status_code=401, detail="bad token")


def history(station_id: str, until: date) -> pd.Series:
    """Daily flow up to and including `until`, with NaN for missing days."""
    start = until - timedelta(days=MAX_CONTEXT_DAYS - 1)
    df = clickhouse().query_df(
        "SELECT date, flow_m3s FROM observations FINAL "
        "WHERE station_id = {s:String} AND date BETWEEN {a:Date} AND {b:Date} ORDER BY date",
        parameters={"s": station_id, "a": start, "b": until},
    )
    if df.empty:
        raise HTTPException(status_code=404, detail=f"no observations for {station_id} <= {until}")
    series = df.set_index(pd.to_datetime(df["date"]))["flow_m3s"].astype(float)
    full = pd.date_range(series.index.min(), pd.Timestamp(until), freq="D")
    return series.reindex(full)


def run_timestral(series: pd.Series, horizon: int) -> dict[str, np.ndarray]:
    fc = forecaster().forecast(series.to_numpy(dtype=np.float64, copy=True), prediction_length=horizon)
    # Single series input: squeeze to (horizon,). River flow cannot be negative.
    return {
        name: np.clip(np.asarray(fc.quantile(q)).reshape(-1), 0, None)
        for name, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
    }


def jsonl(df: pd.DataFrame) -> PlainTextResponse:
    return PlainTextResponse(df.to_json(orient="records", lines=True, date_format="iso"),
                             media_type="application/x-ndjson")


@app.get("/health")
def health() -> dict:
    return {"model": MODEL_ID, "loaded": forecaster.cache_info().currsize == 1}


@app.get("/forecast")
def forecast(
    station_id: str,
    issued_at: date,
    horizon: int = Query(14, ge=1, le=366),
    x_token: str | None = Header(default=None),
):
    """Forecast `horizon` days after `issued_at` using only data up to `issued_at`."""
    check_token(x_token)
    q = run_timestral(history(station_id, issued_at), horizon)
    out = pd.DataFrame({
        "run_id": str(uuid.uuid4()),
        "station_id": station_id,
        "issued_at": issued_at.isoformat(),
        "target_date": [(issued_at + timedelta(days=i + 1)).isoformat() for i in range(horizon)],
        **q,
        "model": MODEL_ID.split("/")[-1].lower(),
    })
    return jsonl(out)


@app.get("/anomaly")
def anomaly(
    station_id: str,
    end_date: date,
    window: int = Query(14, ge=1, le=90),
    x_token: str | None = Header(default=None),
):
    """Score the last `window` observed days against a Timestral forecast issued just before them.

    score = 0 inside [p10, p90]; outside, distance to the nearest bound divided by the
    interval width (so 1.0 means one interval-width beyond the bound). Negative = drier.
    """
    check_token(x_token)
    issued = end_date - timedelta(days=window)
    q = run_timestral(history(station_id, issued), window)
    observed = history(station_id, end_date).iloc[-window:].to_numpy()
    width = np.maximum(q["p90"] - q["p10"], 1e-6)
    score = np.where(observed < q["p10"], (observed - q["p10"]) / width,
                     np.where(observed > q["p90"], (observed - q["p90"]) / width, 0.0))
    out = pd.DataFrame({
        "run_id": str(uuid.uuid4()),
        "station_id": station_id,
        "date": [(issued + timedelta(days=i + 1)).isoformat() for i in range(window)],
        "observed": observed,
        **q,
        "score": score,
    }).dropna(subset=["observed"])
    return jsonl(out)

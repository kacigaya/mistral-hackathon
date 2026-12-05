"""Timestral forecast server, called from ClickHouse Cloud through the url() table function.

ClickHouse cannot run Timestral itself in Cloud, so SQL calls this server over HTTP:

    INSERT INTO forecasts
    SELECT * FROM url('https://<tunnel>/forecast?station_id=X&issued_at=2025-06-01&horizon=14',
                      JSONEachRow, headers('X-Token' = '<FORECAST_TOKEN>'))

The server reads flow through the issue date and uses only weather forecasts
available at that date by default. It runs Timestral zero-shot on CPU.
"""

import hmac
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

from model.features import checkpoint, hydro_day, model_name

CHECKPOINT = checkpoint()
NAME = model_name()
TOKEN = os.environ.get("FORECAST_TOKEN", "")
MAX_CONTEXT_DAYS = int(os.environ.get("MAX_CONTEXT_DAYS", "3650"))

app = FastAPI(title="Timestral forecast server")


@lru_cache(maxsize=1)
def forecaster() -> TimestralForecaster:
    return TimestralForecaster.from_pretrained(CHECKPOINT)  # CPU by default


@lru_cache(maxsize=1)
def clickhouse():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "default"),
        secure=True,
        connect_timeout=60,  # an idle Cloud service takes a few seconds to wake
    )


def check_token(token: str | None) -> None:
    if not TOKEN or not hmac.compare_digest(TOKEN.encode(), (token or "").encode()):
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


def weather(station_id: str, start: date, end: date, as_of: date) -> pd.DataFrame | None:
    """Daily precipitation and temperature from `start` to `end` as known covariates.

    rank 0 = CAMELS-FR, 1 = Open-Meteo observed, 2 = Open-Meteo forecast.
    Forecast rows are read as of `as_of`: a forecast fetched after the issue date cannot
    inform it.
    """
    df = clickhouse().query_df(
        "SELECT date, precip_mm, temp_c, 0 AS rank FROM observations FINAL "
        "WHERE station_id = {s:String} AND date BETWEEN {a:Date} AND {b:Date} AND precip_mm IS NOT NULL "
        "UNION ALL SELECT date, argMax(precip_mm, issued_at) AS precip_mm, "
        "argMax(temp_c, issued_at) AS temp_c, if(kind = 'observed', 1, 2) AS rank FROM weather FINAL "
        "WHERE station_id = {s:String} AND date BETWEEN {a:Date} AND {b:Date} "
        "AND (kind = 'observed' OR issued_at <= {d:Date}) GROUP BY date, rank",
        parameters={"s": station_id, "a": start, "b": end, "d": as_of},
    )
    return None if df.empty else df.assign(date=pd.to_datetime(df["date"]))


def covariates(station_id: str, context: pd.Series, horizon: int, future_kind: str):
    """(1, 2, T + horizon) array of precipitation and temperature, or None."""
    start = context.index[0].date()
    issued = context.index[-1].date()
    end = issued + timedelta(days=horizon)
    df = weather(station_id, start, end, issued)
    if df is None:
        return None
    past = df[(df["date"] <= pd.Timestamp(issued)) & (df["rank"] < 2)]
    # forecast: Open-Meteo forecast only (rank 2). observed: CAMELS-FR or Open-Meteo observed.
    future_ranks = (2,) if future_kind == "forecast" else (0, 1)
    future = df[(df["date"] > pd.Timestamp(issued)) & df["rank"].isin(future_ranks)]
    if future["date"].nunique() < horizon:
        return None
    wx = (pd.concat([past, future]).sort_values("rank").groupby("date")[["precip_mm", "temp_c", "rank"]]
          .last().reindex(pd.date_range(start, end, freq="D")))
    # Open-Meteo (rank 1, 2) onto the SAFRAN 06:00-06:00 UTC hydro-day, like CAMELS-FR (rank 0).
    wx["precip_mm"] = hydro_day(wx["precip_mm"], wx["rank"] >= 1)
    wx = wx[["precip_mm", "temp_c"]].interpolate(limit_direction="both").fillna(0.0)
    return wx.to_numpy(dtype=np.float64, copy=True).T[None]


def run_timestral(series: pd.Series, horizon: int, known=None) -> dict[str, np.ndarray]:
    kw = {"known_covariates": known} if known is not None else {}
    fc = forecaster().forecast(series.to_numpy(dtype=np.float64, copy=True)[None, None],
                               prediction_length=horizon, **kw)
    # Single series input: squeeze to (horizon,). River flow cannot be negative.
    return {
        name: np.clip(np.asarray(fc.quantile(q)).reshape(-1), 0, None)
        for name, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
    }


def timestral_from_frame(frame: pd.DataFrame, issues, horizon: int, batch: int = 32) -> dict:
    """Server Timestral (flow context + precip/temp covariates, observed weather) for many
    issue dates at once, built from a model.features frame. Used to calibrate the final band
    (model.layer_d.calibrate_band) on exactly the forecasts /forecast serves in backtests."""
    out = {k: [] for k in ("p10", "p50", "p90")}
    issues = pd.DatetimeIndex(issues)
    for i in range(0, len(issues), batch):
        ctx, cov = [], []
        for t0 in issues[i:i + batch]:
            idx = pd.date_range(t0 - pd.Timedelta(days=MAX_CONTEXT_DAYS - 1), t0)
            ext = idx.append(pd.date_range(t0 + pd.Timedelta(days=1), periods=horizon))
            ctx.append(frame["flow_m3s"].reindex(idx).to_numpy(dtype=np.float64))
            wx = frame[["precip_mm", "temp_c"]].reindex(ext).interpolate(limit_direction="both")
            cov.append(wx.fillna(0.0).to_numpy(dtype=np.float64).T)
        fc = forecaster().forecast(np.stack(ctx)[:, None].copy(), prediction_length=horizon,
                                   known_covariates=np.stack(cov).copy())
        for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            out[k].append(np.clip(np.asarray(fc.quantile(q)).reshape(-1, horizon), 0, None))
    return {k: np.concatenate(v) for k, v in out.items()}


def future_weather(station_id: str, issued_at: date, lat: float) -> pd.DataFrame:
    """Open-Meteo forecast after issued_at (precip on the SAFRAN hydro-day, Oudin PET)."""
    from benchmark.gr6j_cemaneige import pe_oudin

    wx = clickhouse().query_df(
        "SELECT date, argMax(precip_mm, issued_at) AS precip_mm, "
        "argMax(temp_c, issued_at) AS temp_c FROM weather FINAL WHERE station_id = {s:String} "
        "AND kind = 'forecast' AND date > {d:Date} AND issued_at <= {d:Date} GROUP BY date ORDER BY date",
        parameters={"s": station_id, "d": issued_at})
    future = wx.set_index(pd.to_datetime(wx["date"]))[["precip_mm", "temp_c"]].astype(float)
    future["precip_mm"] = hydro_day(future["precip_mm"])
    future["pet_mm"] = pe_oudin(future.index, future["temp_c"].to_numpy(), lat)
    return future


def station_frame(station_id: str, issued_at: date, horizon: int, suffix: str) -> pd.DataFrame:
    from model.features import load_frame

    frame = load_frame(station_id)
    needed = pd.Timestamp(issued_at + timedelta(days=horizon if suffix == "+meteo-obs" else 0))
    if frame.index.max() < needed:
        frame = load_frame(station_id, refresh=True)
    return frame


def chateau_ab(station_id: str, issued_at: date, horizon: int, suffix: str) -> dict | None:
    """Zero-shot Timestral layers A + B (log-anomaly target, EMA(P-PET) covariates) for any
    station: the chateau fallback when Layer D is not fitted. None without weather."""
    from model.features import forecast_ab
    from model.outlook import target_fit

    if suffix == "":
        return None
    frame = station_frame(station_id, issued_at, horizon, suffix)
    future = future_weather(station_id, issued_at, frame.attrs["lat"]) if suffix == "+meteo" else None
    q = forecast_ab(frame, target_fit(frame, issued_at), pd.Timestamp(issued_at), horizon, future)
    return {"p10": q[0.1], "p50": q[0.5], "p90": q[0.9]}


def add_storm_head(station_id: str, issued_at: date, horizon: int, q: dict, suffix: str,
                   q0: float) -> dict:
    """Combine Timestral quantiles with the Layer D storm increment (same weather source),
    then widen or narrow p10-p90 by the split-conformal band margin when it is calibrated."""
    from model.layer_d import apply_band, combine, load_layer_d, storm_increment

    ld = load_layer_d(station_id)
    if ld is None:
        raise HTTPException(status_code=409, detail=f"Layer D is not fitted for {station_id}")
    if suffix == "":
        return q  # no weather at all: nothing to drive the storm head
    frame = station_frame(station_id, issued_at, horizon, suffix)
    future = future_weather(station_id, issued_at, frame.attrs["lat"]) if suffix == "+meteo" else None
    inc = storm_increment(ld, frame, pd.Timestamp(issued_at), horizon, future)
    return apply_band(combine(q, inc, q0), getattr(ld, "band_margin", None), ld.eps)


def jsonl(df: pd.DataFrame) -> PlainTextResponse:
    return PlainTextResponse(df.to_json(orient="records", lines=True, date_format="iso"),
                             media_type="application/x-ndjson")


@app.get("/health")
def health() -> dict:
    return {"model": NAME, "loaded": forecaster.cache_info().currsize == 1}


@app.get("/forecast")
def forecast(
    station_id: str,
    issued_at: date,
    horizon: int = Query(14, ge=1, le=366),
    weather: str = Query("auto", pattern="^(auto|forecast|observed|none)$"),
    model: str = Query("timestral", pattern="^(timestral|chateau)$"),
    x_token: str | None = Header(default=None),
):
    """Forecast `horizon` days after `issued_at` using only data up to `issued_at`.

    weather=auto or forecast uses weather issued by the cutoff when available.
    weather=none uses flow only. weather=observed is a perfect-weather diagnostic.
    model=chateau adds the Layer D storm head (model/layer_d.py): each quantile becomes
    Q0 + max(Timestral rise, storm increment), so a storm Timestral misses is not lost, and
    p10-p90 gets the per-lead split-conformal margin. Stations without a fitted Layer D (most
    of the 654) fall back to zero-shot Timestral layers A + B ("-chateau-ab").
    """
    check_token(x_token)
    context = history(station_id, issued_at)
    known, suffix = None, ""
    if weather in ("auto", "forecast"):
        known = covariates(station_id, context, horizon, "forecast")
        suffix = "+meteo" if known is not None else ""
    if weather == "observed":
        # Backtest: the rain that actually fell, like a perfect weather forecast.
        known = covariates(station_id, context, horizon, "observed")
        suffix = "+meteo-obs" if known is not None else ""
    name = NAME
    fitted = False
    if model == "chateau" and suffix:
        from model.layer_d import load_layer_d

        fitted = load_layer_d(station_id) is not None
    ab = chateau_ab(station_id, issued_at, horizon, suffix) if model == "chateau" and not fitted else None
    if ab is not None:
        q, name = ab, name + "-chateau-ab"
    else:
        q = run_timestral(context, horizon, known)
        if fitted:
            q = add_storm_head(station_id, issued_at, horizon, q, suffix, float(context.iloc[-1]))
            name += "-chateau"
    out = pd.DataFrame({
        "run_id": str(uuid.uuid4()),
        "station_id": station_id,
        "issued_at": issued_at.isoformat(),
        "target_date": [(issued_at + timedelta(days=i + 1)).isoformat() for i in range(horizon)],
        **q,
        "model": name + suffix,
        "model_size_m": 28,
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
    The forecast is conditioned on the weather that was observed over the window.
    """
    check_token(x_token)
    issued = end_date - timedelta(days=window)
    context = history(station_id, issued)
    # Observed weather is fair here: was the flow abnormal given the rain that fell?
    known = covariates(station_id, context, window, "observed")
    q = run_timestral(context, window, known)
    dates = pd.date_range(issued + timedelta(days=1), end_date, freq="D")
    observed = history(station_id, end_date).reindex(dates).to_numpy()
    width = np.maximum(q["p90"] - q["p10"], 1e-6)
    score = np.where(observed < q["p10"], (observed - q["p10"]) / width,
                     np.where(observed > q["p90"], (observed - q["p90"]) / width, 0.0))
    out = pd.DataFrame({
        "run_id": str(uuid.uuid4()),
        "station_id": station_id,
        "date": dates.strftime("%Y-%m-%d"),
        "issued_at": issued.isoformat(),
        "model": NAME if known is None else NAME + "+meteo-obs",
        "model_size_m": 28,
        "observed": observed,
        **q,
        "score": score,
    }).dropna(subset=["observed"])
    return jsonl(out)

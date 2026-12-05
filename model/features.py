"""Timestral-Chat'Eau shared data and layers A (log-anomaly target) and B (water-balance covariates).

Every layer imports from here so all of them see the same daily frame and transforms.

    frame = load_frame("U122401001")                 # daily flow, precip, temp, pet since 1970
    fit = fit_target(frame, train_end="2015-12-31")  # eps and S_doy from the training years
    q = forecast_ab(frame, fit, issued_at, horizon)  # Timestral quantiles in m3/s
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[1] / "models_cache"
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Timestral-28M"
MODEL_ID = "mistralai/Timestral-28M"
CONTEXT_DAYS = 2920
EMA_SPANS = (14, 60, 180)
EMA_WARMUP_START = "1980-01-01"
QUANTILES = (0.1, 0.5, 0.9)
# Open-Meteo days run 00-24 Europe/Paris; SAFRAN (CAMELS-FR) days run 06:00-06:00 UTC, i.e.
# 07:00/08:00-07:00/08:00 in Paris. About 7 of a SAFRAN day's 24 hours fall on the next
# Open-Meteo day, so P_hd(d) = (1 - HYDRO_W) * P_om(d) + HYDRO_W * P_om(d + 1). On 5 stations,
# the lag correlation of rain with flow rises in 2022-2026 matched the 2005-2021 SAFRAN one best
# for weights 0.25-0.5 (0 = unshifted was the worst but one); 0.3 is the physical value.
HYDRO_W = 0.3
FRAME_VERSION = 2  # bump to rebuild cached frames (2: Open-Meteo precip on the SAFRAN hydro-day)


# --- data -----------------------------------------------------------------------------

def hydro_day(precip: pd.Series, open_meteo: pd.Series | None = None) -> pd.Series:
    """Move Open-Meteo daily precipitation onto the SAFRAN 06:00-06:00 UTC hydro-day.

    precip: daily series on a regular date index. open_meteo: boolean series, True where the
    value comes from Open-Meteo (None: all of it). SAFRAN days are left unchanged. On the last
    Open-Meteo day, whose next day is unknown, the value is kept as is.
    """
    p = precip.astype(float)
    om = pd.Series(True, index=p.index) if open_meteo is None else open_meteo.reindex(p.index).fillna(False).astype(bool)
    nxt = p.shift(-1)
    shifted = (1 - HYDRO_W) * p + HYDRO_W * nxt.fillna(p)
    return p.where(~om | p.isna(), shifted.where(nxt.notna(), p))


def load_frame(station_id: str, refresh: bool = False) -> pd.DataFrame:
    """Daily frame indexed by date: flow_m3s, precip_mm, temp_c, pet_mm (+ lat, area attrs).

    Weather: CAMELS-FR (SAFRAN) up to 2021, then Open-Meteo observed. Cached as parquet in
    models_cache/; pass refresh=True after new data is loaded into ClickHouse.
    """
    path = CACHE / f"{station_id}.parquet"
    if path.exists() and not refresh:
        attrs = {k: float(v) for k, v in pd.read_json(path.with_suffix(".json"), typ="series").items()}
        if attrs.get("version") == FRAME_VERSION:
            df = pd.read_parquet(path)
            df.attrs = attrs
            return df
    from ingest.ch import client

    ch = client()
    lat, area = ch.query("SELECT lat, area_km2 FROM stations FINAL WHERE station_id = {s:String}",
                         parameters={"s": station_id}).first_row
    flow = ch.query_df("SELECT date, flow_m3s FROM observations FINAL WHERE station_id = {s:String}",
                       parameters={"s": station_id})
    wx = ch.query_df(
        "SELECT date, argMax(precip_mm, src) AS precip_mm, argMax(temp_c, src) AS temp_c, max(src) AS wx_src FROM ("
        " SELECT date, precip_mm, temp_c, 0 AS src FROM observations FINAL"
        " WHERE station_id = {s:String} AND precip_mm IS NOT NULL"
        " UNION ALL SELECT date, argMax(precip_mm, issued_at) AS precip_mm,"
        " argMax(temp_c, issued_at) AS temp_c, 1 AS src FROM weather FINAL"
        " WHERE station_id = {s:String} AND kind = 'observed' GROUP BY date) GROUP BY date",
        parameters={"s": station_id})
    flow = flow.set_index(pd.to_datetime(flow["date"]))["flow_m3s"].astype(float)
    wx = wx.set_index(pd.to_datetime(wx["date"]))
    idx = pd.date_range(min(flow.index.min(), wx.index.min()), max(flow.index.max(), wx.index.max()))
    df = pd.DataFrame(index=idx)
    df["flow_m3s"] = flow.reindex(idx)
    df[["precip_mm", "temp_c"]] = wx[["precip_mm", "temp_c"]].astype(float).reindex(idx)
    df["precip_mm"] = hydro_day(df["precip_mm"], wx["wx_src"].reindex(idx) == 1)
    from benchmark.gr6j_cemaneige import pe_oudin

    df["pet_mm"] = pe_oudin(idx, df["temp_c"].interpolate(limit_direction="both").to_numpy(), lat)
    df.attrs = {"lat": float(lat), "area_km2": float(area), "version": FRAME_VERSION}
    CACHE.mkdir(exist_ok=True)
    df.to_parquet(path)
    pd.Series(df.attrs).to_json(path.with_suffix(".json"))
    return df


# --- layer A: log-anomaly target --------------------------------------------------------

@dataclass
class TargetFit:
    eps: float            # 0.01 * mean training flow
    s_doy: np.ndarray     # 366 values: 31-day circular median of training flow by day of year


def fit_target(frame: pd.DataFrame, train_end: str, train_start: str | None = None) -> TargetFit:
    q = frame["flow_m3s"].loc[train_start:train_end].dropna()
    eps = 0.01 * float(q.mean())
    doy = q.index.dayofyear.to_numpy() - 1  # 0..365
    vals = q.to_numpy()
    s = np.empty(366)
    for d in range(366):
        dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))  # circular distance
        s[d] = np.median(vals[dist <= 15])  # 31-day window
    return TargetFit(eps=eps, s_doy=s)


def seasonal(fit: TargetFit, dates: pd.DatetimeIndex) -> np.ndarray:
    return fit.s_doy[dates.dayofyear.to_numpy() - 1]


def to_anomaly(q: np.ndarray, dates: pd.DatetimeIndex, fit: TargetFit) -> np.ndarray:
    """a_t = ln(Q_t + eps) - ln(S_doy + eps)."""
    return np.log(np.asarray(q, float) + fit.eps) - np.log(seasonal(fit, dates) + fit.eps)


def from_anomaly(a: np.ndarray, dates: pd.DatetimeIndex, fit: TargetFit) -> np.ndarray:
    """Inverse of to_anomaly; works on (..., horizon) arrays aligned with `dates`."""
    s = seasonal(fit, dates)
    return np.maximum(np.exp(np.asarray(a, float) + np.log(s + fit.eps)) - fit.eps, 0.0)


# --- layer B: water-balance covariates --------------------------------------------------

def ema_covariates(precip: pd.Series, pet: pd.Series) -> pd.DataFrame:
    """Causal EMA of (P - PET) at spans 14, 60 and 180 days, warmed up from 1980.

    Pass the full series (observed up to the issue date, then the weather forecast or ESP
    member for the horizon). Missing days count as P - PET = 0 after interpolation of PET.
    """
    wb = (precip.fillna(0.0) - pet.interpolate(limit_direction="both")).loc[EMA_WARMUP_START:]
    return pd.DataFrame({f"ema{s}": wb.ewm(span=s, adjust=False).mean() for s in EMA_SPANS})


# --- Timestral with layers A and B ------------------------------------------------------

def checkpoint() -> str:
    ref = os.environ.get(
        "TIMESTRAL_MODEL",
        str(MODEL_DIR) if (MODEL_DIR / "model.safetensors").is_file() else MODEL_ID,
    )
    if ref == MODEL_ID:
        return ref
    local = ROOT / Path(ref).expanduser()
    if local.name != "Timestral-28M":
        raise ValueError("TIMESTRAL_MODEL must point to Timestral-28M.")
    return str(local)


@lru_cache(maxsize=1)
def forecaster():
    from timestral import TimestralForecaster

    return TimestralForecaster.from_pretrained(checkpoint())


def model_name() -> str:
    return MODEL_DIR.name.lower()


def forecast_ab(frame: pd.DataFrame, fit: TargetFit, issued_at, horizon: int,
                future_weather: pd.DataFrame | None = None,
                quantiles=QUANTILES, return_anomaly: bool = False) -> dict[float, np.ndarray]:
    """Zero-shot Timestral on the log-anomaly target with EMA(P-PET) known covariates.

    future_weather: DataFrame indexed by the horizon dates with precip_mm and pet_mm (a weather
    forecast or an ESP member). If None, the observed weather in `frame` is used (oracle, for
    backtests only). Returns {quantile: array(horizon)} in m3/s, or in anomaly space if
    return_anomaly=True.
    """
    issued_at = pd.Timestamp(issued_at)
    ctx_idx = pd.date_range(issued_at - pd.Timedelta(days=CONTEXT_DAYS - 1), issued_at)
    hor_idx = pd.date_range(issued_at + pd.Timedelta(days=1), periods=horizon)
    a_ctx = to_anomaly(frame["flow_m3s"].reindex(ctx_idx).to_numpy(), ctx_idx, fit)

    past = frame.loc[:issued_at, ["precip_mm", "pet_mm"]]
    fut = (frame.reindex(hor_idx)[["precip_mm", "pet_mm"]] if future_weather is None
           else future_weather.reindex(hor_idx)[["precip_mm", "pet_mm"]])
    wx = pd.concat([past, fut])
    cov = ema_covariates(wx["precip_mm"], wx["pet_mm"]).reindex(ctx_idx.append(hor_idx))
    known = cov.ffill().fillna(0.0).to_numpy(dtype=np.float64).T[None].copy()  # (1, 3, T+h)

    fc = forecaster().forecast(a_ctx[None, None].copy(), prediction_length=horizon,
                               known_covariates=known, symmetric_averaging=True,
                               clip_nonnegative=False)
    out = {q: np.asarray(fc.quantile(q)).reshape(-1) for q in quantiles}
    return out if return_anomaly else {q: from_anomaly(v, hor_idx, fit) for q, v in out.items()}

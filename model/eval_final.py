"""Final 2016-2025 comparison of the candidate forecasters on one station.

Issues every 14 days, horizon 14, observed weather over the horizon for every candidate
(oracle weather, so absolute scores are optimistic but the comparison is fair).

Candidates:
  raw          Timestral on flow only (no weather)
  t_rain       Timestral on flow + daily precipitation and temperature (zero-shot, as the server)
  ab           layers A+B: log-anomaly target + EMA(P-PET) covariates (zero-shot Timestral)
  t_rain_d     t_rain + Layer D storm head
  ab_d         ab + Layer D storm head
GR6J-CemaNeige is scored separately on the issues stored in `benchmarks`.

Usage: python -m model.eval_final [--station U122401001]
"""

import argparse

import numpy as np
import pandas as pd

from model.features import fit_target, forecast_ab, forecaster, load_frame
from model.layer_d import get_layer_d, storm_increment

Q = (0.1, 0.5, 0.9)
H = 14
CONTEXT = 3650  # same as the forecast server


def t_rain(frame: pd.DataFrame, issued: pd.Timestamp, weather: bool) -> dict:
    ctx = pd.date_range(issued - pd.Timedelta(days=CONTEXT - 1), issued)
    y = frame["flow_m3s"].reindex(ctx).to_numpy(copy=True)
    kw = {}
    if weather:
        full = ctx.append(pd.date_range(issued + pd.Timedelta(days=1), periods=H))
        wx = frame.reindex(full)[["precip_mm", "temp_c"]].interpolate(limit_direction="both")
        kw["known_covariates"] = wx.fillna(0.0).to_numpy(dtype=np.float64).T[None].copy()
    fc = forecaster().forecast(y[None, None], prediction_length=H, **kw)
    return {q: np.clip(np.asarray(fc.quantile(q)).reshape(-1), 0, None) for q in Q}


def with_storm(base: dict, inc: dict, q0: float) -> dict:
    return {q: np.maximum(q0 + np.maximum(base[q] - q0, inc[q]), 0.0) for q in Q}


def scores(pred: dict, obs: np.ndarray, q20: float) -> dict:
    p50 = pred[0.5]
    pin = np.mean([np.mean(np.maximum(q * (obs - pred[q]), (q - 1) * (obs - pred[q]))) for q in Q])
    low = obs < q20
    return {
        "MAE": np.mean(np.abs(p50 - obs)),
        "coverage": np.mean((obs >= pred[0.1]) & (obs <= pred[0.9])),
        "pinball": pin,
        "low-flow MAE": np.mean(np.abs(p50[low] - obs[low])) if low.any() else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="U122401001")
    station = ap.parse_args().station

    frame = load_frame(station)
    fit = fit_target(frame, "2015-12-31", "1990-01-01")
    ld = get_layer_d(station, frame)
    q20 = float(frame["flow_m3s"].loc["1990":"2015"].quantile(0.2))

    preds = {k: [] for k in ("raw", "t_rain", "ab", "t_rain_d", "ab_d")}
    obs_all, issues = [], pd.date_range("2016-01-01", "2025-11-01", freq="14D")
    for i, issued in enumerate(issues):
        obs = frame["flow_m3s"].reindex(pd.date_range(issued + pd.Timedelta(days=1), periods=H)).to_numpy()
        if np.isnan(obs).any():
            continue
        q0 = float(frame["flow_m3s"].loc[issued])
        inc = storm_increment(ld, frame, issued, H)
        base = {"raw": t_rain(frame, issued, False), "t_rain": t_rain(frame, issued, True),
                "ab": forecast_ab(frame, fit, issued, H)}
        base["t_rain_d"] = with_storm(base["t_rain"], inc, q0)
        base["ab_d"] = with_storm(base["ab"], inc, q0)
        for k, v in base.items():
            preds[k].append(v)
        obs_all.append(obs)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(issues)} issues")

    obs = np.concatenate(obs_all)
    rows = {}
    for k, lst in preds.items():
        rows[k] = scores({q: np.concatenate([p[q] for p in lst]) for q in Q}, obs, q20)
    table = pd.DataFrame(rows).T.round(3)
    print(f"\n{station}: {len(obs_all)} issues x {H} days = {len(obs)} points, Q20 = {q20:.3f} m3/s")
    print(table.to_string())
    table.to_csv(f"models_cache/eval_final_{station}.csv")


if __name__ == "__main__":
    main()

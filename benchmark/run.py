"""Run the GR6J-CemaNeige benchmark for one station and forecast date.

Calibration uses flows strictly up to `issued_at` (10 years after a 1-year warm-up), so the
backtest window is out of sample. The simulation over the window is driven by observed
weather, like a perfect weather forecast.

Usage: python -m benchmark.run U122401001 2021-06-30 [horizon] [--save]

--save inserts the result into the ClickHouse `benchmarks` table.
"""

import sys
import time
import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd

from benchmark import gr6j_cemaneige as gr

CALIB_YEARS = 10
WARMUP_DAYS = 365


def load_inputs(ch, station_id: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    lat, area, hypso = ch.query(
        "SELECT lat, area_km2, hypso FROM stations FINAL WHERE station_id = {s:String}",
        parameters={"s": station_id},
    ).first_row
    p = {"s": station_id, "a": start, "b": end}
    flow = ch.query_df(
        "SELECT date, flow_m3s FROM observations FINAL WHERE station_id = {s:String} "
        "AND date BETWEEN {a:Date} AND {b:Date}", parameters=p)
    # Weather: CAMELS-FR (SAFRAN) up to 2021, then Open-Meteo observed.
    wx = ch.query_df(
        "SELECT date, argMax(precip_mm, src) AS precip_mm, argMax(temp_c, src) AS temp_c FROM ("
        " SELECT date, precip_mm, temp_c, 0 AS src FROM observations FINAL"
        " WHERE station_id = {s:String} AND date BETWEEN {a:Date} AND {b:Date} AND precip_mm IS NOT NULL"
        " UNION ALL SELECT date, precip_mm, temp_c, 1 AS src FROM weather FINAL"
        " WHERE station_id = {s:String} AND kind = 'observed' AND date BETWEEN {a:Date} AND {b:Date}"
        ") GROUP BY date", parameters=p)
    idx = pd.date_range(start, end, freq="D")
    df = pd.DataFrame(index=idx)
    df["flow_m3s"] = flow.set_index(pd.to_datetime(flow["date"]))["flow_m3s"].astype(float).reindex(idx)
    w = wx.set_index(pd.to_datetime(wx["date"])).reindex(idx)
    df["precip_mm"], df["temp_c"] = w["precip_mm"].astype(float), w["temp_c"].astype(float)
    return df, {"lat": lat, "area": area, "hypso": np.asarray(hypso, float)}


def run(ch, station_id: str, issued_at: date, horizon: int) -> pd.DataFrame:
    calib_start = issued_at - timedelta(days=365 * CALIB_YEARS + WARMUP_DAYS)
    end = issued_at + timedelta(days=horizon)
    df, meta = load_inputs(ch, station_id, calib_start, end)
    if len(meta["hypso"]) != 101:
        raise ValueError(f"no hypsometry for {station_id}")
    if df.loc[:pd.Timestamp(issued_at), "precip_mm"].isna().mean() > 0.05:
        raise ValueError("weather missing for the calibration period")
    if df.loc[pd.Timestamp(issued_at) + pd.Timedelta(days=1):, "precip_mm"].isna().any():
        raise ValueError("observed weather does not cover the backtest window yet")
    f = gr.forcing(df.index, df["precip_mm"].to_numpy(), df["temp_c"].to_numpy(),
                   meta["hypso"], meta["lat"])
    to_mm = 86.4 / meta["area"]
    n_cal = int((df.index <= pd.Timestamp(issued_at)).sum())
    f_cal = {k: v[:n_cal] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(df) else v
             for k, v in f.items()}
    params, kge = gr.calibrate(f_cal, df["flow_m3s"].to_numpy()[:n_cal] * to_mm, WARMUP_DAYS)
    q = gr.simulate(params, f) / to_mm
    window = df.index > pd.Timestamp(issued_at)
    return pd.DataFrame({
        "run_id": str(uuid.uuid4()),
        "station_id": station_id,
        "issued_at": issued_at.isoformat(),
        "target_date": [d.date().isoformat() for d in df.index[window]],
        "q_sim": q[window],
        "model": "gr6j-cemaneige",
        "calib_start": (calib_start + timedelta(days=WARMUP_DAYS)).isoformat(),
        "calib_kge": kge,
        "params": [list(map(float, params))] * int(window.sum()),
    })


BENCH_COLUMNS = ["run_id", "station_id", "issued_at", "target_date", "q_sim", "model",
                 "calib_start", "calib_kge", "params"]


def save(ch, out: pd.DataFrame) -> None:
    """Insert one run into `benchmarks`."""
    rows = [[uuid.UUID(r.run_id), r.station_id, date.fromisoformat(r.issued_at),
             date.fromisoformat(r.target_date), float(r.q_sim), r.model,
             date.fromisoformat(r.calib_start), float(r.calib_kge), list(r.params)]
            for r in out.itertuples(index=False)]
    ch.insert("benchmarks", rows, column_names=BENCH_COLUMNS)


if __name__ == "__main__":
    from ingest.ch import client

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    station, issued = args[0], date.fromisoformat(args[1])
    horizon = int(args[2]) if len(args) > 2 else 14
    ch = client()
    t = time.time()
    out = run(ch, station, issued, horizon)
    print(f"{time.time() - t:.0f}s, calibration KGE {out['calib_kge'].iloc[0]:.3f}")
    print(out[["target_date", "q_sim"]].round(3).to_string(index=False))
    if "--save" in sys.argv:
        save(ch, out)
        print(f"saved run {out['run_id'].iloc[0]} to benchmarks")

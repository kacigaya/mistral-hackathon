"""Run the GR6J-CemaNeige benchmark for one station and forecast date.

Calibration uses flows strictly up to `issued_at` (10 years after a 1-year warm-up), so the
backtest window is out of sample. The simulation over the window is driven by observed
weather, like a perfect weather forecast.

Usage: python -m benchmark.run U122401001 2021-06-30 [horizon] [--save]
       python -m benchmark.run --calibrate U122401001
       python -m benchmark.run --import-params U122401001 path/to/U122401001_params.csv

--save inserts the result into the ClickHouse `benchmarks` table.

--calibrate fits the station once on Dec 2022 - Nov 2025 (Hub'Eau flows, Open-Meteo weather,
one consistent source) and saves the parameters in models_cache/. Later runs issued on or after
the end of that period reuse them, so a backtest takes about a second instead of minutes.
"""

import json

import sys
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import gr6j_cemaneige as gr

CALIB_YEARS = 10
WARMUP_DAYS = 365
# Fixed calibration for the demo rivers: backtests must be issued on or after FIXED_END.
FIXED_WARMUP = date(2021, 12, 1)
FIXED_START = date(2022, 12, 1)
FIXED_END = date(2025, 11, 30)
CACHE = Path(__file__).resolve().parents[1] / "models_cache"


def params_path(station_id: str) -> Path:
    return CACHE / f"gr6j_{station_id}.json"


def calibrate_fixed(ch, station_id: str) -> dict:
    """Calibrate once on FIXED_START..FIXED_END (1-year warm-up) and save the parameters."""
    df, meta = load_inputs(ch, station_id, FIXED_WARMUP, FIXED_END)
    if df["precip_mm"].isna().mean() > 0.05:
        raise ValueError(f"weather missing for {station_id} in the calibration period")
    f = gr.forcing(df.index, df["precip_mm"].to_numpy(), df["temp_c"].to_numpy(),
                   meta["hypso"], meta["lat"])
    warmup = int((df.index < pd.Timestamp(FIXED_START)).sum())
    params, kge = gr.calibrate(f, df["flow_m3s"].to_numpy() * 86.4 / meta["area"], warmup)
    out = {"params": list(map(float, params)), "kge": float(kge),
           "mean_an_solid": list(map(float, f["mean_an_solid"])),
           "calib_start": FIXED_START.isoformat(), "calib_end": FIXED_END.isoformat()}
    CACHE.mkdir(exist_ok=True)
    params_path(station_id).write_text(json.dumps(out))
    return out


def import_params(station_id: str, csv_path: str) -> dict:
    """Save parameters fitted by airGR (gr6j_cemaneige_worker.R fit mode) for reuse.

    Columns X1..X6, CNX1, CNX2 (CemaNeige CTG, Kf: same order as gr.PARAM_NAMES),
    msp1..msp5 and log_nse. Assumes the fixed calibration period of the exported inputs.
    """
    row = pd.read_csv(csv_path).iloc[0]
    snow = "CNX1" in row.index  # gr6j_worker.R fits GR6J alone (6 parameters, no CemaNeige)
    names = ["X1", "X2", "X3", "X4", "X5", "X6"] + (["CNX1", "CNX2"] if snow else [])
    out = {"params": [float(row[c]) for c in names],
           "kge": float(row["log_nse"]),  # airGR criterion: NSE on log flows
           "mean_an_solid": [float(row[f"msp{i}"]) for i in range(1, 6)] if snow else None,
           "model": "gr6j-cemaneige" if snow else "gr6j",
           "calib_start": FIXED_START.isoformat(), "calib_end": FIXED_END.isoformat(),
           "source": f"airGR {row.get('airgr', '')}"}
    CACHE.mkdir(exist_ok=True)
    params_path(station_id).write_text(json.dumps(out))
    return out


def run_fixed(ch, station_id: str, issued_at: date, horizon: int, saved: dict) -> pd.DataFrame:
    """Simulate with the saved parameters from FIXED_WARMUP to the end of the window."""
    end = issued_at + timedelta(days=horizon)
    df, meta = load_inputs(ch, station_id, FIXED_WARMUP, end)
    if df.loc[pd.Timestamp(issued_at) + pd.Timedelta(days=1):, "precip_mm"].isna().any():
        raise ValueError("observed weather does not cover the backtest window yet")
    f = gr.forcing(df.index, df["precip_mm"].to_numpy(), df["temp_c"].to_numpy(),
                   meta["hypso"], meta["lat"])
    params = np.asarray(saved["params"])
    if len(params) == 6:  # GR6J alone: basin rain and Oudin PET, no snow module
        q = gr.gr6j(np.nan_to_num(df["precip_mm"].to_numpy()), f["pe"], params)
    else:
        f["mean_an_solid"] = np.asarray(saved["mean_an_solid"])
        q = gr.simulate(params, f)
    q = q / (86.4 / meta["area"])
    window = df.index > pd.Timestamp(issued_at)
    return pd.DataFrame({
        "run_id": str(uuid.uuid4()), "station_id": station_id,
        "issued_at": issued_at.isoformat(),
        "target_date": [d.date().isoformat() for d in df.index[window]],
        "q_sim": q[window], "model": saved.get("model", "gr6j-cemaneige"),
        "calib_start": saved["calib_start"], "calib_kge": saved["kge"],
        "params": [list(params)] * int(window.sum()),
    })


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
    path = params_path(station_id)
    if path.exists() and issued_at >= FIXED_END:
        return run_fixed(ch, station_id, issued_at, horizon, json.loads(path.read_text()))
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
    if "--import-params" in sys.argv:
        res = import_params(args[0], args[1])
        print(f"{args[0]}: imported {res['source']}, log-NSE {res['kge']:.3f}")
        sys.exit(0)
    if "--calibrate" in sys.argv:
        t = time.time()
        res = calibrate_fixed(client(), args[0])
        print(f"{args[0]}: {time.time() - t:.0f}s, KGE {res['kge']:.3f} on {res['calib_start']}..{res['calib_end']}")
        sys.exit(0)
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

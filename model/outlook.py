"""Live 14-day NWP and 90-day seasonal ESP flow outlooks (Timestral layers A + B).

    df  = blended_nwp("U122401001", "2026-12-05")   # 14 days of precip/temp/pet, one model per lead
    run = outlook_14d("U122401001")                  # inserts into `outlooks`, returns the table
    run = outlook_90d("U122401001")

Run for stations: python -m model.outlook [--stations U122401001,...]
(load the NWP first with python -m ingest.load_nwp).

Seamless NWP blend (lead 1 = the NWP issue day, the first day after the last observed flow):

    lead days | primary model                 | fallback order when a day is missing
    ----------+-------------------------------+--------------------------------------
      1 - 2   | AROME France (1.3 km)         | ARPEGE, ECMWF, GFS
      3 - 4   | ARPEGE Europe (0.1 deg)       | ECMWF, GFS
      5 - 10  | ECMWF IFS 0.25                | GFS
     11 - 14  | GFS seamless                  | ECMWF

The spec asks for AROME/ARPEGE over 4 days; Open-Meteo's AROME France only yields ~2 full days,
so ARPEGE (4 days) takes leads 3-4. Precipitation and temperature are coalesced independently
in the fallback order; PET is Oudin from the blended temperature.

ESP (Ensemble Streamflow Prediction): 12 historical weather years evenly spaced between 1982 and
2014 (np.linspace(1982, 2014, 12).round()). Each member replays the SAFRAN precip/temp/PET of the
same calendar window, starting in that year, onto the 90 horizon days. A window that crosses New
Year (e.g. Dec -> Mar) continues into year + 1, so capping start years at 2014 keeps every window
inside 1982-2015. Feb 29 is handled by calendar-shifting with pd.DateOffset(years=...): a target
Feb 29 maps to Feb 28 of a non-leap analog year, and a leap analog's Feb 29 is skipped.

Combining members (90d): each member's Timestral (p10, p50, p90) is turned into a split-normal
distribution in log(Q + eps) space (median = p50, left/right sigmas from p10 and p90). The
outlook quantiles are those of the equal-weight mixture of the 12 members, so they include both
the weather spread across years and Timestral's own uncertainty. Per-member medians are kept in
the returned frame's attrs["member_p50"] for inspection.

Layers C and D (built separately) plug in through LAYER_HOOKS: each hook receives the station,
the horizon kind, the origin date, the horizon dates and the quantile dict, and returns the
adjusted quantile dict plus a model-name suffix; they run before the insert.
"""

import uuid
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from benchmark.gr6j_cemaneige import pe_oudin
from model.features import fit_target, forecast_ab, hydro_day, load_frame, model_name

MODEL_WEATHER = {"14d": "nwp", "90d": "esp"}
TRAIN_END, TRAIN_START = "2015-12-31", "1990-01-01"
ESP_FIRST, ESP_LAST = 1982, 2014
QS = (0.1, 0.5, 0.9)
Z90 = 1.2815515655446004  # standard normal 0.9 quantile

# (first lead, last lead, models in priority order)
LEAD_TABLE = [
    (1, 2, ["arome", "arpege", "ecmwf", "gfs"]),
    (3, 4, ["arpege", "ecmwf", "gfs"]),
    (5, 10, ["ecmwf", "gfs"]),
    (11, 14, ["gfs", "ecmwf"]),
]

# Hook signature: (station_id, horizon_kind, issued_at, dates, {q: array}) -> ({q: array}, suffix)
# Layers C/D register here, e.g. LAYER_HOOKS.append(apply_layer_c); suffix like "+c".
LAYER_HOOKS: list[Callable] = []


def target_fit(frame: pd.DataFrame, issued_at) -> "TargetFit":
    """Layer A fit for any of the 654 stations, without leakage past issued_at.

    TRAIN_START..TRAIN_END (1990-2015) when that holds at least 5 years of flow before
    issued_at; otherwise every observed day up to issued_at (short or recent records)."""
    end = min(pd.Timestamp(TRAIN_END), pd.Timestamp(issued_at))
    if frame["flow_m3s"].loc[TRAIN_START:end].count() >= 5 * 365:
        return fit_target(frame, end, TRAIN_START)
    if frame["flow_m3s"].loc[:issued_at].count() < 365:
        raise ValueError("less than a year of observed flow before the issue date")
    return fit_target(frame, pd.Timestamp(issued_at))


def _ch():
    from ingest.ch import client

    return client()


# --- weather inputs ---------------------------------------------------------------------

def blended_nwp(station_id: str, issued_at=None, days: int = 14, ch=None) -> pd.DataFrame:
    """Blend the stored NWP models by lead time (see LEAD_TABLE) into one 14-day forecast.

    issued_at: NWP issue date (default: latest stored). Uses the latest issue <= issued_at.
    Returns a DataFrame indexed by date with precip_mm, temp_c, pet_mm and source model.
    """
    ch = ch or _ch()
    issued_at = pd.Timestamp(issued_at or date.today()).date()
    df = ch.query_df(
        "SELECT issued_at, date, model, precip_mm, temp_c FROM nwp_forecasts FINAL"
        " WHERE station_id = {s:String} AND issued_at = (SELECT max(issued_at) FROM nwp_forecasts"
        " WHERE station_id = {s:String} AND issued_at <= {d:Date})",
        parameters={"s": station_id, "d": issued_at})
    if df.empty:
        raise LookupError(f"no NWP for {station_id} issued on or before {issued_at}; "
                          "run python -m ingest.load_nwp first")
    nwp_issue = pd.Timestamp(df["issued_at"].iloc[0])
    df["date"] = pd.to_datetime(df["date"])
    idx = pd.date_range(nwp_issue, periods=days)
    precip = df.pivot(index="date", columns="model", values="precip_mm").reindex(idx)
    temp = df.pivot(index="date", columns="model", values="temp_c").reindex(idx)

    out = pd.DataFrame(index=idx, columns=["precip_mm", "temp_c", "source"], dtype=object)
    for lead in range(1, days + 1):
        order = next(m for lo, hi, m in LEAD_TABLE if lo <= lead <= hi)
        d = idx[lead - 1]
        for col, tab in (("precip_mm", precip), ("temp_c", temp)):
            for m in order:
                v = tab.at[d, m] if m in tab.columns else np.nan
                if pd.notna(v):
                    out.at[d, col] = float(v)
                    if col == "precip_mm":
                        out.at[d, "source"] = m
                    break
    out[["precip_mm", "temp_c"]] = out[["precip_mm", "temp_c"]].astype(float)
    out["precip_mm"] = hydro_day(out["precip_mm"])  # Open-Meteo NWP onto the SAFRAN hydro-day
    lat = ch.query("SELECT lat FROM stations FINAL WHERE station_id = {s:String}",
                   parameters={"s": station_id}).first_row[0]
    out["pet_mm"] = pe_oudin(idx, out["temp_c"].interpolate(limit_direction="both").to_numpy(), lat)
    out.attrs["nwp_issued_at"] = nwp_issue.date()
    return out


def esp_years(years: int = 12) -> list[int]:
    return [int(y) for y in np.linspace(ESP_FIRST, ESP_LAST, years).round()]


def esp_members(frame: pd.DataFrame, issued_at, horizon: int = 90, years: int = 12
                ) -> list[pd.DataFrame]:
    """One future_weather DataFrame per historical year, replayed onto the horizon dates."""
    issued_at = pd.Timestamp(issued_at)
    hor_idx = pd.date_range(issued_at + pd.Timedelta(days=1), periods=horizon)
    start_year = hor_idx[0].year
    members = []
    for y in esp_years(years):
        analog = hor_idx - pd.DateOffset(years=start_year - y)  # Feb 29 -> Feb 28 when needed
        wx = frame.reindex(analog)[["precip_mm", "temp_c", "pet_mm"]]
        if wx.isna().any().any():
            raise ValueError(f"ESP year {y}: missing weather in {analog[0].date()}..{analog[-1].date()}")
        wx.index = hor_idx
        wx.attrs["year"] = y
        members.append(wx)
    return members


# --- combining and storing --------------------------------------------------------------

def mixture_quantiles(member_q: list[dict], eps: float, qs=QS, grid: int = 4000) -> dict:
    """Quantiles of an equal-weight mixture of split-normal members in log(Q + eps) space."""
    lo = np.log(np.stack([m[0.1] for m in member_q]) + eps)   # (members, horizon)
    md = np.log(np.stack([m[0.5] for m in member_q]) + eps)
    hi = np.log(np.stack([m[0.9] for m in member_q]) + eps)
    s_lo = np.maximum((md - lo) / Z90, 1e-6)
    s_hi = np.maximum((hi - md) / Z90, 1e-6)
    from scipy.special import ndtr

    out = {q: np.empty(md.shape[1]) for q in qs}
    for t in range(md.shape[1]):
        x = np.linspace((md[:, t] - 5 * s_lo[:, t]).min(), (md[:, t] + 5 * s_hi[:, t]).max(), grid)
        z = (x[None] - md[:, t, None])
        z = np.where(z < 0, z / s_lo[:, t, None], z / s_hi[:, t, None])
        cdf = ndtr(z).mean(axis=0)
        for q in qs:
            out[q][t] = np.exp(np.interp(q, cdf, x)) - eps
    return {q: np.maximum(v, 0.0) for q, v in out.items()}


def model_label(kind: str) -> str:
    """Provenance label of a run: checkpoint, project layers and weather driver."""
    return f"{model_name()}-chateau-ab-{MODEL_WEATHER[kind]}"


def _apply_layers(station_id, kind, issued_at, dates, q) -> tuple[dict, str]:
    model = model_label(kind)
    for hook in LAYER_HOOKS:
        q, suffix = hook(station_id, kind, issued_at, dates, q)
        model += suffix
    return q, model


def _store(ch, station_id, kind, issued_at, dates, q, members, model) -> pd.DataFrame:
    run = pd.DataFrame({
        "run_id": uuid.uuid4(), "station_id": station_id,
        "issued_at": pd.Timestamp(issued_at).date(), "target_date": dates.date,
        "horizon_kind": kind, "p10": q[0.1], "p50": q[0.5], "p90": q[0.9],
        "members": members, "model": model,
    })
    ch.insert_df("outlooks", run)
    return run


def _origin(frame: pd.DataFrame) -> pd.Timestamp:
    """Forecast origin: last day with observed flow, at most yesterday."""
    last = frame["flow_m3s"].last_valid_index()
    return min(last, pd.Timestamp(date.today() - timedelta(days=1)))


# --- outlooks ---------------------------------------------------------------------------

def outlook_14d(station_id: str, refresh: bool = False, store: bool = True) -> pd.DataFrame:
    """14-day outlook using NWP issued by the last observed flow day.

    Fill missing leads with the nearest available values from that weather run.
    """
    ch = _ch()
    frame = load_frame(station_id, refresh=refresh)
    issued_at = _origin(frame)
    fit = target_fit(frame, issued_at)
    hor_idx = pd.date_range(issued_at + pd.Timedelta(days=1), periods=14)
    nwp = blended_nwp(station_id, issued_at, ch=ch)
    fut = nwp[["precip_mm", "pet_mm"]].reindex(hor_idx).ffill().bfill()
    if fut.isna().any().any():
        raise ValueError(f"weather missing for {fut.index[fut.isna().any(axis=1)].date.tolist()}")
    q = forecast_ab(frame, fit, issued_at, 14, future_weather=fut)
    q, model = _apply_layers(station_id, "14d", issued_at, hor_idx, q)
    run = _store(ch, station_id, "14d", issued_at, hor_idx, q, 1, model) if store else \
        pd.DataFrame({"target_date": hor_idx.date, "p10": q[0.1], "p50": q[0.5], "p90": q[0.9]})
    run["source"] = nwp["source"].reindex(hor_idx).fillna("observed").to_numpy()
    return run


def outlook_90d(station_id: str, refresh: bool = False, store: bool = True,
                years: int = 12) -> pd.DataFrame:
    """90-day seasonal ESP outlook: one Timestral run per historical weather year, pooled."""
    ch = _ch()
    frame = load_frame(station_id, refresh=refresh)
    issued_at = _origin(frame)
    fit = target_fit(frame, issued_at)
    hor_idx = pd.date_range(issued_at + pd.Timedelta(days=1), periods=90)
    members = esp_members(frame, issued_at, 90, years)
    member_q = [forecast_ab(frame, fit, issued_at, 90, future_weather=m) for m in members]
    q = mixture_quantiles(member_q, fit.eps)
    q, model = _apply_layers(station_id, "90d", issued_at, hor_idx, q)
    run = _store(ch, station_id, "90d", issued_at, hor_idx, q, len(members), model) if store else \
        pd.DataFrame({"target_date": hor_idx.date, "p10": q[0.1], "p50": q[0.5], "p90": q[0.9]})
    run.attrs["member_p50"] = pd.DataFrame(
        {m.attrs["year"]: mq[0.5] for m, mq in zip(members, member_q)}, index=hor_idx)
    return run


def main() -> None:
    from ingest.common import station_args

    pd.set_option("display.width", 160)
    for s in station_args(__doc__):
        sid = s["station_id"]
        r14 = outlook_14d(sid)
        print(f"\n{sid} 14d outlook, origin {r14['issued_at'].iloc[0]}, model {r14['model'].iloc[0]}")
        print(r14[["target_date", "source", "p10", "p50", "p90"]].round(3).to_string(index=False))
        r90 = outlook_90d(sid)
        print(f"\n{sid} 90d ESP outlook ({r90['members'].iloc[0]} members: {esp_years()}), weekly")
        print(r90.iloc[6::7][["target_date", "p10", "p50", "p90"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Evaluate Layer D on 2016-2025 storm events with observed rain (oracle weather).

Event: issue day t0 where max(Q[t0+1..t0+3]) > 1.5 * Q[t0]; consecutive trigger days are
merged into one event (first day kept). For each event, over leads 1..7, compare
  persistence:            Qp(h) = Q0
  persistence + Layer D:  Qp(h) = Q0 + median storm increment
on peak magnitude (|peak_pred - peak_obs|, and relative to peak_obs), peak timing (lead of
the predicted max vs observed max; persistence has a flat forecast, so its timing is lead 1
by convention) and MAE over the 7 leads. Also reports 10-90 % band coverage.

    .venv/bin/python -m model.eval_layer_d [--station U122401001]
"""

import argparse

import numpy as np
import pandas as pd

from model.features import load_frame
from model.layer_d import _series, apply_spread, get_layer_d, point_increment, storm_increment

EVAL_START, EVAL_END = "2016-01-01", "2025-12-31"
H = 7


def storm_events(q: pd.Series, start=EVAL_START, end=EVAL_END) -> pd.DatetimeIndex:
    q = q.loc[start:end]
    fut_max = pd.concat([q.shift(-k) for k in (1, 2, 3)], axis=1).max(axis=1, skipna=False)
    trig = (fut_max > 1.5 * q) & q.notna()
    first = trig & ~trig.shift(1, fill_value=False)
    days = q.index[first.to_numpy()]
    return days[days <= q.index[-1] - pd.Timedelta(days=H)]


def evaluate(station: str = "U122401001") -> pd.DataFrame:
    frame = load_frame(station)
    ld = get_layer_d(station, frame)
    s = _series(frame)
    ev = storm_events(frame["flow_m3s"])
    pos = s.index.get_indexer(ev)
    obs = frame["flow_m3s"].to_numpy()[pos[:, None] + np.arange(1, H + 1)[None]]
    ok = np.isfinite(obs).all(axis=1)
    ev, obs = ev[ok], obs[ok]
    inc, q0 = point_increment(ld, frame, ev, H, series=s)
    qs = apply_spread(ld, inc, q0)
    pred_d = q0[:, None] + qs[0.5]
    pred_p = np.repeat(q0[:, None], H, axis=1)

    pk_obs, t_obs = obs.max(1), obs.argmax(1) + 1
    rows = []
    for name, pred in (("persistence", pred_p), ("persistence+D", pred_d)):
        pk, tp = pred.max(1), pred.argmax(1) + 1
        rows.append(dict(model=name,
                         peak_abs_err=np.median(np.abs(pk - pk_obs)),
                         peak_rel_err=np.median(np.abs(pk - pk_obs) / pk_obs),
                         peak_bias_rel=np.median((pk - pk_obs) / pk_obs),
                         timing_mae_days=np.mean(np.abs(tp - t_obs)),
                         mae_7d=np.mean(np.abs(pred - obs)),
                         nse_7d=1 - np.sum((pred - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)))
    res = pd.DataFrame(rows).set_index("model")
    lo, hi = q0[:, None] + qs[0.1], q0[:, None] + qs[0.9]
    cover = ((obs >= lo) & (obs <= hi)).mean(0)
    big = pk_obs > np.nanmedian(frame["flow_m3s"].loc[EVAL_START:EVAL_END])
    print(f"station {station}: {len(ev)} storm events {EVAL_START[:4]}-{EVAL_END[:4]}, "
          f"{big.sum()} with peak above median flow; Layer D fit {ld.fit_seconds:.0f}s")
    print("all events (medians for peak errors):")
    print(res.round(3).to_string())
    for name, pred in (("persistence", pred_p), ("persistence+D", pred_d)):
        pk = pred[big].max(1)
        print(f"  big events {name:14s} median |peak err|/peak = "
              f"{np.median(np.abs(pk - pk_obs[big]) / pk_obs[big]):.3f}  "
              f"timing MAE = {np.mean(np.abs(pred[big].argmax(1) + 1 - t_obs[big])):.2f} d")
    print("10-90% coverage by lead 1..7 (target 0.80; calibrated on noisy NWP rain):",
          " ".join(f"{c:.2f}" for c in cover))
    case_check(frame, ld)
    return res


CASE_ISSUE = "2026-11-20"  # dry start (~0.01 m3/s), 20 mm on 11-22, flood peak 6.6 m3/s


def case_check(frame: pd.DataFrame, ld, issued_at: str = CASE_ISSUE, horizon: int = 14) -> None:
    """Print the 14-day persistence + D quantiles for one issue date vs the observed flow."""
    t0 = pd.Timestamp(issued_at)
    if t0 + pd.Timedelta(days=horizon) > frame["flow_m3s"].dropna().index[-1]:
        return
    q0 = frame["flow_m3s"].loc[t0]
    qs = storm_increment(ld, frame, t0, horizon)
    obs = frame["flow_m3s"].loc[t0 + pd.Timedelta(days=1):].iloc[:horizon].to_numpy()
    print(f"case {issued_at} (Q0 {q0:.3f}), observed weather:")
    print("  observed: " + " ".join(f"{x:5.2f}" for x in obs))
    for qt in sorted(qs):
        print(f"  D p{int(qt * 100):<6d}: " + " ".join(f"{q0 + x:5.2f}" for x in qs[qt]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="U122401001")
    evaluate(ap.parse_args().station)

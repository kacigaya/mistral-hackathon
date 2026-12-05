"""Pure helpers for the backtest comparison: date windows and skill metrics. No Streamlit, no ClickHouse."""

from datetime import date, timedelta
from math import sqrt

import pandas as pd

MAX_WINDOW_DAYS = 90
GR6J = "gr6j-cemaneige"


def window_from_run(issued_at: date, horizon: int) -> tuple[date, date]:
    """Target window of a run issued at `issued_at` with `horizon` daily steps."""
    return issued_at + timedelta(days=1), issued_at + timedelta(days=horizon)


def window_label(issued_at: date, horizon: int) -> str:
    """'19 Oct 2024 → 01 Nov 2024 · 13 days' for the target window of a run."""
    start, end = window_from_run(issued_at, horizon)
    return f"{start:%d %b %Y} → {end:%d %b %Y} · {horizon} days"


def run_from_window(start: date, end: date) -> tuple[date, int]:
    """Issue date and horizon that cover [start, end]: issued the day before start."""
    if end < start:
        raise ValueError("The end date must be on or after the start date.")
    horizon = (end - start).days + 1
    if horizon > MAX_WINDOW_DAYS:
        raise ValueError(f"Pick at most {MAX_WINDOW_DAYS} days (this range has {horizon}).")
    return start - timedelta(days=1), horizon


def kge(sim: pd.Series, obs: pd.Series) -> float | None:
    """Kling-Gupta efficiency (2009). None when it is undefined."""
    if len(obs) < 2 or obs.std() == 0 or obs.mean() == 0 or sim.std() == 0:
        return None
    r = float(sim.corr(obs))
    alpha = float(sim.std() / obs.std())
    beta = float(sim.mean() / obs.mean())
    return 1 - sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def skill(observed: pd.DataFrame, series: pd.DataFrame) -> list[dict]:
    """Per-model scores against observed flow on shared days.

    observed: columns date, flow. series: columns model, date, estimate, and optional p10, p90.
    """
    rows = []
    for model, group in series.groupby("model", sort=False):
        both = group.merge(observed, on="date").dropna(subset=["flow", "estimate"])
        if both.empty:
            continue
        err = both["estimate"] - both["flow"]
        has_band = {"p10", "p90"} <= set(both) and both["p10"].notna().all()
        rows.append({
            "model": model,
            "days": len(both),
            "mae": float(err.abs().mean()),
            "rmse": float(sqrt((err**2).mean())),
            "kge": kge(both["estimate"], both["flow"]),
            "coverage": float(both["flow"].between(both["p10"], both["p90"]).mean())
            if has_band else None,
        })
    return rows

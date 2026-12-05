"""ClickHouse backtest: observed flow vs every Timestral model and GR6J-CemaNeige for a chosen window."""

from datetime import timedelta

import altair as alt
import live
import pandas as pd
import streamlit as st
from backtest import GR6J, MAX_WINDOW_DAYS, run_from_window, skill, window_from_run, window_label

OBSERVED = "Observed"
WINDOW_LABEL = "Backtest window"
BAND_LABEL = "p10–p90 range (model color)"
GR6J_LABEL = "GR6J-CemaNeige"
TIMESTRAL_COLORS = ["#17655C", "#7B4FA0", "#2F6DB5", "#A23B72"]


def RenderBacktestComparison(station_id: str) -> None:
    st.header("How closely did each model match observed flow?", anchor=False)
    last_obs = live.last_observed(station_id)
    if last_obs is None:
        st.info("No observed flow for this station yet, so there is nothing to compare.")
        return
    picked = PickWindow(station_id, last_obs)
    if picked is None:
        return
    start, end = picked
    try:
        issued_at, horizon = run_from_window(start, end)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(
        f"Runs issued {issued_at:%Y-%m-%d}, {horizon}-day horizon. GR6J-CemaNeige is calibrated "
        "on the 10 years before that date and driven by observed weather."
    )

    data = live.window_runs(station_id, start, end)
    timestral, gr6j = data["timestral"], data["gr6j"]
    last_day = pd.Timestamp(end)
    has_timestral = not timestral.empty and timestral["date"].max() >= last_day
    has_gr6j = not gr6j.empty and gr6j["date"].max() >= last_day

    RenderJobs(station_id, issued_at, horizon, has_timestral, has_gr6j)

    if timestral.empty and gr6j.empty:
        return

    series = pd.concat(
        [timestral, gr6j.drop(columns="calib_kge").assign(model=GR6J_LABEL)],
        ignore_index=True,
    )
    window_obs = data["observed"][data["observed"]["date"] >= pd.Timestamp(start)]
    models = list(dict.fromkeys(timestral["model"])) if not timestral.empty else []
    RenderComparisonChart(data["observed"], timestral, gr6j, models, start, end)
    if not gr6j.empty:
        st.caption(
            f"GR6J-CemaNeige calibration KGE · {gr6j['calib_kge'].iloc[0]:.2f} "
            "(GR6J gives a single trajectory, so it has no p10–p90 interval)."
        )
    RenderSkillTable(window_obs, series)


LAST_14, LAST_30, CUSTOM = "last14", "last30", "custom"


def PickWindow(station_id: str, last_obs) -> tuple | None:
    """One dropdown: saved runs (instant), the last 14 or 30 observed days, or custom dates."""
    runs = {f"{d.isoformat()}|{h}": (d, h) for d, h in live.past_runs(station_id)}
    labels = {key: f"{window_label(*run)} · saved" for key, run in runs.items()}
    labels |= {
        LAST_14: f"Last 14 observed days (to {last_obs:%d %b %Y})",
        LAST_30: f"Last 30 observed days (to {last_obs:%d %b %Y})",
        CUSTOM: "Custom dates…",
    }
    choice = st.selectbox(
        "Backtest window",
        list(labels),
        format_func=labels.get,
        key=f"bt_choice_{station_id}",
        help="Saved windows already have results and open instantly. Other windows need a run "
        "(Timestral takes seconds, GR6J-CemaNeige up to 1.5 minutes).",
    )
    if choice in (LAST_14, LAST_30):
        days = 14 if choice == LAST_14 else 30
        return last_obs - timedelta(days=days - 1), last_obs
    if choice != CUSTOM:
        return window_from_run(*runs[choice])
    picked = st.date_input(
        "Dates",
        value=(last_obs - timedelta(days=13), last_obs),
        max_value=last_obs,
        key=f"bt_window_{station_id}",
        help=f"Up to {MAX_WINDOW_DAYS} days, ending on or before the last observed day "
        f"({last_obs:%Y-%m-%d}). Models are issued the day before the start date.",
    )
    if not isinstance(picked, tuple) or len(picked) != 2:
        st.info("Pick an end date to complete the window.")
        return None
    return picked


def RenderJobs(station_id, issued_at, horizon, has_timestral: bool, has_gr6j: bool) -> None:
    status = live.job_status(station_id, issued_at, horizon)
    if status and status["running"]:
        # Poll only while a job runs; the fragment reruns the page once results land.
        st.fragment(run_every=5)(_PollJobs)(station_id, issued_at, horizon)
        return
    if status:
        for error in status["errors"]:
            st.error(error, title="A backtest run failed")
        live.forget_job(station_id, issued_at, horizon)
    if has_timestral and has_gr6j:
        return
    missing = [name for name, ok in (("Timestral", has_timestral), (GR6J_LABEL, has_gr6j)) if not ok]
    run_timestral = not has_timestral and live.tunnel_configured()
    if not has_timestral and not live.tunnel_configured():
        st.warning(
            "Set FORECAST_TUNNEL and FORECAST_TOKEN in .env to run Timestral from ClickHouse.",
            title="Timestral tunnel not configured",
        )
    if not (run_timestral or not has_gr6j):
        return
    st.info(f"No stored {' or '.join(missing)} run covers this whole window.")
    if st.button(
        "Run backtest for these dates",
        type="primary",
        icon=":material/play_arrow:",
        key=f"bt_run_{station_id}",
    ):
        live.start_backtest(station_id, issued_at, horizon, run_timestral, not has_gr6j)
        st.rerun()


def _PollJobs(station_id, issued_at, horizon) -> None:
    status = live.job_status(station_id, issued_at, horizon)
    if status is None or not status["running"]:
        live.window_runs.clear()
        live.latest_past_run.clear()
        live.past_runs.clear()
        live.forecast_stations.clear()
        live.load.clear()
        st.rerun(scope="app")
    msg = f"Running {' and '.join(status['running'])} for these dates."
    if "GR6J-CemaNeige" in status["running"]:
        msg += (
            f" GR6J-CemaNeige calibration takes about 1.5 minutes "
            f"({status['elapsed']:.0f} s so far)."
        )
    st.info(msg + " This section refreshes every 5 seconds.", icon=":material/hourglass_top:")


def RenderComparisonChart(observed, timestral, gr6j, models, start, end) -> None:
    domain = [OBSERVED, *models] + ([GR6J_LABEL] if not gr6j.empty else [])
    colors = ["#333333", *TIMESTRAL_COLORS[: len(models)]] + (
        ["#C2571A"] if not gr6j.empty else []
    )
    dashes = [[1, 0]] + [[6, 3]] * len(models) + ([[2, 2]] if not gr6j.empty else [])
    # Lines: one legend for color and dash (same field and legend, so Vega-Lite merges them
    # and each entry shows its line style). Shading: a second legend under the chart.
    line_legend = alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=2.5,
                             symbolOpacity=1,
                             labelLimit=0)
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=domain, range=colors),
        legend=line_legend,
    )
    date = alt.X(
        "date:T", title=None, scale=alt.Scale(type="utc"), axis=alt.Axis(format="%b %d", tickCount=6)
    )
    flow = alt.Y("flow:Q", title="River flow (m³/s)", scale=alt.Scale(zero=False))

    lines = pd.concat(
        [
            observed.assign(series=OBSERVED)[["date", "flow", "series"]],
            timestral.rename(columns={"estimate": "flow", "model": "series"})[
                ["date", "flow", "series"]
            ],
            gr6j.assign(series=GR6J_LABEL).rename(columns={"estimate": "flow"})[
                ["date", "flow", "series"]
            ],
        ],
        ignore_index=True,
    )
    layers = []
    if not timestral.empty:
        bands = timestral.rename(columns={"model": "series"})
        layers.append(
            alt.Chart(bands)
            .mark_area(opacity=0.15)
            .encode(
                x=date,
                y=alt.Y("p10:Q", title="River flow (m³/s)", scale=alt.Scale(zero=False)),
                y2="p90:Q",
                # Same legend object as the lines: a legend=None here would hide the merged
                # color legend of the whole layered chart.
                color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=colors),
                                legend=line_legend),
            )
        )
    shading = [WINDOW_LABEL] + ([BAND_LABEL] if models else [])
    window = (
        alt.Chart(pd.DataFrame({"start": [pd.Timestamp(start)], "end": [pd.Timestamp(end)],
                                "shade": [WINDOW_LABEL]}))
        .mark_rect(opacity=0.06)
        .encode(
            x=alt.X("start:T", scale=alt.Scale(type="utc")),
            x2="end:T",
            fill=alt.Fill(
                "shade:N",
                scale=alt.Scale(domain=shading, range=["#888888", "#7B8794"][: len(shading)]),
                legend=alt.Legend(title=None, orient="bottom", symbolOpacity=0.35,
                                  symbolType="square", labelLimit=0),
            ),
        )
    )
    layers.append(
        alt.Chart(lines)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=date,
            y=flow,
            color=color,
            strokeDash=alt.StrokeDash(
                "series:N", scale=alt.Scale(domain=domain, range=dashes), legend=line_legend
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("flow:Q", title="m³/s", format=".2f"),
            ],
        )
    )
    names = ", ".join(domain[1:])
    st.altair_chart(
        alt.layer(window, *layers).properties(height=340),
        width="stretch",
        alt=f"Observed river flow from {start:%Y-%m-%d} to {end:%Y-%m-%d} against {names}"
        + ("; shaded bands are Timestral p10–p90 intervals." if models else "."),
    )
    st.caption(
        "Each Timestral band is shaded in its model's color. GR6J-CemaNeige gives a single "
        "trajectory, so it has no band."
    )


def RenderSkillTable(observed: pd.DataFrame, series: pd.DataFrame) -> None:
    scores = skill(observed, series)
    if not scores:
        st.info("No observed flow on the model days, so there are no scores yet.")
        return
    table = pd.DataFrame(scores)
    table["kind"] = ["Benchmark" if m in (GR6J_LABEL, GR6J) else "Timestral" for m in table["model"]]
    best = table.loc[table["mae"].idxmin(), "model"]
    st.subheader("Scores on observed days", anchor=False)
    st.dataframe(
        table[["model", "kind", "days", "mae", "rmse", "kge", "coverage"]],
        hide_index=True,
        column_config={
            "model": "Model",
            "kind": "Kind",
            "days": st.column_config.NumberColumn("Days", help="Days with observed flow"),
            "mae": st.column_config.NumberColumn("MAE (m³/s)", format="%.3f"),
            "rmse": st.column_config.NumberColumn("RMSE (m³/s)", format="%.3f"),
            "kge": st.column_config.NumberColumn("KGE", format="%.2f", help="1 is perfect"),
            "coverage": st.column_config.NumberColumn(
                "p10–p90 coverage", format="percent", help="Share of observed days inside the interval; 80% is ideal"
            ),
        },
        alt=f"Error scores per model for this window; {best} has the lowest mean absolute error."
        if len(table) > 1 else f"Error scores for {best} over this window.",
    )

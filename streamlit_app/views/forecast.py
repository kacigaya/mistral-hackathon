from statistics import mean
from typing import Required, TypedDict

import altair as alt
import streamlit as st


class flowRow(TypedDict, total=False):
    date: Required[str]
    observed: float
    estimate: float
    p10: float
    p90: float


def RenderFlowChart(
    observed: list[flowRow],
    forecast: list[flowRow],
    description: str,
    threshold: float | None = None,
) -> None:
    date = alt.X(
        "date:T",
        title=None,
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%b %d", tickCount=5),
    )
    flow = "River flow (m³/s)"
    range_data = alt.Chart(alt.Data(values=forecast))
    band = range_data.mark_area(color="#1478F0", opacity=0.22).encode(
        x=date,
        y=alt.Y("p10:Q", title=flow, scale=alt.Scale(zero=False)),
        y2="p90:Q",
    )
    readings = [
        {"date": row["date"], "flow": row["observed"], "series": "Observed"}
        for row in observed
    ] + [
        {"date": row["date"], "flow": row["estimate"], "series": "Forecast"}
        for row in forecast
    ]
    lines = (
        alt.Chart(alt.Data(values=readings))
        .mark_line(strokeWidth=3)
        .encode(
            x=date,
            y=alt.Y("flow:Q", title=flow, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                sort=["Observed", "Forecast"],
                legend=alt.Legend(title=None, orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(
                    domain=["Observed", "Forecast"], range=[[1, 0], [6, 3]]
                ),
                legend=None,
            ),
        )
    )
    chart = band + lines
    if threshold is not None:
        rule = (
            alt.Chart(alt.Data(values=[{"threshold": threshold}]))
            .mark_rule(color="#A66520", strokeWidth=2, strokeDash=[2, 3])
            .encode(y=alt.Y("threshold:Q", title=flow, scale=alt.Scale(zero=False)))
        )
        chart += rule

    st.altair_chart(chart.properties(height=300), width="stretch", alt=description)


def RenderForecast(
    observed: list[flowRow],
    forecast: list[flowRow],
    threshold: float,
    anomaly_score: float,
) -> None:
    st.header(f"{len(forecast)}-day river flow forecast", anchor=False)
    st.caption("The shaded area shows the p10–p90 prediction interval.")
    RenderFlowChart(
        observed,
        forecast,
        "Observed and forecast river flow with a prediction interval and a sample alert threshold.",
        threshold,
    )
    threshold_label = f"{threshold:g}"
    score_label = f"{anomaly_score:.2f}"
    st.warning(f"Sample alert threshold · {threshold_label} m³/s (dotted amber line)")
    st.caption(f"Sample anomaly score · {score_label} out of 1")
    with st.expander("View bulletin data"):
        RenderFlowTable(observed + forecast)


def RenderBacktest(backtest: list[flowRow]) -> None:
    st.header("How closely did the forecast match observed flow?", anchor=False)
    st.caption(
        "Backtest for a fictional period. The shaded area shows the p10–p90 prediction interval."
    )
    RenderFlowChart(
        backtest,
        backtest,
        "Observed and forecast river flow for a fictional period.",
    )
    error = mean(abs(row["estimate"] - row["observed"]) for row in backtest)
    coverage = mean(row["p10"] <= row["observed"] <= row["p90"] for row in backtest)
    error_label = f"{error:.2f}"
    st.write(f"Mean absolute error · **{error_label} m³/s**")
    st.write(f"Observations within the p10–p90 interval · **{coverage:.0%}**")
    with st.expander("View backtest data"):
        RenderFlowTable(backtest)


def RenderFlowTable(rows: list[flowRow]) -> None:
    columns = {
        "date": "Date",
        "observed": "Observed (m³/s)",
        "estimate": "Forecast (m³/s)",
        "p10": "p10 (m³/s)",
        "p90": "p90 (m³/s)",
    }
    st.table(
        {label: [row.get(field) for row in rows] for field, label in columns.items()},
        hide_index=True,
        alt="Daily flow values from the chart in cubic meters per second.",
    )

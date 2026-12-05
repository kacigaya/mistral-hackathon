from statistics import mean
from typing import Required, TypedDict

import altair as alt
import streamlit as st


OBSERVED, FORECAST = "Observed", "Forecast (p50)"
BAND, THRESHOLD = "p10–p90 range", "Alert threshold"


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
    # One shared legend: both lines, the p10-p90 band and (sample only) the alert threshold.
    domain = [OBSERVED, FORECAST, BAND] + ([THRESHOLD] if threshold is not None else [])
    colors = ["#0E7490", "#1478F0", "#8DBEF8"] + (["#A66520"] if threshold is not None else [])
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=domain, range=colors),
        legend=alt.Legend(title=None, orient="top", symbolOpacity=1),
    )
    band = (
        alt.Chart(alt.Data(values=forecast))
        .transform_calculate(series=f"'{BAND}'")
        .mark_area(opacity=0.35)
        .encode(x=date, y=alt.Y("p10:Q", title=flow, scale=alt.Scale(zero=False)), y2="p90:Q",
                color=color)
    )
    readings = [
        {"date": row["date"], "flow": row["observed"], "series": OBSERVED}
        for row in observed
    ] + [
        {"date": row["date"], "flow": row["estimate"], "series": FORECAST}
        for row in forecast
    ]
    lines = (
        alt.Chart(alt.Data(values=readings))
        .mark_line(strokeWidth=3)
        .encode(
            x=date,
            y=alt.Y("flow:Q", title=flow, scale=alt.Scale(zero=False)),
            color=color,
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=[OBSERVED, FORECAST], range=[[1, 0], [6, 3]]),
                legend=None,
            ),
        )
    )
    chart = band + lines
    if threshold is not None:
        rule = (
            alt.Chart(alt.Data(values=[{"threshold": threshold, "series": THRESHOLD}]))
            .mark_rule(strokeWidth=2, strokeDash=[2, 3])
            .encode(y=alt.Y("threshold:Q", title=flow, scale=alt.Scale(zero=False)), color=color)
        )
        chart += rule

    st.altair_chart(chart.properties(height=300), width="stretch", alt=description)


def RenderForecast(
    observed: list[flowRow],
    forecast: list[flowRow],
    threshold: float | None,
    anomaly_score: float | None,
    *,
    live: bool = False,
) -> None:
    st.header(f"{len(forecast)}-day river flow forecast", anchor=False)
    st.caption("The shaded area shows the p10–p90 prediction interval.")
    RenderFlowChart(
        observed,
        forecast,
        "Observed and forecast river flow with a prediction interval"
        + (" and a sample alert threshold." if threshold is not None else "."),
        threshold,
    )
    if threshold is not None:
        st.warning(f"Sample alert threshold · {threshold:g} m³/s (dotted amber line)")
    if anomaly_score is None:
        pass
    elif live:
        st.caption(
            f"Timestral anomaly score · {anomaly_score:.2f} "
            "(0 inside p10–p90; below 0 drier, above 0 wetter)"
        )
    else:
        st.caption(f"Sample anomaly score · {anomaly_score:.2f} out of 1")
    with st.expander("View bulletin data"):
        RenderFlowTable(observed + forecast)


def RenderForecastEvidence(data: dict, sql: str) -> None:
    with st.expander("ClickHouse SQL and Timestral output"):
        st.code(sql, language="sql")
        st.caption("The forecast-server token is a bound parameter.")
        if data.get("anomaly_model"):
            st.caption(
                f"Anomaly comparison · {data['anomaly_model']} issued {data['anomaly_issued_at']} · "
                f"{data['anomaly_low_days']} days scored below −1"
            )
        st.dataframe(
            [{"station_id": data.get("station_id"), "issued_at": data["issued_at"],
              "model": data["model"], "target_date": row["date"], "p10": row["p10"],
              "p50": row["estimate"], "p90": row["p90"]} for row in data["forecast"]],
            hide_index=True,
        )


def RenderBacktest(
    backtest: list[flowRow], period: str = "a fictional period", *, metrics: dict | None = None
) -> None:
    st.header("How closely did the forecast match observed flow?", anchor=False)
    if not backtest:
        st.info("No observed flow yet for the forecast days, so there is nothing to compare.")
        return
    st.caption(
        f"Backtest for {period}. The shaded area shows the p10–p90 prediction interval."
    )
    RenderFlowChart(
        backtest,
        backtest,
        f"Observed and forecast river flow for {period}.",
    )
    if metrics is None:
        error = mean(abs(row["estimate"] - row["observed"]) for row in backtest)
        coverage = mean(row["p10"] <= row["observed"] <= row["p90"] for row in backtest)
    else:
        error, coverage = metrics["mae"], metrics["coverage"]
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

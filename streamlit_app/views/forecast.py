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
        axis=alt.Axis(format="%d/%m", tickCount=5),
    )
    flow = "Débit (m³/s)"
    range_data = alt.Chart(alt.Data(values=forecast))
    band = range_data.mark_area(color="#17655C", opacity=0.16).encode(
        x=date,
        y=alt.Y("p10:Q", title=flow, scale=alt.Scale(zero=False)),
        y2="p90:Q",
    )
    readings = [
        {"date": row["date"], "flow": row["observed"], "series": "Observé"}
        for row in observed
    ] + [
        {"date": row["date"], "flow": row["estimate"], "series": "Prévu"}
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
                sort=["Observé", "Prévu"],
                legend=alt.Legend(title=None, orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=["Observé", "Prévu"], range=[[1, 0], [6, 3]]),
                legend=None,
            ),
        )
    )
    chart = band + lines
    if threshold is not None:
        rule = (
            alt.Chart(alt.Data(values=[{"threshold": threshold}]))
            .mark_rule(color="#935214", strokeWidth=2, strokeDash=[2, 3])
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
    st.header(f"Débit prévu sur {len(forecast)} jours", anchor=False)
    st.caption("La zone ombrée représente la plage d’incertitude p10–p90.")
    RenderFlowChart(
        observed,
        forecast,
        "Débits observés et prévus avec une plage d’incertitude et un seuil fictif de vigilance.",
        threshold,
    )
    threshold_label = f"{threshold:g}".replace(".", ",")
    score_label = f"{anomaly_score:.2f}".replace(".", ",")
    st.warning(f"Seuil de vigilance fictif · {threshold_label} m³/s (pointillés ocre)")
    st.caption(f"Score d’anomalie d’exemple · {score_label} sur 1")
    with st.expander("Consulter les débits du bulletin"):
        RenderFlowTable(observed + forecast)


def RenderBacktest(backtest: list[flowRow]) -> None:
    st.header("La prévision aurait-elle suivi le débit observé ?", anchor=False)
    st.caption(
        "Test rétrospectif sur une période fictive. La zone ombrée représente la plage p10–p90."
    )
    RenderFlowChart(
        backtest,
        backtest,
        "Comparaison des débits observés et prévus sur une période fictive.",
    )
    error = mean(abs(row["estimate"] - row["observed"]) for row in backtest)
    coverage = mean(row["p10"] <= row["observed"] <= row["p90"] for row in backtest)
    error_label = f"{error:.2f}".replace(".", ",")
    st.write(f"Erreur absolue moyenne · **{error_label} m³/s**")
    st.write(f"Observations dans la plage p10–p90 · **{coverage:.0%}**")
    with st.expander("Consulter les débits du test"):
        RenderFlowTable(backtest)


def RenderFlowTable(rows: list[flowRow]) -> None:
    columns = {
        "date": "Date",
        "observed": "Observé (m³/s)",
        "estimate": "Prévu (m³/s)",
        "p10": "p10 (m³/s)",
        "p90": "p90 (m³/s)",
    }
    st.table(
        {label: [row.get(field) for row in rows] for field, label in columns.items()},
        hide_index=True,
        alt="Valeurs quotidiennes du graphique en mètres cubes par seconde.",
    )

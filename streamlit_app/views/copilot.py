import os
from datetime import date
from typing import Any

import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError
from copilot import agent, services
from views.forecast import RenderFlowChart
from views.review import LoadLatestDraft, RenderHumanReview

ACTIONS = {"water": "Water", "water_less": "Water less", "skip": "Do not water"}


def RenderCopilot(
    sample: dict[str, Any],
    farmer: dict[str, Any],
    station_id: str | None,
    station_name: str | None,
    *,
    live_source: bool,
    incident: dict | None = None,
    forecast_rows: list[dict[str, Any]] | None = None,
    q20_m3_s: float | None = None,
) -> None:
    with st.container(border=True):
        st.header("Water-saving plan", anchor=False)
        st.write(
            "Sample scenario · A vegetable grower wants to adjust the next irrigation without withdrawing more water."
        )
        if not live_source:
            RenderSampleDraft(sample, station_id)
            return
        if station_id is None:
            st.info("Pick a river station on the Map tab to draft a plan.")
            return
        st.caption(f"Station · {station_name} · {station_id}")
        if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
            st.caption("Langfuse keys are missing. Tracing is off.")
        can_draft = services.live()
        if not can_draft:
            st.info("Set MISTRAL_API_KEY to generate new drafts. You can still load a saved draft.")
        draft_requested = st.button("Draft a water-saving plan", type="primary", disabled=not can_draft)
        trigger = RenderIncidentTrigger(incident, can_draft, "farm")
        if draft_requested or trigger:
            with st.spinner("Mistral Large 4 is coordinating the irrigation plan…"):
                try:
                    profile = {**farmer, "incident": trigger} if trigger else farmer
                    st.session_state["copilot_draft"] = agent.run(station_id, profile)
                except (agent.CopilotError, ClickHouseError, *agent.MODEL_ERRORS):
                    st.error("Could not draft the plan. Check the trace and try again.")
        LoadLatestDraft("copilot_draft", station_id)
        saved = st.session_state.get("copilot_draft")
        if saved and saved["station_id"] == station_id:
            RenderDraft(saved)
            RenderRunExtras(saved)
            RenderHumanReview(saved)


def RenderSampleDraft(sample: dict[str, Any], station_id: str | None) -> None:
    review_key = f"sample_water_review_{station_id}"
    if st.button("Draft a water-saving plan", type="primary"):
        st.session_state["draft_visible"] = True
        st.session_state.pop(review_key, None)
    if st.session_state.get("draft_visible"):
        st.markdown("**Sample draft**")
        st.write(sample["draft"]["summary"])
        RenderDayPlan({
            **sample["draft"],
            "forecast": sample["forecast"],
            "observed": sample["observed"],
            "rain": [],
        })
        st.caption("The sample has no rain or local restriction data.")
        RenderHumanReview(sample_key=review_key)


def RenderDraft(draft: dict[str, Any]) -> None:
    st.caption(
        f"Station {draft['station_id']} · "
        f"Timestral forecast issued {draft['forecast_issued_at'] or 'unknown'} · "
        f"{draft['horizon_days'] or 0}-day horizon"
    )
    if (draft.get("incident") or {}).get("simulated"):
        st.caption("Simulated low-flow drill")
    st.markdown(draft["summary"])
    RenderFlowSummary(draft["forecast"])
    RenderDayPlan(draft)
    for gap in draft["data_gaps"]:
        st.warning(f"Data gap · {gap}")


def RenderIncidentTrigger(incident: dict | None, can_draft: bool, sector: str) -> dict | None:
    if incident:
        st.warning(
            f"Low-flow signal on {incident['date']}. The lower forecast is "
            f"{incident['p10']:.2f} m³/s. The station Q20 is {incident['q20']:.2f} m³/s."
        )
        label = "Respond to low-flow signal"
    else:
        label = "Run a simulated low-flow drill"
    if st.button(label, disabled=not can_draft, key=f"incident_{sector}"):
        return incident or {
            "simulated": True,
            "message": "Consider a possible low-flow episode. Keep the real forecast intact.",
        }
    return None


def RenderFlowSummary(rows: list[dict]) -> None:
    if rows:
        day = min(rows, key=lambda row: row["p10"])
        st.caption(
            f"On {DayLabel(day['date'])}, expected flow is {P50(day):.2f} m³/s. "
            f"The forecast interval is {day['p10']:.2f} to {day['p90']:.2f} m³/s."
        )


def RenderRunExtras(draft: dict[str, Any]) -> None:
    workflow = draft.get("workflow", [])
    metrics = draft.get("metrics")
    evaluations = draft.get("evaluations", draft.get("checks", {}))
    if workflow:
        with st.expander("Orchestrator plan and agent handoffs", expanded=True):
            plan = draft.get("execution_plan")
            if plan:
                names = {"data": "Data", "navigation": "Data", "flow": "Forecast & Anomaly",
                         "forecast_anomaly": "Forecast & Anomaly"}
                st.write("Planned delegation · " + " → ".join(names[name] for name in plan["specialists"]))
            for entry in workflow:
                st.write(
                    f"**{entry['name']}** · {entry['model']} · "
                    f"{entry['status']} · {entry['latency_s']:.1f} s"
                )
                if entry.get("detail"):
                    st.caption(entry["detail"])
        concerns = draft.get("critic", {}).get("concerns", [])
        if concerns:
            st.warning("Human confirmation needed. " + " ".join(concerns))
    if metrics:
        columns = st.columns(4)
        values = (
            ("Run time", f"{metrics['latency_s']:.1f} s"),
            ("Input tokens", f"{metrics['input_tokens']:,}"),
            ("Output tokens", f"{metrics['output_tokens']:,}"),
            ("Estimated cost", f"${metrics['cost_usd']:.5f}" if metrics.get("cost_usd") is not None else "Unavailable"),
        )
        for column, (label, value) in zip(columns, values):
            column.metric(label, value)
    if draft.get("trace_url"):
        st.link_button("Open Langfuse trace", draft["trace_url"])
    if evaluations:
        with st.expander("Rule checks and judge scores", expanded=True):
            st.table(
                {"Check": [name.replace("_", " ").capitalize() for name in evaluations],
                 "Score (0–1)": list(evaluations.values())},
                hide_index=True,
            )
    if draft.get("queries"):
        with st.expander("Station queries from this run"):
            for query in draft["queries"]:
                st.code(query["sql"], language="sql")


def DayLabel(iso_date: str) -> str:
    day = date.fromisoformat(iso_date)
    return f"{day:%A} {day.day} {day:%b}"


def P50(step: dict[str, Any]) -> float | None:
    value = step.get("estimate", step.get("p50"))
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def RenderDayPlan(draft: dict[str, Any]) -> None:
    flow = {step["date"]: step for step in draft["forecast"]}
    rain = {day["date"]: day["precipitation"] for day in draft["rain"]}
    days = draft["days"]
    st.table(
        {
            "Day": [DayLabel(day["date"]) for day in days],
            "What to do": [ACTIONS[day["action"]] for day in days],
            "Why": [day["advice"] for day in days],
            "Rain (mm)": [
                f"{rain[day['date']]:.1f}"
                if rain.get(day["date"]) is not None
                else None
                for day in days
            ],
            "Likely flow (m³/s)": [
                f"{P50(flow[day['date']]):.2f}"
                if day["date"] in flow and P50(flow[day["date"]]) is not None
                else None
                for day in days
            ],
            "River flow (m³/s)": [
                f"{flow[day['date']]['p10']:.2f} to {flow[day['date']]['p90']:.2f}"
                if day["date"] in flow
                else None
                for day in days
            ],
        },
        hide_index=True,
        alt="Day-by-day watering plan with rain, the middle forecast, and the likely river flow range.",
    )
    st.caption("Likely flow is the middle of the forecast. The range shows low to high.")
    if draft["forecast"]:
        st.subheader("River flow", anchor=False)
        RenderFlowChart(
            draft["observed"],
            draft["forecast"],
            "Observed river flow and the forecast likely range for the plan days.",
        )
    if draft["rain"]:
        st.subheader("Rain", anchor=False)
        st.bar_chart(
            {
                "Day": [
                    f"{date.fromisoformat(day['date']):%a} "
                    f"{date.fromisoformat(day['date']).day}"
                    for day in draft["rain"]
                ],
                "Rain (mm)": [day["precipitation"] for day in draft["rain"]],
            },
            x="Day",
            y="Rain (mm)",
            sort=False,
            height=240,
        )

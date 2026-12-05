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
        if st.button("Draft a water-saving plan", type="primary", disabled=not can_draft):
            with st.spinner("Mistral Large 4 is reading the forecast…"):
                try:
                    st.session_state["copilot_draft"] = agent.run(station_id, farmer)
                except (agent.CopilotError, ClickHouseError, *agent.MODEL_ERRORS):
                    st.error("Could not draft the plan. Check the trace and try again.")
        LoadLatestDraft("copilot_draft", station_id)
        saved = st.session_state.get("copilot_draft")
        if saved and saved["station_id"] == station_id:
            RenderDraft(saved)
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
    st.markdown(draft["summary"])
    RenderDayPlan(draft)
    for gap in draft["data_gaps"]:
        st.warning(f"Data gap · {gap}")
    with st.expander("View evidence and checks"):
        st.table(
            {
                "Date": [item["date"] for item in draft["evidence"]],
                "p10 (m³/s)": [item["p10"] for item in draft["evidence"]],
                "p90 (m³/s)": [item["p90"] for item in draft["evidence"]],
            },
            hide_index=True,
        )
        st.json({"checks": draft["checks"], "judge": draft["judge"]})


def DayLabel(iso_date: str) -> str:
    day = date.fromisoformat(iso_date)
    return f"{day:%A} {day.day} {day:%b}"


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
            "River flow (m³/s)": [
                f"{flow[day['date']]['p10']:.2f} to {flow[day['date']]['p90']:.2f}"
                if day["date"] in flow
                else None
                for day in days
            ],
        },
        hide_index=True,
        alt="Day-by-day watering plan with rain and the likely river flow range.",
    )
    st.caption("River flow shows the likely range, from low to high.")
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

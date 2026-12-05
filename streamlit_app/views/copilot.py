import os
from typing import Any

import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError
from copilot import agent, services


def RenderCopilot(
    draft: list[str],
    farmer: dict[str, Any],
    station_id: str | None,
    station_name: str | None,
) -> None:
    with st.container(border=True):
        st.header("Water-saving plan", anchor=False)
        st.write(
            "Sample scenario · A vegetable grower wants to adjust the next irrigation without withdrawing more water."
        )
        if not services.live():
            RenderSampleDraft(draft)
            return
        if station_id is None:
            st.info("Pick a river station on the Map tab to draft a plan.")
            return
        st.caption(f"Station · {station_name} · {station_id}")
        if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
            st.caption("Langfuse keys are missing. Tracing is off.")
        if st.button("Draft a water-saving plan", type="primary"):
            with st.spinner("Mistral Large 4 is reading the forecast…"):
                try:
                    st.session_state["copilot_draft"] = agent.run(station_id, farmer)
                except (agent.CopilotError, ClickHouseError, *agent.MODEL_ERRORS):
                    st.error("Could not draft the plan. Check the trace and try again.")
        if "copilot_draft" in st.session_state:
            RenderDraft(st.session_state["copilot_draft"])


def RenderSampleDraft(draft: list[str]) -> None:
    if st.button("Draft a water-saving plan", type="primary"):
        st.session_state["draft_visible"] = True
    if st.session_state.get("draft_visible"):
        st.markdown("**Sample draft · Awaiting review**")
        for step in draft:
            st.write(step)


def RenderDraft(draft: dict[str, Any]) -> None:
    try:
        decision = services.decision(draft["run_id"])
    except ClickHouseError:
        st.error("Could not read the review decision from ClickHouse.")
        return
    if decision is None:
        st.markdown("**Draft · Awaiting review**")
    elif decision["status"] == "approved":
        st.success(f"Approved by {decision['reviewer']}")
    else:
        st.error(f"Rejected by {decision['reviewer']}")
    st.caption(
        f"Station {draft['station_id']} · "
        f"Timestral forecast issued {draft['forecast_issued_at'] or 'unknown'} · "
        f"{draft['horizon_days'] or 0}-day horizon"
    )
    for number, step in enumerate(draft["steps"], start=1):
        st.markdown(f"{number}. {step}")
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
    if decision is None:
        RenderReview(draft)


def RenderReview(draft: dict[str, Any]) -> None:
    with st.form("review"):
        st.markdown("**Rule 5 review**")
        reviewer = st.text_input("Designated reviewer name")
        passcode = st.text_input("Reviewer passcode", type="password")
        approve = st.form_submit_button("Approve", type="primary")
        reject = st.form_submit_button("Reject")
    if not (approve or reject):
        return
    try:
        agent.review(draft, approve, reviewer, passcode)
    except agent.ReviewError as error:
        st.error(str(error))
        return
    except ClickHouseError:
        st.error("Could not save the decision to ClickHouse. Try again.")
        return
    st.rerun()

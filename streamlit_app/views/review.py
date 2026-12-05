import os

import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError

from copilot import agent, services


def LoadLatestDraft(state_key: str, station_id: str, vessel_key: str = "") -> None:
    if st.button("Load draft for review", key=f"load_{state_key}"):
        try:
            draft = services.latest_draft(station_id, vessel_key)
        except (ClickHouseError, ValueError):
            st.error("Could not load the saved draft. Try again.")
            return
        if draft is None:
            st.info("There is no saved draft for this selection.")
        else:
            st.session_state[state_key] = draft


def RenderHumanReview(draft: dict | None = None, *, sample_key: str = "") -> None:
    if (draft is None) == (not sample_key):
        raise ValueError("Provide either a saved draft or a sample review key.")
    st.subheader("Human review", anchor=False)
    if draft is None:
        status = st.session_state.get(sample_key)
        st.caption("Sample review · This session only")
    else:
        try:
            decision = services.decision(draft["run_id"])
        except ClickHouseError:
            st.error("Could not check the review status. Reload the draft to try again.")
            return
        status = decision["status"] if decision else None
    if status:
        st.write(f"Decision: {status.capitalize()}")
        return

    st.write("Awaiting review")
    if draft is not None and not (
        os.environ.get("COPILOT_REVIEWER", "").strip()
        and os.environ.get("COPILOT_REVIEWER_PASSCODE")
    ):
        st.info("Reviewer access is not configured.")
        return

    form_key = f"review_{draft['run_id']}" if draft is not None else f"review_{sample_key}"
    with st.form(form_key, clear_on_submit=True, enter_to_submit=False):
        if draft is not None:
            reviewer = st.text_input("Reviewer name", key=f"{form_key}_name")
            passcode = st.text_input("Reviewer passcode", type="password", key=f"{form_key}_passcode")
        else:
            reviewer = passcode = ""
        approve, reject = st.columns(2)
        approved = approve.form_submit_button("Approve plan", type="primary")
        rejected = reject.form_submit_button("Reject plan")
    if approved or rejected:
        if draft is None:
            st.session_state[sample_key] = "approved" if approved else "rejected"
            st.rerun()
            return
        try:
            agent.review(draft, approved, reviewer, passcode)
        except agent.ReviewError as error:
            st.error(str(error))
        except ClickHouseError:
            st.error("Could not confirm the decision. Reload the draft to check its status.")
        else:
            st.rerun()

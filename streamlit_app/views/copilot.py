import streamlit as st


def RenderCopilot(draft: list[str]) -> None:
    with st.container(border=True):
        st.header("Water-saving plan", anchor=False)
        st.write(
            "Sample scenario · A vegetable grower wants to adjust the next irrigation without withdrawing more water."
        )
        if st.button("Draft a water-saving plan", type="primary"):
            st.session_state["draft_visible"] = True
        if st.session_state.get("draft_visible"):
            st.markdown("**Sample draft · Awaiting review**")
            for step in draft:
                st.write(step)

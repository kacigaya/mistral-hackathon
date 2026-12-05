import streamlit as st


def RenderCopilot(draft: list[str]) -> None:
    with st.container(border=True):
        st.header("Plan d’économie d’eau", anchor=False)
        st.write(
            "Scénario fictif · Un maraîcher veut adapter son prochain arrosage sans prélever plus d’eau."
        )
        if st.button("Préparer un plan d’économie d’eau", type="primary"):
            st.session_state["draft_visible"] = True
        if st.session_state.get("draft_visible"):
            st.markdown("**Brouillon d’exemple · En attente de validation**")
            for step in draft:
                st.write(step)

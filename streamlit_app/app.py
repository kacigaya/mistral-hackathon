import json
from pathlib import Path

import streamlit as st
from views.copilot import RenderCopilot
from views.forecast import RenderBacktest, RenderForecast

st.set_page_config(page_title="Bulletin sécheresse", layout="wide")
st.title("Bulletin sécheresse", anchor=False)
st.caption("Données d’exemple · Station fictive")

sample_path = Path(__file__).parent / "data" / "samples" / "river.json"
try:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
except (OSError, ValueError):
    st.error(
        "Impossible de lire le scénario d’exemple. Vérifiez le fichier river.json, puis rechargez la page."
    )
    st.stop()

bulletin, backtest = st.tabs(["Bulletin", "Test rétrospectif"])
with bulletin:
    RenderForecast(
        sample["observed"],
        sample["forecast"],
        sample["threshold"],
        sample["anomaly_score"],
    )
    RenderCopilot(sample["draft"])
with backtest:
    RenderBacktest(sample["backtest"])

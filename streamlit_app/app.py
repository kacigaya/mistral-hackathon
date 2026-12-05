import json
from pathlib import Path

import streamlit as st
from views.copilot import RenderCopilot
from views.forecast import RenderBacktest, RenderForecast

st.set_page_config(page_title="Drought bulletin", layout="wide")
st.title("Drought bulletin", anchor=False)
st.caption("Sample data · Fictional monitoring station")

sample_path = Path(__file__).parent / "data" / "samples" / "river.json"
try:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    farmer = json.loads(
        (sample_path.parent / "farmer.json").read_text(encoding="utf-8")
    )
except (OSError, ValueError):
    st.error(
        "Could not load the sample scenario. Check river.json and farmer.json, then reload the page."
    )
    st.stop()

bulletin, backtest = st.tabs(["Bulletin", "Backtest"])
with bulletin:
    RenderForecast(
        sample["observed"],
        sample["forecast"],
        sample["threshold"],
        sample["anomaly_score"],
    )
    RenderCopilot(sample["draft"], farmer)
with backtest:
    RenderBacktest(sample["backtest"])

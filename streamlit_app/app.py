import json
import os
from pathlib import Path

import streamlit as st
from views.copilot import RenderCopilot
from views.forecast import RenderBacktest, RenderForecast
from views.map import load_france_stations, render_france_map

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

catalog = load_france_stations()
stations = dict(zip(catalog["station_id"], catalog["name"]))
pilot_station = os.environ.get("COPILOT_STATION_ID", "")
picked_station = st.session_state.get("map_river_search") or pilot_station
station_id = picked_station if picked_station in stations else None

bulletin, river_map, backtest = st.tabs(["Bulletin", "Map", "Backtest"])
with bulletin:
    RenderForecast(
        sample["observed"],
        sample["forecast"],
        sample["threshold"],
        sample["anomaly_score"],
    )
    RenderCopilot(sample["draft"], farmer, station_id, stations.get(station_id))
with river_map:
    render_france_map(pilot_station if pilot_station in stations else None)
with backtest:
    RenderBacktest(sample["backtest"])

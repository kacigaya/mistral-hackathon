import json
from pathlib import Path

import live
import streamlit as st
from views.copilot import RenderCopilot
from views.backtest import RenderBacktestComparison
from views.forecast import RenderBacktest, RenderForecast

st.set_page_config(page_title="Drought bulletin", layout="wide")
st.title("Drought bulletin", anchor=False)

with st.sidebar:
    source = st.segmented_control(
        "Data source",
        ["Sample", "ClickHouse"],
        default="Sample",
        required=True,
        key="source",
    )

if source == "ClickHouse":
    if not live.configured():
        st.error("ClickHouse is not configured. Fill CLICKHOUSE_HOST and CLICKHOUSE_PASSWORD in .env.")
        st.stop()
    try:
        stations = live.forecast_stations()
    except Exception as exc:  # network or auth problems should not crash the demo
        st.error(f"Could not reach ClickHouse: {exc}")
        st.stop()
    if not stations:
        st.info("No forecasts in ClickHouse yet. Run sql/forecast.sql first.")
        st.stop()
    names = {s["station_id"]: s["name"] for s in stations}
    with st.sidebar:
        station_id = st.selectbox(
            "Station", list(names), format_func=lambda sid: f"{names[sid]} ({sid})"
        )
    data = live.load(station_id)
    st.caption(
        f"ClickHouse · {names[station_id]} · {data['model']} forecast issued {data['issued_at']}"
    )
    bulletin, backtest = st.tabs(["Bulletin", "Backtest"])
    with bulletin:
        RenderForecast(
            data["observed"], data["forecast"], None, data["anomaly_score"], live=True
        )
        st.info("No water-saving plan in ClickHouse yet for this station.")
    with backtest:
        RenderBacktestComparison(station_id)
    st.stop()

st.caption("Sample data · Fictional monitoring station")

sample_path = Path(__file__).parent / "data" / "samples" / "river.json"
try:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
except (OSError, ValueError):
    st.error(
        "Could not load the sample scenario. Check river.json and reload the page."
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
    RenderCopilot(sample["draft"])
with backtest:
    RenderBacktest(sample["backtest"])

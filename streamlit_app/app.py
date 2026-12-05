import base64
import json
import os
from pathlib import Path

import live
import streamlit as st
from views.backtest import RenderBacktestComparison
from views.copilot import RenderCopilot
from views.fluvial import RenderFluvialCopilot
from views.forecast import RenderBacktest, RenderForecast
from views.outlook import RenderCustomForecast
from views.map import get_station_meta, load_france_stations, render_france_map

st.set_page_config(page_title="Drought bulletin", layout="wide")
st.title("Drought bulletin", anchor=False)

APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "static" / "chateau-logo.png"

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
    bulletin, outlook, backtest = st.tabs(["Bulletin", "Forecast", "Backtest"])
    with bulletin:
        RenderForecast(
            data["observed"], data["forecast"], None, data["anomaly_score"], live=True
        )
        st.info("No water-saving plan in ClickHouse yet for this station.")
    with outlook:
        RenderCustomForecast(station_id)
    with backtest:
        RenderBacktestComparison(station_id)
    st.stop()

st.set_page_config(
    page_title="Chat'eau · Drought bulletin",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else None,
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _logo_data_uri() -> str:
    if not LOGO_PATH.is_file():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_brand_header() -> None:
    uri = _logo_data_uri()
    img_html = (
        f"<img src='{uri}' alt=\"Chat'eau logo\" "
        "style='width:84px;height:84px;object-fit:contain;image-rendering:pixelated;display:block;'/>"
        if uri
        else ""
    )
    st.markdown(
        "<div style='display:flex;align-items:center;gap:16px;margin:0 0 12px 0;'>"
        f"{img_html}"
        "<div style='display:flex;flex-direction:column;line-height:1.15;'>"
        "<span style='font-size:2.05rem;font-weight:750;letter-spacing:-0.02em;color:#0f172a;'>Chat&#39;eau</span>"
        "<span style='font-size:0.9rem;color:#475569;'>France river forecasting &amp; drought bulletin</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )


sample_path = APP_DIR / "data" / "samples" / "river.json"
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

_render_brand_header()

catalog = load_france_stations()
stations = dict(zip(catalog["station_id"], catalog["name"]))
pilot_station = os.environ.get("COPILOT_STATION_ID", "")
default_station = (
    st.session_state.get("last_station_id")
    or (pilot_station if pilot_station in stations else None)
)
active_station_id: str | None = st.session_state.get("active_station_id")

if not active_station_id:
    st.caption(
        "Select any of France's 654 river stations on the map to open its 14-day flow forecast and water-saving plan."
    )
    picked_id, open_clicked = render_france_map(
        default_station,
        show_open_button=True,
    )
    if open_clicked and picked_id:
        st.session_state["active_station_id"] = picked_id
        st.session_state["last_station_id"] = picked_id
        st.session_state["draft_visible"] = False
        st.rerun()
else:
    if st.button("← Back to France map", key="back_to_france_map"):
        st.session_state["active_station_id"] = None
        st.rerun()

    station_id = active_station_id if active_station_id in stations else None
    meta = get_station_meta(station_id) if station_id else None
    if meta:
        st.title(meta["name"], anchor=False)
        st.caption(
            f"{meta['basin']} · {meta['station_id']} · "
            f"Catchment {meta['area_km2']:.1f} km² · Low-flow Q20 {meta['q20_m3_s']:.2f} m³/s · "
            "Sample forecast data"
        )
    else:
        st.title("Drought bulletin", anchor=False)
        st.caption("Sample data · Unknown monitoring station")

    bulletin, backtest = st.tabs(["Bulletin", "Backtest"])
    with bulletin:
        RenderForecast(
            sample["observed"],
            sample["forecast"],
            sample["threshold"],
            sample["anomaly_score"],
        )
        sector = (
            st.segmented_control(
                "Copilot mode",
                ["Irrigation (Farm)", "Fluvial Transport (Barges)"],
                default="Irrigation (Farm)",
                label_visibility="collapsed",
                key="copilot_sector_mode",
            )
            or "Irrigation (Farm)"
        )
        if sector == "Fluvial Transport (Barges)":
            live_draft = st.session_state.get("copilot_draft") or {}
            live_fc = (
                live_draft.get("forecast")
                if live_draft.get("station_id") == station_id and live_draft.get("forecast")
                else sample["forecast"]
            )
            q20_val = float(meta["q20_m3_s"]) if meta else float(sample["threshold"])
            RenderFluvialCopilot(
                station_id,
                meta["name"] if meta else "Selected river",
                live_fc,
                q20_val,
            )
        else:
            RenderCopilot(sample["draft"], farmer, station_id, stations.get(station_id))
    with backtest:
        RenderBacktest(sample["backtest"])

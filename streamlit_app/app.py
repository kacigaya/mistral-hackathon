import base64
import json
import os
from datetime import date
from pathlib import Path

import incidents
import live
import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError
from views.backtest import RenderBacktestComparison
from views.chat import RenderChatPopover, build_forecast_context
from views.copilot import RenderCopilot, RenderDraft, RenderRunExtras
from views.fluvial import RenderFluvialCopilot
from views.forecast import RenderBacktest, RenderForecast, RenderForecastEvidence
from views.outlook import RenderCustomForecast
from views.map import get_station_meta, load_france_stations, render_france_map

APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "static" / "chateau-logo.png"

st.set_page_config(
    page_title="Chat'eau · Drought bulletin",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else None,
    layout="wide",
)

with st.sidebar:
    source = st.segmented_control(
        "Data source",
        ["Sample", "ClickHouse", "Replay"],
        default="Sample",
        required=True,
        key="source",
    )

live_source = source == "ClickHouse"


@st.cache_data(show_spinner=False)
def _logo_data_uri() -> str:
    if not LOGO_PATH.is_file():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_brand_header(chat_ctx: dict) -> None:
    uri = _logo_data_uri()
    img_html = (
        f"<img src='{uri}' alt=\"Chat'eau logo\" "
        "style='width:84px;height:84px;object-fit:contain;image-rendering:pixelated;display:block;'/>"
        if uri
        else ""
    )
    brand_col, chat_col = st.columns([4, 1.3], vertical_alignment="center")
    brand_col.markdown(
        "<div style='display:flex;align-items:center;gap:16px;margin:0 0 12px 0;'>"
        f"{img_html}"
        "<div style='display:flex;flex-direction:column;line-height:1.15;'>"
        "<span style='font-size:2.05rem;font-weight:750;letter-spacing:-0.02em;'>Chat&#39;eau</span>"
        "<span style='font-size:0.9rem;'>France river forecasting &amp; drought bulletin</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )
    with chat_col:
        RenderChatPopover(chat_ctx)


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

if source == "Replay":
    try:
        replay = json.loads((sample_path.parent / "replay.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.error("The captured demo run could not be loaded.")
        st.stop()
    _render_brand_header(
        build_forecast_context(
            station_name=replay.get("station_name"),
            station_id=replay.get("station_id", "replay"),
            basin="Replay",
            forecast_rows=replay.get("forecast", []),
            threshold=None,
            anomaly_score=replay.get("anomaly_score"),
        )
    )
    st.title(replay["station_name"], anchor=False)
    st.caption(f"Offline replay · {replay['model']} issued {replay['issued_at']}")
    bulletin, backtest = st.tabs(["Bulletin", "Backtest"])
    with bulletin:
        st.info("Simulated low-flow drill with captured ClickHouse forecasts and agent responses.")
        RenderForecast(replay["observed"], replay["forecast"], None, replay["anomaly_score"], live=True)
        RenderForecastEvidence(replay, replay["forecast_sql"])
        RenderDraft(replay["draft"])
        RenderRunExtras(replay["draft"])
        st.caption("Captured decision status · Awaiting review")
    with backtest:
        RenderBacktest(replay["backtest"], f"the Timestral run issued {replay['backtest_issued_at']}",
                       metrics=replay["backtest_metrics"])
    st.stop()

catalog = load_france_stations()
stations = dict(zip(catalog["station_id"], catalog["name"]))
header_sid = (
    st.session_state.get("active_station_id")
    or st.session_state.get("last_station_id")
    or os.environ.get("COPILOT_STATION_ID", "")
)
header_meta = get_station_meta(header_sid) if header_sid in stations else None
_render_brand_header(
    build_forecast_context(
        station_name=header_meta["name"] if header_meta else None,
        station_id=header_sid if header_sid in stations else None,
        basin=header_meta["basin"] if header_meta else None,
        forecast_rows=sample["forecast"],
        threshold=sample["threshold"],
        anomaly_score=sample["anomaly_score"],
    )
)
available = set(stations)
if live_source:
    if not live.configured():
        st.error("Set CLICKHOUSE_HOST and CLICKHOUSE_PASSWORD in .env to use ClickHouse.")
        st.stop()
    try:
        available.intersection_update(row["station_id"] for row in live.forecast_stations())
    except (ClickHouseError, OSError):
        st.error("Could not load forecast stations from ClickHouse. Try again.")
        st.stop()
    if not available:
        st.info("ClickHouse has no stored forecasts for the stations on the France map.")
        st.stop()

pilot_station = os.environ.get("COPILOT_STATION_ID", "")
default_station = (
    st.session_state.get("last_station_id")
    or (pilot_station if pilot_station in stations else None)
)
active_station_id: str | None = st.session_state.get("active_station_id")
if live_source and active_station_id not in available:
    st.session_state["active_station_id"] = active_station_id = None

if not active_station_id:
    if live_source:
        st.caption("ClickHouse · The map shows stations with a stored forecast.")
    else:
        st.caption(f"Sample · Select any of France's {len(stations)} river stations to explore a fictional forecast.")
    picked_id, open_clicked = render_france_map(
        default_station,
        show_open_button=True,
        available_station_ids=available if live_source else None,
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
    data = sample
    forecast_caption = "Sample forecast data"
    if live_source and station_id:
        try:
            live_data = live.load(station_id)
        except (ClickHouseError, OSError):
            st.error("Could not load the station forecast from ClickHouse. Try again or pick another station.")
            st.stop()
        if live_data is None:
            st.info("ClickHouse has no stored forecast for this station.")
            st.stop()
        data = live_data
        forecast_caption = f"ClickHouse · {data['model']} issued {data['issued_at']}"
    if meta:
        st.title(meta["name"], anchor=False)
        st.caption(
            f"{meta['basin']} · {meta['station_id']} · "
            f"Catchment {meta['area_km2']:.1f} km² · Low-flow Q20 {meta['q20_m3_s']:.2f} m³/s · "
            f"{forecast_caption}"
        )
    else:
        st.title("Drought bulletin", anchor=False)
        st.caption("Sample data · Unknown monitoring station")

    show_outlook = live_source and bool(station_id)
    tabs = st.tabs(["Bulletin", "Backtest", "Forecast"] if show_outlook else ["Bulletin", "Backtest"])
    bulletin, backtest = tabs[0], tabs[1]
    if show_outlook:
        with tabs[2]:
            try:
                RenderCustomForecast(station_id)
            except (ClickHouseError, OSError):
                st.error("Could not load the forecast from ClickHouse. Try again.")
    with bulletin:
        q20 = float(meta["q20_m3_s"]) if meta else float(sample["threshold"])
        incident = incidents.low_flow(data["forecast"], q20, date.today()) if live_source else None
        RenderForecast(
            data["observed"],
            data["forecast"],
            data.get("threshold"),
            data["anomaly_score"],
            live=live_source,
        )
        if live_source:
            RenderForecastEvidence(data, live.forecast_sql())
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
            RenderFluvialCopilot(
                station_id,
                meta["name"] if meta else "Selected river",
                data["forecast"],
                q20,
                live_source=live_source,
                incident=incident,
            )
        else:
            RenderCopilot(sample, farmer, station_id, stations.get(station_id),
                          live_source=live_source, incident=incident)
    with backtest:
        if live_source and station_id:
            try:
                if live.benchmarks_available():
                    RenderBacktestComparison(station_id)
                else:
                    issued = data.get("backtest_issued_at") or data["issued_at"]
                    RenderBacktest(data["backtest"], f"the Timestral run issued {issued}",
                                   metrics=data.get("backtest_metrics"))
            except (ClickHouseError, OSError):
                st.error("Could not load the backtest from ClickHouse. Try again.")
        else:
            RenderBacktest(sample["backtest"])

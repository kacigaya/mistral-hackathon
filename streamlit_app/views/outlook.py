"""ClickHouse forecast for a horizon the user picks, run live through Timestral."""

import live
import streamlit as st
from views.forecast import RenderForecast

MAX_DAYS = 90
MODELS = {
    "chateau": "Chat'eau (Timestral + storm head)",
    "timestral": "Timestral-28M",
}


def RenderCustomForecast(station_id: str) -> None:
    issued_at = live.last_observed(station_id)
    if issued_at is None:
        st.info("No observed flow for this station yet, so there is nothing to forecast from.")
        return
    left, right = st.columns([2, 3])
    with left:
        days = st.number_input(
            "Days ahead", min_value=1, max_value=MAX_DAYS, value=14, step=1,
            key=f"fc_days_{station_id}",
        )
    with right:
        model = st.segmented_control(
            "Model", list(MODELS), format_func=MODELS.get, default="chateau", required=True,
            key=f"fc_model_{station_id}",
        )
    chateau = model == "chateau"
    rain_end = live.weather_forecast_end(station_id)
    rain_days = (rain_end - issued_at).days if rain_end else 0
    st.caption(
        f"Issued from the last observed day, {issued_at:%d %b %Y}. "
        + (f"The rain forecast covers {rain_days} days: longer horizons run on river flow only, "
           "so their band is wider." if rain_days > 0 else "No rain forecast is stored for this station.")
    )

    stored = live.stored_forecast(station_id, issued_at, int(days), chateau and rain_days >= days)
    if stored is None:
        if not live.tunnel_configured():
            st.warning("Set FORECAST_TUNNEL and FORECAST_TOKEN in .env to run Timestral.")
            return
        if not st.button("Run forecast", type="primary", icon=":material/play_arrow:",
                         key=f"fc_run_{station_id}"):
            return
        with st.spinner(f"Running {MODELS[model]} for {days} days…"):
            try:
                live.run_forecast(station_id, issued_at, int(days), chateau)
            except Exception:
                st.error("The forecast request failed. Check the tunnel and forecast server, then try again.")
                return
        stored = live.stored_forecast(station_id, issued_at, int(days), None)
        if stored is None:
            st.error("The run finished but no forecast was stored.")
            return
        live.forecast_stations.clear()
        live.load.clear()

    RenderForecast(stored["observed"], stored["forecast"], None, None, live=True)
    st.caption(f"Model · {stored['model']}")

"""Interactive PyDeck map of France with major rivers, watersheds, and 654 CAMELS-FR gauges."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pydeck as pdk
import streamlit as st

GEO_DIR = Path(__file__).resolve().parent.parent / "data" / "geo"
CARTO_POSITRON_NO_LABELS = "https://basemaps.cartocdn.com/gl/positron-nolabels-gl-style/style.json"
ESRI_WORLD_IMAGERY_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


def satellite_map_style_url() -> str:
    """Return a MapLibre raster style as a data URL string (required by Streamlit's DeckGlJsonChart)."""
    style = {
        "version": 8,
        "sources": {
            "esri-satellite": {
                "type": "raster",
                "tiles": [ESRI_WORLD_IMAGERY_TILES],
                "tileSize": 256,
                "attribution": "© Esri, Maxar, Earthstar Geographics",
            }
        },
        "layers": [
            {"id": "esri-satellite-layer", "type": "raster", "source": "esri-satellite"}
        ],
    }
    return "data:application/json;charset=utf-8," + quote(json.dumps(style, separators=(",", ":")))


@st.cache_data(show_spinner=False)
def load_france_stations() -> pd.DataFrame:
    """Load the 654-station French CAMELS-FR gauge catalog."""
    return pd.read_csv(GEO_DIR / "france_stations.csv")


def get_station_meta(station_id: str) -> dict | None:
    """Look up station metadata by station_id."""
    stations_df = load_france_stations()
    match = stations_df.loc[stations_df["station_id"] == station_id]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


@st.cache_data(show_spinner=False)
def load_france_geo_layers() -> tuple[dict, dict, dict]:
    """Load France outline, watershed basins, and major river GeoJSON layers."""
    outline = json.loads((GEO_DIR / "france_outline.geojson").read_text(encoding="utf-8"))
    basins = json.loads((GEO_DIR / "france_basins.geojson").read_text(encoding="utf-8"))
    rivers = json.loads((GEO_DIR / "france_rivers.geojson").read_text(encoding="utf-8"))

    for feat in rivers.get("features", []):
        props = feat.setdefault("properties", {})
        width = float(props.get("width_px", 1.8))
        props["glow_width_px"] = round(width * 2.5, 2)
        if props.get("is_fleuve"):
            kind = "Major French fleuve"
        elif props.get("is_regional_river"):
            kind = "Regional river (BD Topage)"
        else:
            kind = "French river / tributary"
        props["tooltip_title"] = props.get("name", "River")
        props["tooltip_body"] = kind

    return outline, basins, rivers


def build_france_map_deck(stations_df: pd.DataFrame, is_satellite: bool = False) -> pdk.Deck:
    """Build the PyDeck map with France coastline, basins, glowing rivers, and clickable gauges."""
    outline_geo, basins_geo, rivers_geo = load_france_geo_layers()

    df_map = stations_df.copy()
    df_map["dot_color"] = [[80, 188, 254, 240] if is_satellite else [20, 120, 240, 235]] * len(df_map)
    df_map["tooltip_title"] = df_map["name"]
    df_map["tooltip_body"] = [
        f"{basin} · {station_id}<br/>Catchment: {area:.1f} km² · Q20: {q20:.2f} m³/s"
        for basin, station_id, area, q20 in df_map[
            ["basin", "station_id", "area_km2", "q20_m3_s"]
        ].itertuples(index=False, name=None)
    ]

    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            id="france_outline",
            data=outline_geo,
            stroked=True,
            filled=not is_satellite,
            get_fill_color=[244, 249, 252, 115],
            get_line_color=[255, 255, 255, 200] if is_satellite else [100, 126, 142, 175],
            line_width_units="'pixels'",
            get_line_width=1.4 if is_satellite else 1.2,
            line_width_min_pixels=1.0,
            line_width_max_pixels=2.0,
            pickable=False,
        ),
        pdk.Layer(
            "GeoJsonLayer",
            id="france_basins",
            data=basins_geo,
            stroked=True,
            filled=False,
            get_line_color=[255, 255, 255, 95] if is_satellite else [138, 162, 178, 90],
            line_width_units="'pixels'",
            get_line_width=0.9,
            line_width_min_pixels=0.7,
            line_width_max_pixels=1.2,
            pickable=False,
        ),
        pdk.Layer(
            "GeoJsonLayer",
            id="rivers_glow",
            data=rivers_geo,
            stroked=True,
            filled=False,
            get_line_color=[14, 165, 233, 115] if is_satellite else [56, 189, 248, 60],
            get_line_width="properties.glow_width_px",
            line_width_units="'pixels'",
            line_width_min_pixels=3.0 if is_satellite else 2.8,
            line_width_max_pixels=9.0,
            line_cap_rounded=True,
            line_joint_rounded=True,
            pickable=False,
        ),
        pdk.Layer(
            "GeoJsonLayer",
            id="rivers_core",
            data=rivers_geo,
            stroked=True,
            filled=False,
            get_line_color=[125, 211, 252, 245] if is_satellite else "properties.color",
            get_line_width="properties.width_px",
            line_width_units="'pixels'",
            line_width_min_pixels=1.3 if is_satellite else 1.2,
            line_width_max_pixels=3.8,
            line_cap_rounded=True,
            line_joint_rounded=True,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="all_stations",
            data=df_map,
            get_position="[longitude, latitude]",
            get_fill_color="dot_color",
            get_line_color=[15, 23, 42, 220] if is_satellite else [255, 255, 255, 210],
            stroked=True,
            radius_units="'pixels'",
            get_radius=3.4 if is_satellite else 3.2,
            radius_min_pixels=2.6,
            radius_max_pixels=5.5,
            line_width_units="'pixels'",
            get_line_width=0.8,
            line_width_min_pixels=0.5,
            line_width_max_pixels=1.1,
            pickable=True,
        ),
    ]

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=46.5, longitude=2.35, zoom=4.6, pitch=0),
        map_provider="carto",
        map_style=satellite_map_style_url() if is_satellite else CARTO_POSITRON_NO_LABELS,
        tooltip={
            "html": "<div style='font-family:sans-serif;font-size:12px;'><b>{tooltip_title}</b><br/>{tooltip_body}</div>",
            "style": {
                "backgroundColor": "#0f172a",
                "color": "#f8fafc",
                "borderRadius": "6px",
                "padding": "6px 9px",
            },
        },
    )


def render_france_map(
    selected_station_id: str | None = None,
    *,
    show_open_button: bool = False,
    available_station_ids: set[str] | None = None,
) -> tuple[str, bool] | str:
    """Render the interactive France river map view.

    When ``show_open_button`` is True, returns ``(station_id, open_clicked)``.
    Otherwise returns ``station_id``.
    """
    stations_df = load_france_stations()
    if available_station_ids is not None:
        stations_df = stations_df[stations_df["station_id"].isin(available_station_ids)]
    visible_ids = set(stations_df["station_id"])

    m1, m2, m3 = st.columns(3)
    m1.metric("French Rivers Indexed", f"{len(stations_df):,}", border=True)
    m2.metric("River Basins Covered", f"{stations_df['basin'].nunique()}", border=True)
    m3.metric("Forecast Horizon", "14d + 90d", border=True)

    map_mode = (
        st.segmented_control(
            "Map layer",
            ["Editorial Light", "Satellite"],
            default="Editorial Light",
            label_visibility="collapsed",
            key="france_map_style",
        )
        or "Editorial Light"
    )
    is_satellite = map_mode == "Satellite"
    deck = build_france_map_deck(stations_df, is_satellite=is_satellite)

    map_event = st.pydeck_chart(
        deck,
        height=500,
        width="stretch",
        on_select="rerun",
        selection_mode="single-object",
        key="france_pydeck_map",
    )
    if map_event and getattr(map_event, "selection", None):
        picked = map_event.selection.get("objects", {}).get("all_stations") or []
        if picked and picked[0].get("station_id") in visible_ids:
            st.session_state["map_river_search"] = picked[0]["station_id"]

    gauge_color = "#50BCFE" if is_satellite else "#1478F0"
    legend_html = (
        "<div style='font-size:12px;margin:-4px 0 10px 0;display:flex;flex-wrap:wrap;row-gap:4px;'>"
        "<span style='display:inline-flex;align-items:center;gap:6px;margin-right:18px;'>"
        "<span style='width:18px;height:3px;background:#0e74ae;box-shadow:0 0 4px #38bdf8;display:inline-block;border-radius:2px;'></span>"
        "Major fleuves &amp; rivers</span>"
        f"<span style='display:inline-flex;align-items:center;gap:6px;'>"
        f"<span style='width:8px;height:8px;border-radius:50%;background:{gauge_color};border:1px solid #fff;display:inline-block;'></span>"
        f"French river gauges ({len(stations_df)}) · click any dot to select</span>"
        "</div>"
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    sorted_df = stations_df.sort_values("name")[["station_id", "name", "basin"]]
    labels = {
        station_id: f"{name} ({basin} · {station_id})"
        for station_id, name, basin in sorted_df.itertuples(index=False, name=None)
    }
    station_ids = list(labels)
    default_idx = station_ids.index(selected_station_id) if selected_station_id in labels else 0
    previous_pick = st.session_state.get("map_river_search")
    if previous_pick is not None and previous_pick not in visible_ids:
        del st.session_state["map_river_search"]

    if show_open_button:
        pick_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
        picked_id = pick_col.selectbox(
            "Select any French river (click a dot on the map or search below)",
            station_ids,
            index=default_idx,
            format_func=labels.__getitem__,
            key="map_river_search",
        )
        open_clicked = btn_col.button(
            "Open bulletin →",
            type="primary",
            width="stretch",
            key="open_river_bulletin",
        )
        return picked_id, open_clicked

    return st.selectbox(
        "Select any French river (search by river name, town, basin, or station ID)",
        station_ids,
        index=default_idx,
        format_func=labels.__getitem__,
        key="map_river_search",
    )


if __name__ == "__main__":
    st.set_page_config(page_title="France River Map", layout="wide")
    st.title("France River Network (654 Gauges)")
    picked_id = render_france_map()
    st.caption(f"Selected station: `{picked_id}`")

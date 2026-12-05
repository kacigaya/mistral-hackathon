"""Unit tests for the interactive France river map view and geospatial assets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from streamlit_app.views.map import (  # noqa: E402
    CARTO_POSITRON_NO_LABELS,
    build_france_map_deck,
    load_france_geo_layers,
    load_france_stations,
    satellite_map_style_url,
)


def test_france_station_catalog_loads_654_gauges():
    df = load_france_stations()
    assert len(df) == 654
    assert {"station_id", "name", "basin", "latitude", "longitude", "area_km2", "q20_m3_s"} <= set(df.columns)
    assert df["latitude"].between(41.0, 51.5).all()
    assert df["longitude"].between(-5.5, 10.0).all()
    assert df["basin"].nunique() == 6


def test_france_geo_layers_load_valid_geojson():
    outline, basins, rivers = load_france_geo_layers()
    assert outline["type"] == "FeatureCollection"
    assert len(outline["features"]) >= 1
    assert basins["type"] == "FeatureCollection"
    assert len(basins["features"]) >= 6
    assert rivers["type"] == "FeatureCollection"
    assert len(rivers["features"]) >= 40
    for feat in rivers["features"]:
        props = feat["properties"]
        assert "glow_width_px" in props
        assert "tooltip_title" in props
        assert "tooltip_body" in props


def test_build_france_map_deck_light_and_satellite():
    df = load_france_stations()

    light_deck = build_france_map_deck(df, is_satellite=False)
    assert light_deck.map_style == CARTO_POSITRON_NO_LABELS
    assert len(light_deck.layers) == 5

    sat_deck = build_france_map_deck(df, is_satellite=True)
    assert isinstance(sat_deck.map_style, str)
    assert sat_deck.map_style.startswith("data:application/json;charset=utf-8,")
    assert sat_deck.map_style == satellite_map_style_url()
    assert len(sat_deck.layers) == 5

    # Ensure deck serializes cleanly to JSON
    serialized = json.loads(sat_deck.to_json())
    assert len(serialized["layers"]) == 5

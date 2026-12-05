"""Unit tests for the Chat'eau PR #7–aligned fluvial transport planner and UI integration."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "streamlit_app"
sys.path.insert(0, str(APP_DIR))

from views.fluvial import VESSEL_CLASSES, build_fluvial_plan, day_label, default_vessel_for_river  # noqa: E402


def _rows(p10: float, est: float, p90: float, n: int = 7) -> list[dict]:
    return [
        {"date": f"2025-08-{13 + i:02d}", "p10": p10, "estimate": est, "p90": p90}
        for i in range(n)
    ]


def test_default_vessel_selection():
    assert default_vessel_for_river(0.8) == "freycinet"
    assert default_vessel_for_river(6.5) == "rhine_herne"
    assert default_vessel_for_river(35.0) == "grand_gabarit"


def test_day_label_matches_pr7_format():
    assert day_label("2025-08-13") == "Wednesday 13 Aug"
    assert day_label("2025-08-14") == "Thursday 14 Aug"


def test_normal_sailing_full_load_plain_language():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(8.5, 10.0, 12.0), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["min_load_pct"] == 100
    assert plan["grounding_days"] == 0
    assert plan["bridge_risk_days"] == 0
    assert len(plan["schedule"]) == 7
    assert plan["schedule"][0]["max_tonnes"] == VESSEL_CLASSES["rhine_herne"].max_tonnes
    assert plan["schedule"][0]["flow_range"] == "8.50 to 12.00"
    assert "p10" not in plan["summary"].lower()
    assert "p90" not in plan["summary"].lower()


def test_low_p10_triggers_grounding_cap():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(1.1, 2.5, 3.8), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["grounding_days"] == 7
    assert plan["min_load_pct"] < 70
    assert plan["schedule"][0]["action"] == "Split cargo"


def test_high_p90_triggers_bridge_clearance_risk():
    plan = build_fluvial_plan("La Meuse à Saint-Mihiel", _rows(15.0, 25.0, 45.0), q20_m3_s=5.31, vessel_key="rhine_herne")
    assert plan["bridge_risk_days"] == 7
    assert plan["nav_status"] == "Bridge clearance risk"
    assert plan["schedule"][0]["action"] == "Hold convoy"


def test_fluvial_mode_renders_pr7_day_table_without_reviewer():
    app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
    app.button(key="open_river_bulletin").click().run()
    app.session_state["copilot_sector_mode"] = "Fluvial Transport (Barges)"
    app.run()
    assert not app.exception
    assert any("Fluvial transport plan" in h.value for h in app.header)
    plan_tbl = next(t.value for t in app.table if "What to do" in t.value.columns)
    assert "River flow (m³/s)" in plan_tbl.columns
    assert "Safe draft" in plan_tbl.columns
    page = " ".join(item.value for item in [*app.markdown, *app.caption])
    assert "review" not in page.lower()

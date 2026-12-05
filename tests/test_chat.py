"""Unit tests for the top-right Chat'eau Copilot forecast Q&A popover."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "streamlit_app"
sys.path.insert(0, str(APP_DIR))

from views.chat import answer_forecast_question, build_forecast_context  # noqa: E402


SAMPLE_ROWS = [
    {"date": "2025-08-08", "p10": 2.9, "estimate": 3.1, "p90": 3.4},
    {"date": "2025-08-09", "p10": 2.0, "estimate": 2.2, "p90": 2.5},
]


def test_build_forecast_context_summarizes_bounds_and_alert_days():
    ctx = build_forecast_context(
        station_name="La Meuse à Saint-Mihiel",
        station_id="B222001001",
        basin="Rhin-Meuse",
        forecast_rows=SAMPLE_ROWS,
        threshold=2.4,
        anomaly_score=0.72,
    )
    assert ctx["horizon_days"] == 2
    assert ctx["min_flow_m3_s"] == 2.2
    assert ctx["max_flow_m3_s"] == 3.1
    assert ctx["days_below_threshold"] == 1


@patch.dict(os.environ, {"MISTRAL_API_KEY": ""})
def test_offline_answer_handles_irrigation_and_fluvial_questions():
    ctx = build_forecast_context(
        station_name="La Meuse à Saint-Mihiel",
        station_id="B222001001",
        basin="Rhin-Meuse",
        forecast_rows=SAMPLE_ROWS,
        threshold=2.4,
    )
    farm_ans = answer_forecast_question("When should I water?", ctx)
    assert "La Meuse à Saint-Mihiel" in farm_ans
    assert "2.40 m³/s" in farm_ans

    barge_ans = answer_forecast_question("Is it safe for barges?", ctx)
    assert "Fluvial Transport" in barge_ans


def test_chat_popover_renders_in_app_without_errors():
    app = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
    assert not app.exception
    assert len(app.get("popover")) >= 1
    assert any("Ask about" in m.value for m in app.markdown)

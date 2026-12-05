import json
import os
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import ANY, patch

import pandas as pd
from streamlit.testing.v1 import AppTest

os.environ.update(
    {"MISTRAL_API_KEY": "", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}
)

app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(app_dir))

import backtest  # noqa: E402

LIVE = {
    "MISTRAL_API_KEY": "test",
    "CLICKHOUSE_HOST": "test",
    "CLICKHOUSE_PASSWORD": "test",
    "COPILOT_STATION_ID": "O001004003",
}
DRAFT = {
    "run_id": "6f1c1b8e-8c55-4c3a-9b8b-3f0c6f1e2a10",
    "station_id": "O001004003",
    "trace_id": "0" * 32,
    "summary": "The river stays low. Keep your usual water.",
    "days": [
        {
            "date": "2025-08-13",
            "action": "water_less",
            "advice": "Water less. The river is low.",
        },
        {
            "date": "2025-08-14",
            "action": "skip",
            "advice": "Do not water. 19 mm of rain is expected.",
        },
    ],
    "forecast": [
        {"date": "2025-08-13", "p10": 2.3, "estimate": 2.7, "p90": 3.1},
        {"date": "2025-08-14", "p10": 2.2, "estimate": 2.6, "p90": 3.0},
    ],
    "observed": [{"date": "2025-08-12", "observed": 2.9}],
    "rain": [
        {"date": "2025-08-13", "precipitation": 0.0},
        {"date": "2025-08-14", "precipitation": 19.1},
    ],
    "evidence": [{"date": "2025-08-12", "p10": 2.3, "p90": 3.1}],
    "data_gaps": ["VigiEau did not answer."],
    "extra_withdrawal_m3": 0,
    "forecast_issued_at": "2025-08-07",
    "horizon_days": 14,
    "checks": {"rule_grounded": 1.0},
    "judge": None,
}

class streamlitDemoTest(unittest.TestCase):
    def testSampleSeries(self):
        sample = json.loads(
            (app_dir / "data" / "samples" / "river.json").read_text(encoding="utf-8")
        )
        forecast = sample["forecast"]
        self.assertEqual(len(forecast), 14)
        first_day = date.fromisoformat(sample["observed"][-1]["date"]) + timedelta(
            days=1
        )
        self.assertEqual(
            [date.fromisoformat(row["date"]) for row in forecast],
            [first_day + timedelta(days=offset) for offset in range(14)],
        )
        for row in forecast + sample["backtest"]:
            self.assertLessEqual(row["p10"], row["estimate"])
            self.assertLessEqual(row["estimate"], row["p90"])

    def testMapFirstThenBulletinAndBacktest(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 0)
        self.assertIn("654", app.caption[0].value)

        app.button(key="open_river_bulletin").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Sample forecast data", app.caption[0].value)
        self.assertIn("14-day", app.header[0].value)
        self.assertEqual([tab.label for tab in app.tabs], ["Bulletin", "Backtest"])
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        self.assertEqual([len(table.value) for table in app.table], [21, 7])
        metrics = app.tabs[1].markdown
        self.assertIn("0.16 m³/s", metrics[0].value)
        self.assertIn("86%", metrics[1].value)

        app.button(key="back_to_france_map").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 0)

    def testSampleDraftStaysAfterRerun(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        app.button(key="open_river_bulletin").click().run()
        self.assertFalse(any("Sample draft" in item.value for item in app.markdown))
        next(b for b in app.button if "Draft" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Sample draft" in item.value for item in app.markdown))
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Awaiting review" in item.value for item in app.markdown))


class backtestHelpersTest(unittest.TestCase):
    def testWindowRoundTrip(self):
        start, end = backtest.window_from_run(date(2021, 6, 30), 30)
        self.assertEqual((start, end), (date(2021, 7, 1), date(2021, 7, 30)))
        self.assertEqual(backtest.run_from_window(start, end), (date(2021, 6, 30), 30))
        self.assertEqual(
            backtest.run_from_window(date(2024, 7, 1), date(2024, 7, 1)), (date(2024, 6, 30), 1)
        )

    def testWindowLimits(self):
        with self.assertRaises(ValueError):
            backtest.run_from_window(date(2024, 7, 2), date(2024, 7, 1))
        with self.assertRaises(ValueError):
            backtest.run_from_window(date(2024, 1, 1), date(2024, 1, 1) + timedelta(days=90))
        self.assertEqual(
            backtest.run_from_window(date(2024, 1, 1), date(2024, 1, 1) + timedelta(days=89))[1], 90
        )

    def testSkill(self):
        days = pd.date_range("2021-07-01", periods=4)
        observed = pd.DataFrame({"date": days, "flow": [1.0, 2.0, 3.0, 4.0]})
        series = pd.DataFrame({
            "model": ["timestral"] * 4 + [backtest.GR6J] * 4,
            "date": list(days) * 2,
            "estimate": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
            "p10": [0.5, 1.5, 3.5, 3.5] + [None] * 4,
            "p90": [1.5, 2.5, 4.0, 4.5] + [None] * 4,
        })
        scores = {row["model"]: row for row in backtest.skill(observed, series)}
        self.assertAlmostEqual(scores["timestral"]["mae"], 0.0)
        self.assertAlmostEqual(scores["timestral"]["kge"], 1.0)
        self.assertAlmostEqual(scores["timestral"]["coverage"], 0.75)
        self.assertAlmostEqual(scores[backtest.GR6J]["mae"], 1.0)
        self.assertAlmostEqual(scores[backtest.GR6J]["rmse"], 1.0)
        self.assertIsNone(scores[backtest.GR6J]["coverage"])
        self.assertTrue(any("Sample draft" in item.value for item in app.markdown))


@patch.dict(os.environ, LIVE)
@patch("copilot.agent.run", return_value=DRAFT)
class liveCopilotTest(unittest.TestCase):
    def testLiveDraftShowsDayPlanWithoutReviewer(self, run):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        app.button(key="open_river_bulletin").click().run()
        next(b for b in app.button if "Draft" in b.label).click().run()
        self.assertFalse(app.exception)
        run.assert_called_once_with("O001004003", ANY)
        self.assertIn("VigiEau did not answer.", app.warning[1].value)
        plan = next(t.value for t in app.table if "Day" in t.value.columns)
        self.assertEqual(list(plan["Day"]), ["Wednesday 13 Aug", "Thursday 14 Aug"])
        self.assertEqual(list(plan["What to do"]), ["Water less", "Do not water"])
        self.assertEqual(list(plan["Rain (mm)"]), ["0.0", "19.1"])
        self.assertEqual(
            list(plan["River flow (m³/s)"]), ["2.30 to 3.10", "2.20 to 3.00"]
        )
        self.assertEqual(len(app.get("vega_lite_chart")), 4)
        self.assertFalse(app.text_input)
        page = " ".join(item.value for item in [*app.markdown, *app.caption])
        self.assertNotIn("review", page.lower())

    def testMapSelectionChoosesStation(self, run):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertEqual(app.selectbox(key="map_river_search").value, "O001004003")
        app.selectbox(key="map_river_search").set_value("K040301001").run()
        app.button(key="open_river_bulletin").click().run()
        self.assertIn(
            "Station · Le Lignon au Chambon-sur-Lignon · K040301001",
            [c.value for c in app.caption],
        )
        next(b for b in app.button if "Draft" in b.label).click().run()
        self.assertFalse(app.exception)
        run.assert_called_once_with("K040301001", ANY)

    @patch.dict(os.environ, {"COPILOT_STATION_ID": ""})
    def testUnknownActiveStationAsksForMapPick(self, run):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10)
        app.session_state["active_station_id"] = "NOT_A_STATION"
        app.run()
        self.assertTrue(any("Map tab" in item.value for item in app.info))
        run.assert_not_called()
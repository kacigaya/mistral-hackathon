import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(app_dir))

import backtest  # noqa: E402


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

    def testBulletinAndBacktest(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertFalse(app.exception)
        self.assertIn("Sample data", app.caption[0].value)
        self.assertIn("14-day", app.header[0].value)
        self.assertEqual([tab.label for tab in app.tabs], ["Bulletin", "Backtest"])
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        self.assertEqual([len(table.value) for table in app.table], [21, 7])
        metrics = app.tabs[1].markdown
        self.assertIn("0.16 m³/s", metrics[0].value)
        self.assertIn("86%", metrics[1].value)

    def testDraftRemainsPendingAfterRerun(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertFalse(any("Awaiting review" in item.value for item in app.markdown))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Awaiting review" in item.value for item in app.markdown))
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

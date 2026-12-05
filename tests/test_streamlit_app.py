import json
import unittest
from datetime import date, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"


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
        self.assertIn("Données d’exemple", app.caption[0].value)
        self.assertIn("14 jours", app.header[0].value)
        self.assertEqual(
            [tab.label for tab in app.tabs], ["Bulletin", "Test rétrospectif"]
        )
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        self.assertEqual([len(table.value) for table in app.table], [21, 7])
        metrics = app.tabs[1].markdown
        self.assertIn("0,16 m³/s", metrics[0].value)
        self.assertIn("86%", metrics[1].value)

    def testDraftRemainsPendingAfterRerun(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertFalse(
            any("En attente de validation" in item.value for item in app.markdown)
        )
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any("En attente de validation" in item.value for item in app.markdown)
        )
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any("En attente de validation" in item.value for item in app.markdown)
        )

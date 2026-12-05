import json
import os
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import ANY, patch

from streamlit.testing.v1 import AppTest

os.environ.update(
    {"MISTRAL_API_KEY": "", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}
)

app_dir = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(app_dir))
LIVE = {
    "MISTRAL_API_KEY": "test",
    "CLICKHOUSE_HOST": "test",
    "CLICKHOUSE_PASSWORD": "test",
    "COPILOT_STATION_ID": "O001004003",
    "COPILOT_REVIEWER": "Alex",
    "COPILOT_REVIEWER_PASSCODE": "s3cret",
}
DRAFT = {
    "run_id": "6f1c1b8e-8c55-4c3a-9b8b-3f0c6f1e2a10",
    "station_id": "O001004003",
    "trace_id": "0" * 32,
    "steps": ["Water at night."],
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

    def testBulletinAndBacktest(self):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertFalse(app.exception)
        self.assertIn("Sample data", app.caption[0].value)
        self.assertIn("14-day", app.header[0].value)
        self.assertEqual(
            [tab.label for tab in app.tabs], ["Bulletin", "Map", "Backtest"]
        )
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        self.assertEqual([len(table.value) for table in app.table], [21, 7])
        metrics = app.tabs[2].markdown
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


@patch.dict(os.environ, LIVE)
@patch("copilot.agent.run", return_value=DRAFT)
class liveCopilotTest(unittest.TestCase):
    def testApprovedOnlyAfterDesignatedDecision(self, run):
        decisions = []
        with (
            patch(
                "copilot.services.decision",
                side_effect=lambda _: decisions[0] if decisions else None,
            ),
            patch(
                "copilot.services.save_output",
                side_effect=lambda *args, reviewer: decisions.append(
                    {"status": args[4], "reviewer": reviewer}
                ),
            ),
        ):
            app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
            app.button[0].click().run()
            run.assert_called_once_with("O001004003", ANY)
            self.assertTrue(
                any("Awaiting review" in item.value for item in app.markdown)
            )
            self.assertIn("VigiEau did not answer.", app.warning[1].value)

            app.text_input[0].input("alex")
            app.text_input[1].input("guess")
            next(b for b in app.button if b.label == "Approve").click().run()
            self.assertIn("designated reviewer", app.error[0].value)
            self.assertEqual(decisions, [])
            self.assertFalse(app.success)

            app.text_input[1].input("s3cret")
            next(b for b in app.button if b.label == "Approve").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(decisions, [{"status": "approved", "reviewer": "Alex"}])
            self.assertEqual(app.success[0].value, "Approved by Alex")
            self.assertFalse(
                any("Awaiting review" in item.value for item in app.markdown)
            )

    def testMapSelectionChoosesStation(self, run):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10).run()
        self.assertEqual(app.selectbox(key="map_river_search").value, "O001004003")
        app.selectbox(key="map_river_search").set_value("K040301001").run()
        self.assertIn(
            "Station · Le Lignon au Chambon-sur-Lignon · K040301001",
            [c.value for c in app.caption],
        )
        app.button[0].click().run()
        self.assertFalse(app.exception)
        run.assert_called_once_with("K040301001", ANY)

    @patch.dict(os.environ, {"COPILOT_STATION_ID": ""})
    def testNoStationAsksForMapPick(self, run):
        app = AppTest.from_file(str(app_dir / "app.py"), default_timeout=10)
        app.session_state["map_river_search"] = "NOT_A_STATION"
        app.run()
        self.assertTrue(any("Map tab" in item.value for item in app.info))
        run.assert_not_called()

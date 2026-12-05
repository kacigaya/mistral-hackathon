import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from httpx2 import Response

os.environ.update(
    {"MISTRAL_API_KEY": "", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))

from copilot import agent, fluvial, services, specialists, telemetry, tools

FORECAST_ROWS = [
    {
        "issued_at": "2025-08-07",
        "date": "2025-08-08",
        "p10": 2.9,
        "p50": 3.1,
        "p90": 3.4,
        "model": "timestral-28m",
    },
    {
        "issued_at": "2025-08-07",
        "date": "2025-08-09",
        "p10": 2.7,
        "p50": 3.0,
        "p90": 3.3,
        "model": "timestral-28m",
    },
]
PLAN = {
    "summary": "The river stays low. Keep your usual water.",
    "days": [
        {
            "date": "2025-08-08",
            "action": "water",
            "advice": "You can water early. No rain is expected.",
        },
        {
            "date": "2025-08-09",
            "action": "skip",
            "advice": "Do not water. Rain is expected.",
        },
    ],
    "evidence": [{"date": "2025-08-09", "p10": 2.7, "p90": 3.3}],
    "data_gaps": [],
    "extra_withdrawal_m3": 0,
}
DRAFT = {
    "run_id": "6f1c1b8e-8c55-4c3a-9b8b-3f0c6f1e2a10",
    "station_id": "A105003001",
    "trace_id": "0" * 32,
}
VERDICT = {
    "groundedness": 1,
    "clarity": 0.8,
    "no_extra_withdrawal": 1,
    "reason": "Matches.",
}


def response(content="", calls=()):
    tool_calls = [
        SimpleNamespace(
            id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
        )
        for call_id, name, arguments in calls
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )


def test_specialist_dispatches_only_its_assigned_tools():
    with patch.object(specialists, "complete", side_effect=[
        {"tool_calls": [
            {"id": "a", "function": {"name": "get_forecast", "arguments": "{}"}},
            {"id": "b", "function": {"name": "get_water_restrictions", "arguments": "{}"}},
        ]},
        {"tool_calls": [{"id": "c", "function": {
            "name": specialists.SUBMIT, "arguments": '{"findings": "Low flow", "risks": []}',
        }}]},
    ]), patch.object(tools, "dispatch", return_value={"steps": FORECAST_ROWS}) as dispatch:
        report, results = specialists.run(
            "Forecast & Anomaly", "Read the forecast.", ("get_forecast",),
            "A105003001", telemetry.RunTracker(),
        )
    dispatch.assert_called_once_with("get_forecast", {}, "A105003001")
    assert report["findings"] == "Low flow"
    assert list(results) == ["get_forecast"]


def test_telemetry_estimates_cost_and_uses_langfuse_link():
    tracker = telemetry.RunTracker()
    tracker.add_usage("mistral-large-4-0", 100, 25)
    tracker.add_usage("mistral-small-latest", 100, 31)
    metrics = tracker.metrics()
    assert metrics["input_tokens"] == 200
    assert metrics["output_tokens"] == 56
    assert metrics["cost_usd"] == 0.000156
    assert metrics["latency_s"] >= 0
    url = "https://cloud.langfuse.com/project/demo/traces/trace-id"
    with patch.object(services.tracer, "get_trace_url", return_value=url) as link:
        assert telemetry.trace_url("trace-id") == url
    link.assert_called_once_with(trace_id="trace-id")


class toolDispatchTest(unittest.TestCase):
    @patch("copilot.tools.query")
    def testValidCall(self, query):
        query.return_value = [
            {"date": "2025-08-07", "flow_m3s": 3.2},
            {"date": "2025-08-06", "flow_m3s": 3.3},
        ]
        result = tools.dispatch("get_observations", '{"days": 2}', "A105003001")
        self.assertEqual(
            [day["date"] for day in result["days"]], ["2025-08-06", "2025-08-07"]
        )
        self.assertEqual(
            query.call_args.args[1], {"station_id": "A105003001", "days": 2}
        )

    @patch("copilot.tools.query")
    def testRejectedCalls(self, query):
        for name, arguments in [
            ("drop_table", "{}"),
            ("get_observations", '{"days": 500}'),
            ("get_forecast", '{"station_id": "other"}'),
            ("get_forecast", "not json"),
        ]:
            with self.subTest(name=name, arguments=arguments):
                self.assertIn("error", tools.dispatch(name, arguments, "A105003001"))
        query.assert_not_called()

    @patch("copilot.tools.query", return_value=[])
    def testMissingDataIsReported(self, _):
        self.assertIn(
            "No Timestral forecast",
            tools.dispatch("get_forecast", {}, "A105003001")["error"],
        )

    @patch("copilot.tools.station_location", return_value={"lat": 47.6, "lon": 7.2})
    @patch("copilot.tools.fetch_json")
    @patch("copilot.tools.query")
    def testRainCoversForecastWindow(self, query, fetch_json, _):
        query.return_value = [{"days": 2, "start": "2020-08-11", "end": "2020-08-12"}]
        fetch_json.return_value = {
            "daily": {
                "time": ["2020-08-11", "2020-08-12"],
                "precipitation_sum": [0.0, 4.2],
            }
        }
        result = tools.dispatch("get_rain_forecast", "{}", "A105003001")
        url, params = fetch_json.call_args.args
        self.assertIn("archive-api", url)
        self.assertEqual(
            (params["start_date"], params["end_date"]), ("2020-08-11", "2020-08-12")
        )
        self.assertIn("observed rain", result["source"])
        self.assertEqual(
            result["days"][1], {"date": "2020-08-12", "precipitation": 4.2}
        )

        query.return_value = [{"days": 0, "start": "1970-01-01", "end": "1970-01-01"}]
        self.assertIn("error", tools.dispatch("get_rain_forecast", "{}", "A105003001"))


class agentTest(unittest.TestCase):
    @patch("copilot.specialists.run", return_value=({"findings": "Low flow.", "risks": []}, {}))
    @patch("copilot.tools.fetch_json", return_value=[])
    @patch("copilot.tools.station_location", return_value={"lat": 45.7, "lon": 4.8})
    @patch("copilot.services.query", return_value=[])
    @patch("copilot.services.clickhouse")
    @patch("copilot.tools.query", return_value=FORECAST_ROWS)
    @patch("copilot.services.mistral")
    def testDraftStaysPendingWithoutReviewer(self, mistral, _, clickhouse, _decision, _location, _http, delegate):
        mistral.return_value.chat.complete.side_effect = [
            response(content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text=json.dumps({
                    "specialists": list(agent.SPECIALISTS), "focus": "Low flow.",
                })),
            ]),
            response(content=json.dumps({"concerns": ["Low flow."], "focus": "Check flow."})),
            response(content=json.dumps(PLAN)),
            response(
                calls=[
                    ("call-1", "get_forecast", "{}"),
                    ("call-r", "get_water_restrictions", "{}"),
                ]
            ),
            response(calls=[("call-2", "submit_plan", json.dumps(PLAN))]),
            response(content=json.dumps(VERDICT)),
        ]
        draft = agent.run("A105003001", {"crop": "Vegetables"})

        requested = [call.args[0] for call in delegate.call_args_list]
        self.assertEqual(requested, ["Data", "Forecast & Anomaly"])
        workflow = [entry["name"] for entry in draft["workflow"]]
        self.assertLess(workflow.index("Critic"), workflow.index("Drafter"))
        self.assertLess(workflow.index("Drafter"), workflow.index("Final decision"))
        self.assertEqual(draft["forecast_model"], "timestral-28m")
        self.assertEqual(draft["execution_plan"]["focus"], "Low flow.")
        self.assertEqual(draft["metrics"]["input_tokens"], 6)
        self.assertGreater(draft["metrics"]["cost_usd"], 0)
        self.assertEqual(draft["evaluations"]["judge_clarity"], 0.8)

        messages = mistral.return_value.chat.complete.call_args_list[-2].kwargs[
            "messages"
        ]
        self.assertEqual(
            [m["tool_call_id"] for m in messages if m["role"] == "tool"],
            ["call-1", "call-r", "call-2"],
        )
        self.assertEqual(draft["days"], PLAN["days"])
        self.assertEqual(
            draft["forecast"][0],
            {"date": "2025-08-08", "p10": 2.9, "estimate": 3.1, "p90": 3.4},
        )
        self.assertEqual((draft["observed"], draft["rain"]), ([], []))
        self.assertEqual(draft["forecast_issued_at"], "2025-08-07")
        self.assertEqual(draft["horizon_days"], 2)
        self.assertEqual(set(draft["checks"].values()), {1.0})
        self.assertEqual(draft["judge"], VERDICT)
        row = dict(
            zip(
                clickhouse.return_value.insert.call_args.kwargs["column_names"],
                clickhouse.return_value.insert.call_args.args[1][0],
            )
        )
        self.assertEqual(
            (row["kind"], row["status"], row["reviewer"]), ("plan", "draft", "")
        )
        self.assertIsNone(agent.services.decision(draft["run_id"]))

    @patch("copilot.services.mistral")
    def testNoPlanAfterMaxRounds(self, mistral):
        mistral.return_value.chat.complete.return_value = response(content="Done.")
        with self.assertRaises(agent.CopilotError):
            agent.draft_plan("A105003001", {})
        self.assertEqual(
            mistral.return_value.chat.complete.call_count, agent.MAX_ROUNDS
        )

    def testRuleChecks(self):
        results = {
            "get_forecast": {"steps": FORECAST_ROWS},
            "get_water_restrictions": {"error": "get_water_restrictions failed"},
        }
        plan = {
            **PLAN,
            "evidence": [{"date": "2025-08-09", "p10": 2.0, "p90": 3.3}],
            "extra_withdrawal_m3": 50,
        }
        self.assertEqual(
            agent.rule_checks(plan, results),
            {
                "rule_grounded": 0.0,
                "rule_no_extra_withdrawal": 0.0,
                "rule_checked_restrictions": 0.0,
                "rule_reports_gaps": 0.0,
            },
        )
        rounded = {
            **PLAN,
            "evidence": [{"date": "2025-08-08", "p10": 2.9, "p90": 3.4}],
            "data_gaps": ["No VigiEau data."],
        }
        checks = agent.rule_checks(rounded, results)
        self.assertEqual(checks["rule_grounded"], 1.0)
        self.assertEqual(checks["rule_reports_gaps"], 1.0)

    def testServerAddsGapForSkippedRestrictions(self):
        results = {"get_forecast": {"steps": FORECAST_ROWS}}
        plan = {**PLAN, "data_gaps": ["No soil moisture data."]}
        moved = {
            **PLAN,
            "days": [
                {"date": "2026-12-05", "action": "water", "advice": "You can water."}
            ],
        }
        self.assertEqual(agent.rule_checks(moved, results)["rule_grounded"], 0.0)
        self.assertEqual(
            agent.missing_data(results), ["VigiEau restrictions were not checked."]
        )
        self.assertEqual(
            agent.rule_checks(plan, results)["rule_checked_restrictions"], 0.0
        )


class SavedDraftTest(unittest.TestCase):
    @patch("copilot.services.query")
    def testRestoresDraftIdentityAndScopesSelection(self, query):
        query.return_value = [{
            "draft_id": DRAFT["run_id"],
            "station_id": DRAFT["station_id"],
            "langfuse_trace_id": DRAFT["trace_id"],
            "content": json.dumps({"run_id": "wrong", "trace_id": "wrong", "summary": "Check flow."}),
        }]
        self.assertEqual(
            services.latest_draft(DRAFT["station_id"]), {**DRAFT, "summary": "Check flow."}
        )
        self.assertEqual(query.call_args.args[1], {
            "station_id": DRAFT["station_id"], "plan_type": "water", "vessel_key": "",
        })
        query.return_value = []
        self.assertIsNone(services.latest_draft(DRAFT["station_id"], "freycinet"))
        self.assertEqual(query.call_args.args[1], {
            "station_id": DRAFT["station_id"], "plan_type": "fluvial", "vessel_key": "freycinet",
        })

    @patch("copilot.services.query")
    def testRejectsWrongStationOrInvalidRecord(self, query):
        for station_id, content in (("WRONG", "{}"), (DRAFT["station_id"], "[]")):
            with self.subTest(station=station_id, content=content):
                query.return_value = [{"station_id": station_id, "content": content}]
                with self.assertRaises(ValueError):
                    services.latest_draft(DRAFT["station_id"])


class FluvialDraftTest(unittest.TestCase):
    @patch("copilot.specialists.run", return_value=({"findings": "Check depth.", "risks": []}, {}))
    @patch("copilot.agent.MODEL", "mistral-large-4-0")
    @patch("copilot.services.save_output")
    @patch("copilot.tools.query", return_value=FORECAST_ROWS)
    @patch("copilot.services.mistral")
    def testDraftUsesStationForecastAndStaysPending(self, mistral, query, save_output, delegate):
        days = [
            {"date": row["date"], "action": "check_depth", "advice": "Check channel depth."}
            for row in FORECAST_ROWS
        ]
        plan = {"summary": "Check depths before dispatch.", "days": days}
        complete = mistral.return_value.chat.complete
        gateway_error = agent.MistralError("Gateway error", Response(520))
        planning = response(content=json.dumps(
            {"specialists": list(fluvial.SPECIALISTS)[:2], "focus": "Check depth."}
        ))
        critique = response(content=json.dumps({"concerns": ["Check depth."], "focus": "Check depth."}))
        proposal = response(content=json.dumps(plan))
        verdict = {"groundedness": 1, "clarity": 0.8, "respects_limits": 1, "reason": "Matches."}
        complete.side_effect = [
            planning,
            critique,
            proposal,
            gateway_error,
            response(calls=[("call-1", "submit_plan", json.dumps(plan))]),
            response(content=json.dumps(verdict)),
        ]

        draft = fluvial.run("A105003001", "freycinet", "Freycinet (300 t)", 1.0)

        self.assertEqual(query.call_args.args[1], {"station_id": "A105003001"})
        self.assertEqual(complete.call_count, 6)
        self.assertTrue(delegate.called)
        self.assertEqual(draft["judge"], verdict)
        self.assertEqual(draft["evaluations"]["judge_respects_limits"], 1)
        save_output.assert_called_once()
        decision = complete.call_args_list[-2].kwargs
        self.assertEqual(decision["model"], agent.MODEL)
        self.assertEqual(decision["reasoning_effort"], "low")
        evidence = json.loads(decision["messages"][1]["content"])
        self.assertEqual(evidence["vessel"], "Freycinet (300 t)")
        self.assertEqual(evidence["drafter_proposal"], plan)
        self.assertEqual(draft["forecast"]["steps"][0]["p10"], 2.9)
        self.assertEqual(draft["days"], days)
        self.assertEqual(draft["status"], "draft")
        _, station, kind, content, status, _ = save_output.call_args.args
        self.assertEqual((station, kind, status), ("A105003001", "plan", "draft"))
        self.assertEqual(json.loads(content)["days"], days)

        save_output.reset_mock()
        for error, attempts in ((gateway_error, 2), (agent.MistralError("Unauthorized", Response(401)), 1)):
            with self.subTest(status=error.status_code):
                complete.reset_mock()
                complete.side_effect = [planning, critique, proposal, *([error] * attempts)]
                with self.assertRaises(agent.MistralError):
                    fluvial.run("A105003001", "freycinet", "Freycinet (300 t)", 1.0)
                self.assertEqual(complete.call_count, attempts + 3)
                save_output.assert_not_called()
        complete.side_effect = None
        for invalid_days in ([days[0], days[0]], [{**days[0], "action": "sail"}, days[1]]):
            with self.subTest(days=invalid_days):
                complete.side_effect = [planning, critique, proposal, response(calls=[
                    ("call-2", "submit_plan", json.dumps({**plan, "days": invalid_days}))
                ])]
                with self.assertRaises(tools.ToolError):
                    fluvial.run("A105003001", "freycinet", "Freycinet (300 t)", 1.0)
        save_output.assert_not_called()

        query.return_value = []
        complete.reset_mock()
        with self.assertRaisesRegex(tools.ToolError, "No Timestral forecast"):
            fluvial.run("A105003001", "freycinet", "Freycinet (300 t)", 1.0)
        complete.assert_not_called()
        save_output.assert_not_called()


@patch.dict(
    os.environ, {"COPILOT_REVIEWER": "Alex", "COPILOT_REVIEWER_PASSCODE": "s3cret"}
)
@patch("copilot.services.save_output")
class reviewTest(unittest.TestCase):
    @patch("copilot.services.decision", return_value=None)
    def testDesignatedReviewerDecides(self, _, save_output):
        self.assertEqual(agent.review(DRAFT, True, " alex ", "s3cret"), "approved")
        self.assertEqual(
            save_output.call_args.args[2:5], ("decision", "approved", "approved")
        )
        self.assertEqual(save_output.call_args.kwargs["reviewer"], "Alex")

    @patch("copilot.services.decision", return_value=None)
    @patch.object(agent.tracer, "flush", side_effect=RuntimeError("Trace unavailable"))
    def testTraceFailureKeepsSavedDecision(self, _, __, save_output):
        with self.assertLogs("copilot.agent", level="WARNING"):
            self.assertEqual(agent.review(DRAFT, False, "Alex", "s3cret"), "rejected")
        save_output.assert_called_once()

    @patch("copilot.services.decision", return_value=None)
    def testOtherReviewerIsRejected(self, _, save_output):
        with self.assertRaises(agent.ReviewError):
            agent.review(DRAFT, True, "Sam", "s3cret")
        with self.assertRaises(agent.ReviewError):
            agent.review(DRAFT, True, "Alex", "guess")
        save_output.assert_not_called()

    @patch(
        "copilot.services.decision",
        return_value={"status": "rejected", "reviewer": "Alex"},
    )
    def testDecisionIsFinal(self, _, save_output):
        with self.assertRaises(agent.ReviewError):
            agent.review(DRAFT, True, "Alex", "s3cret")
        save_output.assert_not_called()


if __name__ == "__main__":
    unittest.main()

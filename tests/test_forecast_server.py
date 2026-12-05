import json
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from forecast_server import app as server


def predictions(_context, horizon, _known):
    return {name: np.full(horizon, value) for name, value in (("p10", 1), ("p50", 2), ("p90", 3))}


def history(_station, cutoff):
    return pd.Series(2.0, index=pd.date_range(end=cutoff, periods=5))


def test_forecast_does_not_fall_back_to_future_observed_weather():
    client = TestClient(server.app)
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", side_effect=history),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "covariates", return_value=None) as weather,
    ):
        result = client.get(
            "/forecast", params={"station_id": "pilot", "issued_at": "2026-11-20", "horizon": 2},
            headers={"X-Token": "test-token"},
        )
    assert result.status_code == 200
    assert [call.args[-1] for call in weather.call_args_list] == ["forecast"]
    rows = [json.loads(row) for row in result.text.splitlines()]
    assert [row["target_date"] for row in rows] == ["2026-11-21", "2026-11-22"]
    assert all(row["model"] == "timestral-28m" and row["model_size_m"] == 28 for row in rows)


def test_anomaly_records_the_comparison_issue_date():
    with (
        patch.object(server, "TOKEN", "test-token"),
        patch.object(server, "history", side_effect=history),
        patch.object(server, "run_timestral", side_effect=predictions),
        patch.object(server, "covariates", return_value=None),
    ):
        result = server.anomaly("pilot", date(2026, 12, 4), 2, "test-token")
    rows = [json.loads(row) for row in result.body.splitlines()]
    assert [row["date"] for row in rows] == ["2026-12-03", "2026-12-04"]
    assert all(row["issued_at"] == "2026-12-02" for row in rows)
    assert all(row["score"] == 0 and row["model"] == "timestral-28m" for row in rows)

<p align="center">
  <img src="streamlit_app/static/chateau-logo.png" alt="Chat'eau logo" width="120">
</p>

<h1 align="center">Chat'eau</h1>

<p align="center">
  <strong>River flow forecasting, drought bulletins, and human-reviewed water plans for France.</strong>
  <br>
  <em>Built for the Mistral Hackathon across 654 French gauging stations. Chat'eau pairs zero-shot Timestral forecasts called from ClickHouse SQL with a Mistral Large 4 copilot traced in Langfuse.</em>
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://shieldcn.dev/badge/Python-3.12-3776ab.svg?variant=secondary&amp;logo=python"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit 1.68" src="https://shieldcn.dev/badge/Streamlit-1.68-ff4b4b.svg?variant=secondary&amp;logo=streamlit"></a>
  <a href="https://clickhouse.com/docs"><img alt="ClickHouse" src="https://shieldcn.dev/badge/ClickHouse-Cloud-ffcc01.svg?variant=secondary&amp;logo=clickhouse"></a>
  <a href="https://docs.mistral.ai/models/mistral-large-4-0.md"><img alt="Mistral Large 4 and Timestral" src="https://shieldcn.dev/badge/Mistral-Large_4_%2B_Timestral-fa520f.svg?variant=secondary&amp;logo=mistralai"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://shieldcn.dev/badge/FastAPI-CPU_Inference-009688.svg?variant=secondary&amp;logo=fastapi"></a>
  <a href="https://langfuse.com/docs"><img alt="Langfuse 5.3" src="https://shieldcn.dev/badge/Langfuse-5.3-000000.svg?variant=secondary"></a>
</p>

## Context

Farmers, river-barge operators, and water managers in France need advance notice before river flows drop below drought thresholds or spike after heavy rain. Chat'eau brings 654 French river stations from CAMELS-FR and Hub'Eau into one Streamlit app where users can inspect 14-day probabilistic forecasts (`p10`, `p50`, `p90`), anomaly scores, and backtests against the GR6J-CemaNeige hydrological model.

A Mistral Large 4 copilot drafts day-by-day plans for two sectors: Irrigation (Farm), which checks live VigiEau drought restrictions to avoid extra water withdrawals, and Fluvial Transport (Barges), which schedules depth, bridge headroom, and route checks by vessel class. Every draft is written to ClickHouse with `status = 'draft'` and must be approved or rejected by a human reviewer before it counts as a final decision.

## How it works

```mermaid
flowchart LR
    Sources["CAMELS-FR, Hub'Eau, Open-Meteo, VigiEau"] --> Ingest[Ingest scripts]
    Ingest --> CH[(ClickHouse)]
    CH -->|"url() SQL call"| FastAPI["FastAPI + Timestral (CPU)"]
    FastAPI -->|"p10/p50/p90 & anomalies"| CH
    CH --> UI["Streamlit + PyDeck"]
    UI --> Copilot["Mistral Large 4 copilot"]
    Copilot -->|"Tool reads & draft plan"| CH
    Copilot --> LF["Langfuse traces & evals"]
```

1. The loaders in `ingest/` pull historical basins and flows from CAMELS-FR, daily flows from Hub'Eau (`QmnJ`), weather and NWP forecasts from Open-Meteo, and active drought decrees from VigiEau into ClickHouse.
2. ClickHouse SQL queries in `sql/forecast.sql` call `forecast_server/app.py` over `url()` to run Timestral zero-shot on CPU and store daily `p10`, `p50`, `p90` quantiles and anomaly scores.
3. Optional scripts in `model/` and `benchmark/` compute 14-day blended NWP outlooks (AROME, ARPEGE, ECMWF, GFS), 90-day ESP outlooks, Layer D storm increments, and GR6J-CemaNeige backtests.
4. Mistral Large 4 (`mistral-large-4-0`) reads the station's forecast, observations, anomalies, VigiEau rules, and Open-Meteo rain through server-pinned tools, then saves a structured plan with `submit_plan`.
5. Langfuse logs each prompt, tool call, SQL query, rule check, `mistral-small-latest` judge score, and the reviewer's final decision.

## Stack

| Layer | Technology | Role |
|---|---|---|
| UI and map | Streamlit 1.68, PyDeck, Altair | 654-station France map, drought bulletin, backtest charts, and review form |
| Flow forecasting | Timestral (`Timestral-28M` / `209M`), PyTorch (CPU), FastAPI, Uvicorn | Zero-shot quantile forecasts (`p10`/`p50`/`p90`) and anomaly scores via ClickHouse `url()` |
| Hydrology and outlooks | `scipy` (`GR6J-CemaNeige`, Layer D storm head), Open-Meteo NWP | 14-day NWP blend, 90-day ESP outlooks, and calibrated rainfall-runoff backtests |
| Copilot and validation | Mistral Large 4 (`mistral-large-4-0`), `mistral-small-latest`, `jsonschema` | Tool-calling plan drafts, schema checks, and judge scoring |
| Storage | ClickHouse (`clickhouse-connect`) | Observations, forecasts, anomalies, weather, restrictions, benchmarks, and decisions |
| Tracing and evals | Langfuse 5.3 | Traces model calls, tool calls, SQL queries, rule checks, and human decisions |
| Data sources | CAMELS-FR, Hub'Eau, Open-Meteo, VigiEau | Basin attributes, daily hydrometry, weather forecasts, and drought restrictions |

## Quickstart

Sample mode works with no ClickHouse or API keys, using local data in `streamlit_app/data/samples/`.

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py
```

Open `http://127.0.0.1:8501` and pick **Sample** or **ClickHouse** in the sidebar under **Data source**.

For ClickHouse mode and local Timestral inference:

1. Copy `.env.example` to `.env` and set `CLICKHOUSE_HOST`, `CLICKHOUSE_PASSWORD`, `MISTRAL_API_KEY`, and optionally `LANGFUSE_*` and `COPILOT_REVIEWER*`.
2. Install the root dependencies and start the FastAPI forecast server:

   ```sh
   uv pip install --python .venv/bin/python -r requirements.txt
   uvicorn forecast_server.app:app --host 0.0.0.0 --port 8000
   ```

Run the test suite:

```sh
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest tests
```

## Project layout

```text
streamlit_app/   Streamlit UI, France map, views, sample data, and Mistral copilot
forecast_server/ FastAPI service running Timestral CPU inference for ClickHouse url()
model/           Layer D storm head, evaluation scripts, and 14d/90d NWP/ESP outlooks
ingest/          Loaders for CAMELS-FR, Hub'Eau, Open-Meteo, NWP, and VigiEau
benchmark/       GR6J-CemaNeige rainfall-runoff benchmark (ported from INRAE airGR)
sql/             ClickHouse table schemas and Timestral SQL inference queries
tests/           Unit and Streamlit/map/copilot/fluvial tests
```

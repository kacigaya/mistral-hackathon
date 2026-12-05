<p align="center">
  <img src="streamlit_app/static/chateau-logo.png" alt="Chat'eau logo" width="120">
</p>

<h1 align="center">Chat'eau</h1>

<p align="center">
  <strong>River flow forecasting, drought bulletins, and human-reviewed water copilot for France.</strong>
  <br>
  <em>Built for the Mistral Hackathon across 654 French river stations — combining zero-shot Timestral forecasts, ClickHouse SQL inference, Mistral Large 4 tool orchestration, and Langfuse observability.</em>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit 1.68" src="https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="ClickHouse" src="https://img.shields.io/badge/ClickHouse-SQL%20%2B%20Storage-FFCC01?logo=clickhouse&logoColor=black">
  <img alt="Mistral Large 4" src="https://img.shields.io/badge/Mistral-Large%204%20%2B%20Timestral-FA520F">
  <img alt="Langfuse" src="https://img.shields.io/badge/Langfuse-Tracing%20%26%20Eval-000000">
</p>

## Context

Water managers, farmers, and barge operators in France need early visibility into low flows, drought restrictions, and storm peaks. **Chat'eau** turns raw hydrometric and weather streams into 14-day probabilistic river flow bulletins (`p10` / `p50` / `p90`), anomaly scores, and actionable plans:

- **Interactive France Map:** Explore 654 CAMELS-FR / Hub'Eau gauging stations with catchment metadata and low-flow (`Q20`) thresholds.
- **Probabilistic Forecasts & Backtesting:** Compare Timestral zero-shot forecasts (and a storm unit-hydrograph head) against observed flows and a ported **GR6J-CemaNeige** hydrological benchmark.
- **Dual-Sector AI Copilot:** Draft day-by-day plans for **Irrigation (Farm)** (avoiding extra withdrawals while respecting VigiEau drought rules) and **Fluvial Transport (Barges)** (flow-based draft, load, and route checks).
- **Human-in-the-Loop Approval:** Every copilot plan is stored as a `draft` in ClickHouse and requires explicit reviewer approval or rejection before taking effect.

## How it works

```mermaid
flowchart LR
    Sources["CAMELS-FR · Hub'Eau · Open-Meteo · VigiEau"] --> Ingest[Python Ingest]
    Ingest --> CH[(ClickHouse)]
    CH -->|"url() SQL call"| FastAPI["FastAPI + Timestral (CPU)"]
    FastAPI -->|"p10/p50/p90 & anomalies"| CH
    CH --> UI["Streamlit + PyDeck UI"]
    UI --> Copilot["Mistral Large 4 Copilot"]
    Copilot -->|"Tools & draft plan"| CH
    Copilot --> LF["Langfuse Traces & Evals"]
```

1. **Ingestion** scripts load historical river flows (CAMELS-FR), recent daily flows (Hub'Eau), weather & NWP forecasts (Open-Meteo), and active drought decrees (VigiEau) into ClickHouse.
2. **Forecasting** runs Timestral zero-shot on CPU behind a FastAPI server, invoked directly from ClickHouse SQL via `url()`, alongside optional NWP/ESP outlooks and GR6J-CemaNeige benchmarks.
3. **Orchestration** uses Mistral Large 4 (`mistral-large-4-0`) with narrow, server-scoped tools (`get_forecast`, `get_observations`, `get_anomaly_scores`, `get_water_restrictions`, `get_rain_forecast`, `submit_plan`) to produce structured day-by-day plans.
4. **Observability & Review** traces every LLM call, tool call, and SQL query in Langfuse (scored by rule checks and `mistral-small-latest`), while reviewers approve or reject drafts in the Streamlit UI.

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **UI & Map** | Streamlit `1.68`, PyDeck, Altair | France station map, drought bulletin, backtests, and human review UI |
| **Forecasting** | Timestral (`Timestral-28M` / `209M`), PyTorch (CPU), FastAPI, Uvicorn | Zero-shot quantile flow forecasts (`p10`/`p50`/`p90`) and anomaly scores via ClickHouse `url()` |
| **Hydrology & Outlooks** | `scipy` (`GR6J-CemaNeige` port, Layer D storm head), Open-Meteo NWP | 14-day NWP blend (AROME/ARPEGE/ECMWF/GFS), 90-day ESP outlooks, and benchmark comparison |
| **AI Copilot** | Mistral Large 4 (`mistral-large-4-0`), `mistral-small-latest`, `jsonschema` | Tool-calling plan generation, strict schema validation, and automated judge scoring |
| **Database** | ClickHouse (`clickhouse-connect`) | Stores observations, forecasts, anomalies, weather, restrictions, benchmarks, and agent decisions |
| **Observability** | Langfuse `5.3` | Traces prompts, tool calls, SQL queries, rule checks, judge scores, and human decisions |
| **Data Sources** | CAMELS-FR, Hub'Eau, Open-Meteo, VigiEau | French basin attributes, daily river flow (`QmnJ`), weather/NWP, and official drought restrictions |

## Quickstart

The app works **out of the box in Sample mode** (using local data in `streamlit_app/data/samples/`) with no ClickHouse or API keys required.

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py
```

Open `http://127.0.0.1:8501` and switch **Data source** in the sidebar between **Sample** and **ClickHouse**.

### Live mode & Forecast Server

1. Copy `.env.example` to `.env` and fill in your credentials (`CLICKHOUSE_HOST`, `CLICKHOUSE_PASSWORD`, `MISTRAL_API_KEY`, and optionally `LANGFUSE_*` and `COPILOT_REVIEWER*`).
2. To run Timestral inference and data ingestion locally, install the root dependencies:

   ```sh
   uv pip install --python .venv/bin/python -r requirements.txt
   uvicorn forecast_server.app:app --host 0.0.0.0 --port 8000
   ```

### Tests

```sh
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest tests
```

## Project Layout

```text
streamlit_app/   Streamlit UI, France map, views, sample data, and Mistral copilot
forecast_server/ FastAPI service running Timestral CPU inference for ClickHouse url()
model/           Layer D storm head, evaluation scripts, and 14d/90d NWP/ESP outlooks
ingest/          Loaders for CAMELS-FR, Hub'Eau, Open-Meteo, NWP, and VigiEau
benchmark/       GR6J-CemaNeige rainfall-runoff benchmark (ported from INRAE airGR)
sql/             ClickHouse table schemas and Timestral SQL inference queries
tests/           Unit and Streamlit/map/copilot/fluvial tests
```

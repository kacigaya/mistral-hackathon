<p align="center">
  


  <img src="streamlit_app/static/chateau-logo.png" alt="Chat'eau logo" width="120">
</p>

<h1 align="center">Chat'eau</h1>

<p align="center">
  <strong>River flow forecasting, drought bulletins, and human-reviewed water plans for France.</strong>
  <br>
  <em>Built for the Mistral Hackathon across 654 French gauging stations. Chat'eau pairs zero-shot Timestral forecasts called from ClickHouse SQL with a Mistral Large 4 copilot traced in Langfuse.</em>
</p>

<div align="center">
  
<img width="640" height="360" alt="7a4778be-e253-461a-b6b2-9ca8540c145a" src="https://github.com/user-attachments/assets/64fa74d2-68cd-4c19-b706-718451a1ed18" />

</div>

<p align="center">
  
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://shieldcn.dev/badge/Python-3.12-3776ab.svg?variant=secondary&amp;logo=python"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit 1.68" src="https://shieldcn.dev/badge/Streamlit-1.68-ff4b4b.svg?variant=secondary&amp;logo=streamlit"></a>
  <a href="https://clickhouse.com/docs"><img alt="ClickHouse" src="https://shieldcn.dev/badge/ClickHouse-Cloud-ffcc01.svg?variant=secondary&amp;logo=clickhouse"></a>
  <a href="https://docs.mistral.ai/models/mistral-large-4-0.md"><img alt="Mistral Large 4 and Timestral" src="https://shieldcn.dev/badge/Mistral-Large_4_%2B_Timestral-fa520f.svg?variant=secondary&amp;logo=mistralai"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://shieldcn.dev/badge/FastAPI-CPU_Inference-009688.svg?variant=secondary&amp;logo=fastapi"></a>
  <a href="https://langfuse.com/docs"><img alt="Langfuse 5.3" src="https://shieldcn.dev/badge/Langfuse-5.3-000000.svg?variant=secondary&amp;logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB2aWV3Qm94PSIwIDAgNTEyIDUxMiIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cGF0aCBkPSJNMjU0Ljc1IDMwMi4yNUwyODUuMjUgMzI2Ljc1QzI4NS4yNSAzMjYuNzUgMzA4LjU4NyAzMDkuNDE4IDMyNS43NSAzMDYuODc1QzM0My43NSAzMDQuMjA4IDM2Mi45NTQgMzE0LjI0NCAzODAuNzUgMzI2LjIwOEM0MDcuNjI5IDM0NC4yNzkgNDMwLjI1IDM2Ny4yMDggNDMwLjI1IDM2Ny4yMDhMNDU2Ljc1IDM0MS4yMDhDNDU2Ljc1IDM0MS4yMDggMzgzLjY4NiAyNjIuMDQ3IDMyNS43NSAyNjkuMjA4QzI4Ny43NSAyNzMuOTA1IDI1NC43NSAzMDIuMjUgMjU0Ljc1IDMwMi4yNVoiLz48cGF0aCBkPSJNODAuMjUgMTUxLjI4Nkw1NS4yNSAxNzguNzg2QzU1LjI1IDE3OC43ODYgMTI0LjkwMiAyNDMuNzg2IDE3OS43NSAyNDMuNzg2QzIwNC43NSAyNDMuNzg2IDIzOS40MTkgMjI0LjIwMSAyNjkuMjUgMTk4Ljc1N0MyODYuMjUgMTg0LjI1NyAzMDUuMjUgMTY3Ljc4NiAzMjQuMjUgMTY3Ljc4NkMzMzcuMDIxIDE2Ny43ODYgMzUzLjg2NiAxNzQuNTUxIDM2OS43NSAxOTIuMzE2QzM2OS43NSAxOTIuMzE2IDM4MC4wMDMgMTg2LjE2OCAzODYuMjUgMTgxLjc1QzM5MS43NCAxNzcuODY4IDM5OS44OTYgMTcxLjI1IDM5OS44OTYgMTcxLjI1QzM3Ny4wNDcgMTQ2Ljg2NCAzNDMuOTk4IDEyOS4wMzggMzI0LjI1IDEzMC43ODZDMjkyLjI1IDEzMC43OSAyNjkuMjUgMTUwLjcxMSAyNDAuNzUgMTczLjc1QzIxMi4yNSAxOTYuNzg5IDIwMC4yNSAyMDYuMjg2IDE3OS43NSAyMDYuMjg2QzE0NS4yNSAyMDYuMjg2IDgwLjI1IDE1MS4yODYgODAuMjUgMTUxLjI4NloiLz48cGF0aCBkPSJNODAuMjUgMzYwLjc1TDU1LjI1IDMzMy4yNUM1NS4yNSAzMzMuMjUgMTI0LjkwMiAyNjguMjUgMTc5Ljc1IDI2OC4yNUMyMDQuNzUgMjY4LjI1IDIzOS40MTkgMjg3LjgzNSAyNjkuMjUgMzEzLjI3OUMyODYuMjUgMzI3Ljc3OSAzMDUuMjUgMzQ0LjI1IDMyNC4yNSAzNDQuMjVDMzM3LjA4MyAzNDQuMjUgMzUzLjc5OSAzMzcuMjA3IDM2OS43NSAzMTkuMjVDMzY5Ljc1IDMxOS4yNSAzNzkuMzM5IDMyNS4xNjEgMzg1LjI1IDMyOS4yNUMzOTEuMzI4IDMzMy40NTUgNDAwLjI1IDM0MC40MDcgNDAwLjI1IDM0MC40MDdDMzc3LjM5IDM2NC45ODcgMzQ0LjEgMzgzLjAwNyAzMjQuMjUgMzgxLjI1QzI5Mi4yNSAzODEuMjQ2IDI3My4yNSAzNjQuMjg5IDI0NC43NSAzNDEuMjVDMjE2LjI1IDMxOC4yMTEgMjAwLjI1IDMwNS43NSAxNzkuNzUgMzA1Ljc1QzE0NS4yNSAzMDUuNzUgODAuMjUgMzYwLjc1IDgwLjI1IDM2MC43NVoiLz48cGF0aCBkPSJNNDA2LjI1IDIxMy4yNUMzOTkuNzQ1IDIxNy43NDYgMzg5LjI1IDIyNC4yNSAzODkuMjUgMjI0LjI1QzM4OS4yNSAyMjQuMjUgMzk1LjI1IDIzNy4yNSAzOTUuMjUgMjU0Ljc1QzM5NS4yNSAyNzIuMjUgMzg5Ljc1IDI4Ny4yNSAzODkuNzUgMjg3LjI1QzM4OS43NSAyODcuMjUgMzk5LjE3MiAyOTMuMTM1IDQwNS4yNSAyOTcuMjVDNDExLjU2NCAzMDEuNTI1IDQyMS4yNSAzMDguNzUgNDIxLjI1IDMwOC43NUM0MjEuMjUgMzA4Ljc1IDQzMi43NSAyODQuNzUgNDMyLjc1IDI1NC43NUM0MzIuNzUgMjI0Ljc1IDQyMS4yNSAyMDIuMjUgNDIxLjI1IDIwMi4yNUM0MjEuMjUgMjAyLjI1IDQxMi4yMjYgMjA5LjEyIDQwNi4yNSAyMTMuMjVaIi8%2BPHBhdGggZD0iTTI1Ni4yNSAyMDkuMjVMMjg1LjI1IDE4NS4yNUMyODUuMjUgMTg1LjI1IDMwOC41ODcgMjAyLjA0IDMyNS43NSAyMDQuNTgzQzM0My43NSAyMDcuMjUgMzYyLjk1NCAxOTcuMjE0IDM4MC43NSAxODUuMjVDNDA3LjYyOSAxNjcuMTc5IDQzMC4yNSAxNDQuMjUgNDMwLjI1IDE0NC4yNUw0NTYuNzUgMTcwLjI1QzQ1Ni43NSAxNzAuMjUgMzgzLjY4NiAyNDkuNDExIDMyNS43NSAyNDIuMjVDMjg3Ljc1IDIzNy41NTMgMjU2LjI1IDIwOS4yNSAyNTYuMjUgMjA5LjI1WiIvPjxwYXRoIGQ9Ik0xODYuMjU1IDEzMC4yNUMyMjMuNzU1IDEzMC4yNSAyNTUuMjUgMTYyLjI1IDI1NS4yNSAxNjIuMjVDMjU1LjI1IDE2Mi4yNSAyNDYuNDg3IDE2OS4xNTUgMjQwLjc1IDE3My43NUMyMzQuNzc1IDE3OC41MzYgMjI1LjI1IDE4Ni4yNSAyMjUuMjUgMTg2LjI1QzIyNS4yNSAxODYuMjUgMjA4Ljc1NSAxNjguNzUgMTg2LjI1NSAxNjguNzVDMTc3LjAyOCAxNjguNzUgMTY1LjAzOSAxNzQuMjkyIDE1Mi4yNTUgMTg1LjI1QzE0Mi4zOTEgMTkzLjcwNSAxMzIuMTI5IDIwNC4yMTYgMTI1LjI1NSAyMTcuMjVDMTE5LjMxIDIyOC41MiAxMTYuMDY4IDI0MS44MDIgMTE1Ljc1NSAyNTUuNzVDMTE1LjM2MSAyNzMuMjY5IDEyMS41NzEgMjkxLjYzNCAxMzEuNzU1IDMwNi4yNUMxMzguNTggMzE2LjA0NiAxNDYuNzI2IDMyMy40MTggMTU1LjI1NSAzMjkuNzVDMTY2LjMyMyAzMzcuOTY4IDE3Ny44NjUgMzQzLjc1IDE4Ni4yNTUgMzQzLjc1QzE5NS4yMTcgMzQzLjc1IDIwMy4yNzQgMzQwLjYzNSAyMDkuMjU1IDMzNy43NUMyMTguNzU1IDMzMi4yNSAyMjYuMjUgMzI1Ljc1IDIyNi4yNSAzMjUuNzVMMjU1Ljc1IDM1MC4yNUMyNTUuNzUgMzUwLjI1IDI0My43NSAzNjIuMjUgMjI3LjI1NSAzNzEuMjVDMjE2LjU5NSAzNzYuNTA3IDIwMi44OTUgMzgxLjc1IDE4Ni4yNTUgMzgxLjc1QzE2OS42MjYgMzgxLjc1IDE1MC4zMTUgMzcyLjkxNSAxMzIuMjU1IDM1OS4yNUMxMjAuNTc5IDM1MC40MTYgMTA5LjEzNSAzMzkuOTQ4IDEwMC4yNTUgMzI3LjI1Qzg1LjcwMDUgMzA2LjQzOCA3OC4yMDA0IDI4MS4xMTggNzguMjUwMiAyNTUuNzVDNzguMzAwOCAyMzAuMDY1IDg2LjU4MjMgMjA0LjYyNSAxMDEuMjU1IDE4My43NUMxMjQuMjU1IDE1My43NSAxNTguMjczIDEzMC4yNSAxODYuMjU1IDEzMC4yNVoiLz48L3N2Zz4%3D"></a>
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
2. ClickHouse SQL queries in `sql/forecast.sql` call `forecast_server/app.py` over `url()` to run Timestral-28M zero-shot on CPU and store daily `p10`, `p50`, `p90` quantiles and anomaly scores.
3. Optional scripts in `model/` and `benchmark/` compute 14-day blended NWP outlooks (AROME, ARPEGE, ECMWF, GFS), 90-day ESP outlooks, Layer D storm increments, and GR6J-CemaNeige backtests.
4. Mistral Large 4 (`mistral-large-4-0`) plans and delegates to Data, Forecast & Anomaly, Critic, and Drafter agents. It then checks the result and submits it for human review with `submit_plan`.
5. Langfuse logs each prompt, tool call, SQL query, rule check, `mistral-small-latest` judge score, and the reviewer's final decision.

## Stack

| Layer | Technology | Role |
|---|---|---|
| UI and map | Streamlit 1.68, PyDeck, Altair | 654-station France map, drought bulletin, backtest charts, and review form |
| Flow forecasting | Timestral-28M, PyTorch (CPU), FastAPI, Uvicorn | Zero-shot quantile forecasts (`p10`/`p50`/`p90`) and anomaly scores via ClickHouse `url()` |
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

Open `http://127.0.0.1:8501` and pick **Replay**, **Sample**, or **ClickHouse** under **Data source**. Replay opens a captured run with its traces and backtest evidence. See [the five-minute demo](PLAN.md).

For ClickHouse mode and local Timestral inference:

1. Copy `.env.example` to `.env` and set `CLICKHOUSE_HOST`, `CLICKHOUSE_PASSWORD`, `MISTRAL_API_KEY`, and optionally `LANGFUSE_*` and `COPILOT_REVIEWER*`.
2. Install the root dependencies and start the FastAPI forecast server:

   ```sh
   uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/hf download mistralai/Timestral-28M config.json model.safetensors --local-dir models/Timestral-28M
   .venv/bin/uvicorn forecast_server.app:app --env-file .env --host 127.0.0.1 --port 8000
   ```

3. Follow the [ClickHouse and tunnel setup](AGENTS.md#timestral-28m-and-clickhouse). Install SciPy with `uv pip install --python .venv/bin/python scipy` to use the optional Chat'eau storm forecast, GR6J benchmark, or outlook scripts.

Run the test suite:

```sh
uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest tests -v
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

## License

The code is available under the [MIT License](LICENSE), with these exceptions:

- `benchmark/gr6j_cemaneige.py` and `benchmark/gradt_valery2010.csv` are ported from [INRAE airGR](https://cran.r-project.org/package=airGR) 1.7.9. They are available under [GPL-2](benchmark/LICENSE-GPL-2.0.txt) only.
- `benchmark/run.py`, `forecast_server/app.py`, `model/features.py`, and `model/outlook.py` import the airGR port. If you redistribute them together with the port, follow the GPL-2 terms for the combined work.
- The fonts in `streamlit_app/static/fonts/` and each skill in `.agents/skills/` with a `LICENSE` file keep their own licenses.

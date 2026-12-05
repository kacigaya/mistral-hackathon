# Working agreement

## Conventional Commits

Use `type(scope): summary` for commits and PR titles. The scope is optional. Start the summary with a verb.

- `feat` adds a feature.
- `fix` fixes a bug.
- `docs`, `refactor`, `perf`, `test`, `build`, `ci`, and `chore` describe other changes.

Examples: `feat(search): add result filters` and `docs: explain local setup`.

For breaking changes, add `!` before the colon or add a `BREAKING CHANGE:` footer. Explain what callers need to change.

## Pull requests

1. Create a branch from `main` for each change. Tell the group before you edit a shared area.
2. Review the diff against `main`. Check whether the branch already has a PR.
3. Use the [PR template](.github/pull_request_template.md) skill. In Summary, state the problem and how the change solves it. In Changes, list the main edits.
4. In Checks, give each check its own bullet. Include the command or test, its result, and the count when available. List any check you skipped and why. Remove Screenshots when there are no screenshots.
5. Check the title, description, and attachments for secrets and private details. Apply any matching labels that already exist.
6. Ask one of the other three contributors for review. Resolve review feedback and wait for required checks before merging.
7. Merge into `main` only through a pull request using **Squash and merge**. Use the Conventional Commit PR title for the squash commit.

## Project requirements

See [PLAN.md](PLAN.md) for the demo scope, team roles, and data sources.

- Use Timestral for every forecast and anomaly score. Invoke the model from ClickHouse SQL and run inference zero-shot. Include lower and upper prediction bounds for each forecast step. Support CPU-only inference. Download Timestral-28M at setup. [Timestral](https://github.com/mistralai/timestral)
- Use Mistral Large 4 as the orchestrating agent. It plans, delegates, and makes decisions with a 1M-token context window. Sub-agents can use smaller Mistral models. [Mistral Large 4](https://docs.mistral.ai/models/mistral-large-4-0.md)
- Store source data, forecasts, and agent outputs in ClickHouse. Run forecasting from ClickHouse SQL. [ClickHouse](https://clickhouse.com/docs)
- Use Langfuse to trace every prompt, tool call, and SQL query. Record evaluation scores in Langfuse. [Langfuse](https://langfuse.com/docs)

## Project skills

Read the skill for the tool you are changing.

- [Streamlit](.agents/skills/developing-with-streamlit/SKILL.md) for the demo UI, state, and caching.
- [ClickHouse](.agents/skills/clickhouse-best-practices/SKILL.md) for schema design, queries, and ingestion. Use the [url() table function docs](https://clickhouse.com/docs/reference/functions/table-functions/url) for the Timestral SQL integration.
- [Mistral API](.agents/skills/mistral-api/SKILL.md) for Large 4 orchestration, tool calls, and Rule 5.
- [Langfuse](.agents/skills/langfuse/SKILL.md) for tracing and evaluation.

## Streamlit demo

Run these commands from the repository root. Verified with Python 3.12.3, uv, and Streamlit 1.68.0.

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py
.venv/bin/python -m unittest discover -s tests -v
```

`tests/test_france_map.py` uses pytest-style tests, and `unittest` does not collect them. To run every test, install the forecast server requirements and pytest in the virtual environment:

```sh
uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest tests -v
```

The app listens on `127.0.0.1:8501` by default. Stop the app before using the same terminal for tests, or use a second terminal.
Use **Theme** in the top-right menu to choose **System**, **Light**, or **Dark**.
Use **Data source** in the sidebar to choose **Sample** or **ClickHouse**. Both sources use the France map, Bulletin, and Backtest. ClickHouse shows the stored Timestral backtest when the `benchmarks` table is absent. The sample in `streamlit_app/data/samples/river.json` contains fictional observations, forecasts, and plans. It requires no Mistral or ClickHouse connection. Sample review decisions last for the current session.

### Copilot

Select **ClickHouse** to use stored forecasts and drafts. Set `CLICKHOUSE_HOST` and `CLICKHOUSE_PASSWORD` in `.env`. Add `MISTRAL_API_KEY` to generate new drafts. Reviewers can load and decide on saved drafts without a Mistral key. The ClickHouse map shows stations from `streamlit_app/data/geo/france_stations.csv` with a stored forecast. `COPILOT_STATION_ID` sets the default station when it is available. Code is in `streamlit_app/copilot/`.

1. Select **ClickHouse** and open a station. The incident control launches the selected copilot when an upcoming lower forecast bound crosses the station Q20. When no bound crosses Q20, use the simulated low-flow drill.
2. Mistral Large 4 (`mistral-large-4-0`) plans the run. The Data Agent reads station context and external evidence. The Forecast & Anomaly Agent reads ClickHouse. The Critic identifies risks before the Drafter proposes daily actions. Mistral Large 4 checks the proposal and submits the final draft.
3. The app saves the result in `agent_outputs` with `kind = 'plan'` and `status = 'draft'`. The daily tables show the median and low-to-high bounds using stored forecast rows.
4. Open **Orchestrator plan and agent handoffs** to see each step. The app shows the run time through evaluation, the token counts, and estimated USD cost at standard uncached Mistral API rates. Open the Langfuse trace to inspect generations, tools, SQL, scores and review. Langfuse credentials control whether trace links are available.
5. For **Human review**, load the newest pending draft for the selected station and vessel, where applicable. Enter the configured reviewer name and passcode to approve or reject it. The app records a separate decision row. The first decision is final.
6. Select **Replay** for the captured ClickHouse and Langfuse irrigation run. Replay uses a local JSON file and needs no service credentials. Select **Sample** to demonstrate a fictional review that lasts for the current session.

Limits: the reviewer check is a shared passcode, not per-user authentication. Use Streamlit OIDC login if the app becomes public. A lock stops duplicate decisions inside one app process only. With several app processes, two decisions can still race; the app then shows the earliest row. The rain tool covers the Timestral forecast window. For a past window it returns observed rain from the Open-Meteo archive, not the forecast that was available then. VigiEau returns only today's restrictions, even for a past window.

### Fluvial transport

Open a station on the France map. Select **Fluvial Transport (Barges)** and a vessel class. In ClickHouse mode, **Draft a transport plan** reads up to 14 days of the station's latest stored Timestral forecast. Mistral Large 4 submits the summary, daily checks, and reasons. The app validates the dates, saves the plan as a draft in `agent_outputs`, and traces the run in Langfuse when configured. Sample mode uses the fictional forecast.

Transport drafts use low reasoning effort with Mistral Large 4. The app retries a Mistral HTTP 520 response once before saving a draft. Vessel draft and load values are flow-based estimates. Route checks require measured channel depth, bridge headroom, and current navigation notices.

### Timestral-28M and ClickHouse

Run these commands from the repository root. The verified runtime is Python 3.12.3 with uv, CPU PyTorch, and ClickHouse Cloud 26.6.

```sh
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download mistralai/Timestral-28M config.json model.safetensors --local-dir models/Timestral-28M
.venv/bin/uvicorn forecast_server.app:app --env-file .env --host 127.0.0.1 --port 8000
```

Set `TIMESTRAL_MODEL=models/Timestral-28M` in `.env`. The 28M weights file uses about 107 MiB. Keep a nonempty `FORECAST_TOKEN` in `.env`. Start an HTTPS tunnel to the forecast server from another terminal.

```sh
cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate
```

Set `FORECAST_TUNNEL` to the tunnel hostname in `.env` and start Streamlit. The quick tunnel hostname changes when the tunnel restarts. Use `sql/schema.sql` to prepare a new database. For an existing database, apply the provenance ALTER statements before enabling the new app. Legacy anomaly rows keep unknown provenance and stay out of current-run views. Create a fresh weather table if you need to retain several issue dates per target day. Previously replaced weather snapshots cannot be recovered. Populate `stations` and `observations` with public gauge data before you run inference. Run the parameterized statements in `sql/forecast.sql` with the station, issue date, horizon, anomaly window, tunnel host, and token. Set the SQL model parameter to `timestral` for direct Timestral-28M inference. The replay was captured in the separate `chateau_demo_28m` ClickHouse database with the public station `A105003001`.

ClickHouse uses its HTTP `url()` table function to call the Python server. The server reads observations from ClickHouse, runs Timestral on CPU, and returns JSONEachRow. ClickHouse inserts the results into `forecasts` and `anomaly_scores`. This setup needs no executable UDF. The SQL uses a bound token parameter so the statement can be shown without exposing the secret.

For historical evaluation, use flow history through the issue date and compare the predictions against later observations. In the default forecast mode, the server can use weather forecasts issued by the cutoff. The explicit `weather=observed` option diagnoses perfect-weather scenarios. It is excluded from the app’s held-out metrics. Report the context cutoff when you show the backtest. The anomaly endpoint can use observed weather to score past flow given the rain that actually fell.

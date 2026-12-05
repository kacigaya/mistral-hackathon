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

- Use Timestral for every forecast and anomaly score. Invoke the model from ClickHouse SQL and run inference zero-shot. Include lower and upper prediction bounds for each forecast step. Support CPU-only inference and download the 837 MB Timestral-209M weights early in setup. [Timestral](https://github.com/mistralai/timestral)
- Use Mistral Large 4 as the orchestrating agent. It plans, delegates, and makes decisions with a 1M-token context window. Sub-agents can use smaller Mistral models. [Mistral Large 4](https://docs.mistral.ai/models/mistral-large-4-0.md)
- Store source data, forecasts, and agent outputs in ClickHouse. Run forecasting from ClickHouse SQL. [ClickHouse](https://clickhouse.com/docs)
- Use Langfuse to trace every prompt, tool call, and SQL query. Record evaluation scores in Langfuse. [Langfuse](https://langfuse.com/docs)

## Project skills

Read the skill for the tool you are changing.

- [Streamlit](.agents/skills/developing-with-streamlit/SKILL.md) for the demo UI, state, and caching.
- [ClickHouse](.agents/skills/clickhouse-best-practices/SKILL.md) for schema design, queries, and ingestion. Use the [UDF docs](https://clickhouse.com/docs/reference/functions/regular-functions/udf) for the Timestral SQL integration.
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

`tests/test_france_map.py` uses pytest-style tests, and `unittest` does not collect them. To run every test, install pytest in the virtual environment and run it:

```sh
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest tests
```

The app listens on `127.0.0.1:8501` by default. Stop the app before using the same terminal for tests, or use a second terminal.
Use **Theme** in the top-right menu to choose **System**, **Light**, or **Dark**.
The sample in `streamlit_app/data/samples/river.json` contains fictional flow observations, forecasts, and a prepared draft. It runs offline. The draft stays pending for the session.

### Copilot

The copilot runs live when `.env` sets `MISTRAL_API_KEY`, `CLICKHOUSE_HOST`, and `CLICKHOUSE_PASSWORD`. Otherwise the app shows the offline sample draft. The copilot uses the station picked on the Map tab. `COPILOT_STATION_ID` sets the default station. The app accepts only station codes from `streamlit_app/data/geo/france_stations.csv`. Code is in `streamlit_app/copilot/`.

1. Mistral Large 4 (`mistral-large-4-0`) calls narrow tools: Timestral forecasts, observations, and anomaly scores from ClickHouse, VigiEau restrictions, and the Open-Meteo rain forecast. The station is fixed by the server, not by the model.
2. The model must finish with `submit_plan`. The app adds its own data gap for each failed tool and for a skipped VigiEau check. The `rule_checked_restrictions` score shows whether VigiEau was read. The run stops after 8 rounds.
3. The app stores the draft in `agent_outputs` with `kind = 'plan'` and `status = 'draft'`.
4. Langfuse records each model call, tool call, and SQL query in one trace. It also records rule checks, a `mistral-small-latest` judge score, and the reviewer decision. Tracing is off when `LANGFUSE_PUBLIC_KEY` is empty.
5. Rule 5 is in code only, not in the UI. `agent.review()` lets only the person named in `COPILOT_REVIEWER`, with the passcode in `COPILOT_REVIEWER_PASSCODE`, approve or reject a draft. It writes a `kind = 'decision'` row. The first decision is final.
6. The app shows each draft as a day-by-day table with the day name, the action, a plain-language reason, rain, and the likely river flow range. It also shows a river flow chart and a rain chart. The numbers come from the tools, not from the model's text.

Limits: the reviewer check is a shared passcode, not per-user authentication. Use Streamlit OIDC login if the app becomes public. A lock stops duplicate decisions inside one app process only. With several app processes, two decisions can still race; the app then shows the earliest row. The rain tool covers the Timestral forecast window. For a past window it returns observed rain from the Open-Meteo archive, not the forecast that was available then. VigiEau returns only today's restrictions, even for a past window.

### Fluvial transport

Open a station on the France map. Select **Fluvial Transport (Barges)** and a vessel class. With the same live settings as the water-saving copilot, **Draft a transport plan** reads up to 14 days of the station's latest stored Timestral forecast from ClickHouse. Mistral Large 4 submits the summary, daily checks, and reasons. The app validates the dates, saves the plan as a draft in `agent_outputs`, and traces the run in Langfuse when configured. Without live settings, the app shows the fictional sample. If a live station has no stored forecast, the draft fails with a message.

Transport drafts use low reasoning effort with Mistral Large 4. The app retries a Mistral HTTP 520 response once before saving a draft. Vessel draft and load values are flow-based estimates. Route checks require measured channel depth, bridge headroom, and current navigation notices.

# Hackathon plan

## Demo

Use L’Ill at Altkirch to show how a low-flow incident changes a farm irrigation or barge transport plan. The offline replay uses public gauge observations and recorded agent output. Run the same workflow in ClickHouse mode when the services are available.

| Time | Demo step | What to show |
| --- | --- | --- |
| 0:00–0:45 | 1. Trigger | Open the station and launch the copilot from the incident control. If no forecast step crosses Q20, use the simulated low-flow drill. |
| 0:45–1:30 | 2. Delegate | Show the Mistral Large 4 execution plan and the Data, Forecast & Anomaly, Critic, and Drafter handoffs. Explain which decision needs a human. |
| 1:30–2:30 | 3. Forecast | Open SQL and forecast evidence. Show the ClickHouse `INSERT … FROM url()`, a Timestral-28M row, and the backtest with MAE and interval coverage. |
| 2:30–3:45 | 4. Prescribe | Show the daily action, expected flow, and low and high bounds. Ask the designated reviewer for a decision on the live draft. |
| 3:45–5:00 | 5. Inspect | Open the Langfuse trace and show the agent spans, evaluations, latency, tokens, and estimated cost. |

Keep a completed run open before the demo. Select **Replay** if the live services are slow. The saved backtest predicts November 21–December 4, 2026 using only flow through November 20. ClickHouse computed a mean absolute error of 1.18 m³/s and 71% coverage over 14 days. The fictional Sample remains available to demonstrate a review without credentials.

## Judging evidence

| Criterion | Evidence |
| --- | --- |
| Multi-agent design (25 points) | A structured plan, four role-specific handoffs, a critic before the draft, and the orchestrator’s final decision. |
| Observability and evaluation (20 points) | A trace link, nested tool and SQL spans, rule and judge scores, token usage, run time, and cost. |
| Forecasting and ClickHouse | Zero-shot Timestral-28M from ClickHouse SQL, daily p10/p50/p90, scored anomalies, and a held-out forecast window. |
| Decision and human control | An incident launches a sector-specific draft. Only the designated reviewer can save a live approval or rejection. |
| Demo readiness | A five-minute flow, an offline replay, and a fictional sample. |

## Four roles

1. **Data.** Load public station observations into ClickHouse and check the source dates.
2. **Forecasting.** Download Timestral-28M and verify zero-shot CPU inference from ClickHouse SQL. Run a historical forecast before the evaluation window. Report MAE and the share of observations within p10–p90.
3. **Copilot.** Run each role and record the results in Langfuse. Ask the designated teammate to review the saved draft.
4. **Demo.** Verify ClickHouse and replay modes. Rehearse the five-minute sequence.

## Data and references

- [CAMELS-FR dataset](https://doi.org/10.57745/WH7FJR) and [paper](https://essd.copernicus.org/articles/17/1461/2025/)
- Hub'Eau daily river flow ([docs](https://hubeau.eaufrance.fr/page/api-hydrometrie), [API](https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab))
- Open-Meteo weather ([historical](https://archive-api.open-meteo.com/v1/archive), [forecast](https://api.open-meteo.com/v1/forecast))
- VigiEau drought restrictions ([site](https://vigieau.gouv.fr), [API](https://api.vigieau.gouv.fr/api/zones))
- Full benchmark references for later ([NOAA GEFS Reforecast](https://registry.opendata.aws/noaa-gefs-reforecast/), [INRAE airGR](https://cloud.r-project.org/src/contrib/airGR_1.7.9.tar.gz))

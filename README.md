# forecast-bot

> **Here from the Sentry Agent Tracing Challenge?** This branch, `sentry-tracing`, is the entry.
>
> | To see | Open |
> | --- | --- |
> | How the agent is traced | [`agent_tracing.py`](metaculus_bot/agent_tracing.py) |
> | The date check | `flag_unreached_period` in [`tools.py`](metaculus_bot/research/agentic/tools.py) |
> | The check and the Sentry search, to copy | [`examples/lookup_check.py`](examples/lookup_check.py) |
> | The 45-run test | [plan and results](docs/source_check_test_6.md) |
> | The ten filmed runs | [plan and results](docs/filmed_runs.md), [films](https://github.com/vuduchile21/forecast-bot/tree/films) |
> | Everything added | [compare with main](https://github.com/vuduchile21/forecast-bot/compare/main...sentry-tracing) |
>
> To run a traced practice question, run `uv sync`, serve any OpenAI-compatible model locally (the workflow uses gpt-oss-20b on llama.cpp),
> set the variables in the "Forecast one practice question" step of
> [`practice-trace.yml`](.github/workflows/practice-trace.yml), with your own `SENTRY_DSN`, then run
> `uv run python -m scripts.practice_run --question crossref`. Practice runs never publish a forecast.

A Metaculus forecasting bot for the FutureEval bot tournaments: the seasonal tournament and MiniBench. It runs unattended on GitHub Actions, with no human in the loop. It posts one forecast per question, each with a comment that explains the bot's reasoning.

## Credit

This repository is a fork of **nostreambot** (MIT), https://github.com/No-Stream/nostreambot-metaculus-bot, which itself was forked from Metaculus's starter template and the forecasting-tools framework. The research pipeline, forecasting prompts, numeric pipeline and most of the infrastructure come from upstream. The upstream design log (`.backlog/`), docs (`docs/`) and planning notes (`scratch_docs_and_planning/`) are kept as they were for reference, so they describe upstream's history, not this fork's configuration.

## What this fork changes

- **Budget.** It runs on Metaculus-donated credits only. A cost governor sets a per-question allowance from the key's remaining balance and picks one of five tiers. Every tier above the floor keeps a cheap agentic research loop. A startup probe checks that each configured model is actually served. The bot refuses to start if a personal (non-donated) API key is present.
- **Never skip.** Every question gets a forecast and a comment:
  - forecasts are validated and repaired before publish;
  - there is a cheap floor forecast when credits or time run short;
  - failed comments go to a retry queue;
  - alerts are opened as GitHub issues.
- **Scheduler.** A self-chaining forecast loop runs on GitHub Actions and polls about every 9 minutes, with a cron backup. Each question is open for 3 hours.
- **Resolution-criteria checker.** It checks units and scale, timezones, threshold inclusivity, bounds, and the convention that an event has not happened yet unless stated.
- **Research additions.**
  - live quotes and data age for price, FX and yield series;
  - API fallbacks for blocked resolution sources (BLS, IMF, yfinance);
  - NOAA NWS/GEFS and ECMWF open-data ensemble weather evidence;
  - Congress.gov and Federal Register sources for US politics and legal questions;
  - a tracker-threshold rule: fetch the latest value and its date, and treat the current value as the status quo.
- **Numeric forecasts.** Per-tournament width and tail floors, validated on resolved seasonal questions. A tail-consistency repair runs before publish.
- **Quant module and shadow arms.** A statistical forecaster for price, rate and count series, plus alternative configurations: a critic loop and multiple-choice log pooling. They run in shadow mode only: computed, scored after resolution, never posted. One moves into production only if it beats the live configuration on resolved questions.
- **Privacy.** No forecast value or reasoning for an open question is written to public logs, commits or artifacts. The bot's private state is kept in an encrypted Actions cache.

## Running

You need Python 3.12+ and uv.

```bash
uv sync --dev
make test        # offline test suite, no credentials needed
```

**Production.** Production runs from `.github/workflows/forecast-loop.yml`. Its credentials are repository secrets, and its switches are repository variables (`FORECAST_LOOP_ENABLED`, `SEASONAL_ENABLED`, `MINIBENCH_ENABLED`, and others). Nothing forecasts until `FORECAST_LOOP_ENABLED` is set to `true`.

**Backtest.** `.github/workflows/g2-backtest.yml` scores the quant module on resolved questions, using only data available before each question opened.

## License

MIT. See `LICENSE`. Upstream copyright is retained.

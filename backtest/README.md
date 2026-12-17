# G2 backtest harness (M2 quant module)

Gate G2 from `02_locked_plan.md`: replay the quant module on resolved MiniBench and Fall-2026 seasonal
series questions, using only data available before each question opened, and score it against the
bots' baseline. The math is `quant/core.py`, untouched. The spec is `03b_quant_spec.md` sections 1-3
and 6, and the baseline follows chair decision 8.

## Layout

| file | what it does |
|---|---|
| `pull_questions.py` | Pulls resolved questions from `/api/posts/` (tournaments filter, `statuses=resolved`, `with_cp=true`), with paging, 1 req/s, retry on 429 (honours Retry-After) and a JSON cache |
| `classifier.py` | Standalone copy of the M2 classifier rules (03b section 1), without the LLM fallback |
| `sources.py` | Registry fetchers (03b section 2), an `available_at` rule per source, and `GuardedFetcher`, the only path from data to a model |
| `leakguard.py` | `LeakGuard` (drops points, or raises in strict mode) and the independent `assert_clean` |
| `models.py` | Picks the series, transform, horizon and windows, then calls core. Also the posted object and the 03b backstops (units, more than 10% of mass past a closed bound, already published) |
| `scoring.py` | nostream's platform log scores, copied (tested against nostream itself); randomized PIT; coverage; bootstrap; the pass rule |
| `run_g2.py` | Per-question replay, per-class summary, G2a, and the report (`out/g2_report.md`, `out/g2_results.json`) |
| `synthetic.py` | Known t(3) random walks and synthetic resolved questions, for the metric test-of-the-test |
| `workflow/g2-backtest.yml` | GitHub Actions workflow, `workflow_dispatch` only; copy it to `.github/workflows/` |

## Run

Offline tests (no network, about 30 s):

    python -m pytest -q backtest/tests

In GitHub Actions (the normal path, because the sandbox can't reach the hosts):

1. Copy `backtest/` to the repo root and the workflow to `.github/workflows/g2-backtest.yml`.
2. Put the core at `metaculus_bot/quant/core.py`, or set `QUANT_CORE_PATH`.
3. Secrets: `METACULUS_TOKEN` (required) and `FRED_API_KEY` (optional; used only as the UST fallback).
4. Actions → "G2 backtest (quant module)" → Run workflow. The report goes to the job summary and to the `g2-report` artifact.

Locally, with network access:

    METACULUS_TOKEN=... python -m backtest.pull_questions                 # -> backtest/cache/questions.json
    python -m backtest.run_g2 --questions backtest/cache/questions.json    # -> backtest/out/
    # options: --slugs a,b  --g2a-n 500  --no-g2a  --offline (cache only)  --strict-leak (audit mode)

Default slugs: `minibench-YYYY-MM-DD` every 14 days from 2026-11-30 back to 2026-06-01, each ±1 day, plus
`fall-futureeval-2026`. Each slug is probed with `/api/projects/tournaments/<slug>/`, and a 404 is skipped.
The slug format is UNVERIFIED (03b). The pull logs which slugs it found.

Cold-cache cost: Launch Library 2 allows about 15 requests per hour without a key, so it is paced at 245 s per
request (about 3 calls per year of launches). The first run can spend up to about an hour on launches.
`actions/cache` keeps `backtest/cache` between runs.

## What mirrors nostream, and what is UNVERIFIED

These are read from nostream's code (`performance_analysis/collector.py`, `scripts/probe_slugs.py`,
`scripts/supply_probe_platforms.py`):

- The posts call and its params, the token header, paging (stops on an empty page or a null `next`), group-post unwrapping, and the skip rules (`[PRACTICE]`, `date`, `multi_resolution`, annulled/ambiguous).
- The question fields: scaling, bounds, `open_time`, `resolution`, and the score formulas (`scoring_common`).
- `aggregations.recency_weighted.latest.forecast_values` and `...score_data.disagreement_forecasts.forecasts[]` (`author_username`, `values`). These key names appear in nostream's recorded Mantic payloads, and the extraction is tested on one of those payloads.

UNVERIFIED (marked in code comments):

- The MiniBench slug format.
- Whether `latest` is populated for resolved MiniBench questions on metaculus.com, and whether it is the CP at close. The pull flags `start_time > close`.
- Binary aggregates as `[p_no, p_yes]`.
- Whether `disagreement_forecasts` exists on metaculus.com.
- The `metac-` prefix for template bots.

Template-bot comments (03b 6(c)) are not read.

If no template forecasts come back, the baseline is the CP (decision 8). The `pull_questions` log line
gives the counts with CP and with template forecasts.

All data-source endpoints carry 03b's UNVERIFIED marks, because none could be probed from the sandbox.

## Leak guard

Every observation carries `t` (the time it describes) and `available_at` (the earliest time it could have been read). The rules per source are in the `sources.py` docstring: candle close, Treasury D+1, Kp slot end, IPCA on the 15th of the following month, and so on.

`GuardedFetcher.series` runs `LeakGuard.admit`, which refuses any point whose `t` or `available_at` is at or after the open time. It then runs `assert_clean` as a second, independent check. Providers return whole histories or cached chunks, so points after the cutoff are routine and are dropped and counted. The report shows the counts per class.

`--strict-leak` raises on the first such point. It is an audit mode: whole-history sources trip it by design.

Test-of-the-test (`tests/test_leak_guard.py`):

- Every registry source gets a provider-format payload with planted future rows. The planted rows include boundary cases: a point available exactly at the cutoff, and an unfinished candle.
- The planted rows are dropped (exact counts are checked), and strict mode raises.
- A planted UST value dated after the open does not change the forecast.
- With `admit` sabotaged, `assert_clean` still raises.
- With both checks sabotaged, the planted value does move the forecast, which shows the test is not passing vacuously.

## Pass rule

The pass rule follows 03b section 6:

1. G2a calibration.
2. n ≥ 12, otherwise SHADOW.
3. Mean Δ > 0 against every retrievable baseline (CP, template).
4. 90% coverage ≥ 0.90 − 2·SE.
5. Questions below −50 points against the CP are listed for a manual parse/units check.

The task brief's fallback rule is reported next to it as "alt": Δ > 0, 90% CI lower bound > −0.02 nats, n ≥ 15, and 90% coverage in [0.80, 0.97]. Δ is in nats per question: ln p_quant(outcome) − ln p_base(outcome), which is points/50 for numeric questions and points·ln2/100 for binaries. The CIs are a paired bootstrap at 90% and 95% with 10,000 resamples.

Coverage and PIT use the randomized PIT. Coverage counts u in [0.05, 0.95] (90%) or [0.25, 0.75] (50%), which is exact at nominal for continuous, integer, Kp-thirds and censored outcomes alike.

**Deviation, needs a chair ruling: G2a gates on an overlap-adjusted version of 03b's rule.**

03b draws 500 as_of dates from about 3 years of one series with 9-11 day horizons. Those windows overlap, so there are only about span/h ≈ 110 independent outcomes. Read literally, the rule failed a correctly specified model on 16 of 30 synthetic t(3) series (`tests/test_metrics.py` reproduces this on 12 series). The PIT χ² test caused most of those failures, because it assumes independent draws.

The adjusted rule keeps 03b's thresholds but uses n_eff = min(n, span/mean h):
- the χ² statistic is scaled by n_eff/n;
- coverage tolerance is max(0.03, 2·√(.09/n_eff)) for 90% and max(0.04, 2·√(.25/n_eff)) for 50%.

At n_eff = 500 it is exactly 03b's rule. On 30 synthetic series, the adjusted rule passed:

| model | adjusted rule pass rate |
|---|---|
| correct | 30/30 |
| 0.8× too narrow | 7/30 |
| 0.6× too narrow | 0/30 |
| 1.25× too wide | 14/30 |

The report shows the literal verdict beside the adjusted one. IPCA is monthly, so 500 pseudo-questions don't exist for it; its G2a is "not applicable" and the class is gated on rules 2-4.

Rule 4 on real questions does not correct for overlap. Several questions on the same series in one round overlap in time, so read a marginal coverage miss with that in mind.

## Test-of-the-test evidence (metrics)

`tests/test_metrics.py` uses three independent t(3) walks, 195 questions (120 numeric, 75 binary) and the full pipeline.

- The quant core against a 0.5×-narrowed true baseline: PASS.
- The quant core squeezed to 0.6× against the true predictive distribution (Monte Carlo, independent of core): FAIL on rules 1, 3 and 4.

Sweep over seeds 0-11:

| case | 03b rule | alt rule |
|---|---|---|
| correct model | passed 11/12 (seed 1 missed rule 4: 0.842 against a 0.845 bar) | passed 12/12 |
| narrow model | failed 12/12 | failed 12/12 |

## Not covered

- `gold:spot` (the GC=F/PAXG proxy) defers.
- NOAA SWPC Kp questions replay on GFZ history.
- 03b 6(d), the comparison with nostream on the seasonal tournament, is not implemented: its forecasts are readable only from its own comments, and nostream's collector already handles those.
- No LLM adjustment (03b: off in G2).
- Residual leakage: Kp, USGS and SILSO revisions, and launch statuses read today. This is accepted in 03b and stated in the report.

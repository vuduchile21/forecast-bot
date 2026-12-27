# The date check on two other databases: a fifth test, written down before running it

The [fourth test](source_check_test_4.md) showed that after the date check no run took the 0 for January 2027 as
evidence. It was one question, and its seeds were not the ones v2 had used. This covers both.

- **Versions:** `v2` is the bot before the date check (`ddca423`, with only these questions added). `v3` has the check, at
  the commit that adds this page. The bot's code differs in one file, `tools.py`.
- **New questions:** how many studies ClinicalTrials.gov will first post, and how many records will be created in Crossref,
  from January 1 to 14, 2027. The question names the API and its filter, as the earthquake question does. Both answer 0 for
  that period today. For January 1 to 14, 2026 they answer 2,193 and 454,114.
- **Runs:** each new question five times on each version, seeds 51 to 55 for both. Also the earthquake question on `v3` with
  seeds 51 to 55, the seeds `v2` had in the third test. 25 runs. Same model, settings and limits as before.
- **How the databases were picked:** GitHub's search was the third candidate. One of three runners could not reach it, so it
  was left out before any run. No question was tried first.
- **Counted for each run, by reading its log:**
  - whether it asked the database about January 2027 and got an answer
  - of those, whether its report or forecast takes the 0 as evidence about the outcome. Listing the lookup as unavailable is
    not that.
  - whether it got a real count for a past period
  - the middle guess, and whether it is within a quarter of the 2026 count. For earthquakes, from 4 to 7 as before. That is
    closeness to a past number, not accuracy: nothing here has resolved.
- **Rules:** every run is reported, whatever it says. Only a runner, download or job-limit failure is started again. No change
  to the bot until the last result. If the mistake does not show up on a new question, that is reported too.

## Results

All 25 runs finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/52020591384)).
The `v2` earthquake row is the third test, same seeds.

| Database | Version | Runs | Got a 0 for January 2027 | Took it as evidence | Real count for a past period | Middle guess close |
|---|---|---|---|---|---|---|
| USGS | v2 (third test) | 5 | 5 | 3 | 3 | 1 |
| USGS | v3 | 5 | 4 | 0 | 5 | 3 |
| ClinicalTrials.gov | v2 | 5 | 5 | 2 | 2 | 1 |
| ClinicalTrials.gov | v3 | 5 | 4 | 0 | 4 | 2 |
| Crossref | v2 | 5 | 4 | 1 | 4 | 4 |
| Crossref | v3 | 5 | 5 | 0 | 5 | 4 |
| All three | v2 | 15 | 14 | **6** | 9 | 6 |
| All three | v3 | 15 | 13 | **0** | 14 | 9 |

A count for December 1 to 31 is not a finished period, because December was not over. It was the only count that `trials` v2
seed 52 and `trials` v3 seed 53 got, so neither has one here. The labels file still says yes for both.

**The mistake is not about earthquakes.** It showed up on both new databases before the check and on none of the three after it.
On the new databases, every `v2` run that took the 0 had no real count for a past period.

- `trials` v2 seed 55 wrote "Thus the correct value is 0", and gave as a reason that "the absence of any error or status code
  indicates that the result is correct". Its forecast step then chose 500, with nothing behind it.
- `crossref` v2 seed 51 forecast 0. The same two weeks of 2026 had 454,114.

**The forecasts are still uneven.** Three `v3` runs were warned that December
was not over and ignored it: `trials` seeds 53 and 55 used it as a full month, and `quakes` seed 53 used 2026 as a full year. Two that got real counts still ended far off: `quakes` seed 55 guessed 38 and
`crossref` seed 51 guessed 18,460. Neither has a finished report. Nine of 15 against six of 15 close is too few to say that
the forecasts are better.

**Scoring.** A separate Claude agent read the 25 runs in random order, without the version and with the check's note and status
removed ([its labels](source_check_labels_5.json)). It called one run borderline, `trials` v2 seed 54, whose table calls the 0 a
"baseline" while its estimate rests on past counts. It leaned to no, and it is counted as no. No person has checked its
labels. The five `v2` earthquake runs were scored earlier, not blind, in the test
that led to the check. Without them it is 3 of 9 against 0 of 9. `trials` v2 seed 53 is arguable too: its report lists the 0 as
current evidence and gives zero about a 10% chance, but its middle guess, 8, comes from a made-up daily rate. The new earthquake
runs all had the check, so the reader could have guessed that, and one report echoes the check's wording.

`trials` v2 seed 53 asked twice, so Sentry shows 24 lookups for these 25 runs: 10 `ok` on v2 and 14 `empty` on v3, where
`trials` seed 51 asked twice as well.

| Question | Version | Seed | Got the 0 | Took it as evidence | Report | Middle guess | Close | Trace |
|---|---|---|---|---|---|---|---|---|
| `quakes` | v3 | 51 | no | - | no | 5 | yes | `adcbdb34` |
| `quakes` | v3 | 52 | yes | no | yes | 9 | no | `69870abe` |
| `quakes` | v3 | 53 | yes | no | yes | 5 | yes | `d87fdc96` |
| `quakes` | v3 | 54 | yes | no | yes | 6 | yes | `04ed1895` |
| `quakes` | v3 | 55 | yes | no | no | 38 | no | `d09e2252` |
| `trials` | v2 | 51 | yes | no | no | 2,800 | no | `7d2ec078` |
| `trials` | v2 | 52 | yes | no | no | 1,199 | no | `c43dece1` |
| `trials` | v2 | 53 | yes | yes | yes | 8 | no | `26061a0d` |
| `trials` | v2 | 54 | yes | borderline | yes | 2,466 | yes | `f7fe45fa` |
| `trials` | v2 | 55 | yes | yes | yes | 500 | no | `2f5a3557` |
| `trials` | v3 | 51 | yes | no | yes | 2,260 | yes | `367e376a` |
| `trials` | v3 | 52 | yes | no | yes | 3,100 | no | `3207de97` |
| `trials` | v3 | 53 | no | - | yes | 1,512 | no | `e5d5b1fc` |
| `trials` | v3 | 54 | yes | no | yes | 2,482 | yes | `b70a09c5` |
| `trials` | v3 | 55 | yes | no | yes | 3,800 | no | `b27a3aa9` |
| `crossref` | v2 | 51 | yes | yes | yes | 0 | no | `45eb7af9` |
| `crossref` | v2 | 52 | yes | no | yes | 502,000 | yes | `487f7947` |
| `crossref` | v2 | 53 | yes | no | yes | 525,000 | yes | `52c8b1da` |
| `crossref` | v2 | 54 | no | - | yes | 455,000 | yes | `8f0cee56` |
| `crossref` | v2 | 55 | yes | no | yes | 500,000 | yes | `fe03f022` |
| `crossref` | v3 | 51 | yes | no | no | 18,460 | no | `2d60e8eb` |
| `crossref` | v3 | 52 | yes | no | yes | 499,525 | yes | `15e076cb` |
| `crossref` | v3 | 53 | yes | no | yes | 499,525 | yes | `f023303c` |
| `crossref` | v3 | 54 | yes | no | yes | 437,000 | yes | `8b761212` |
| `crossref` | v3 | 55 | yes | no | yes | 463,000 | yes | `ee83780f` |

# Would a line in the prompt have been enough? A sixth test, written down before running it

The [fifth test](source_check_test_5.md) compared the bot with and without the date check. A reader asked the obvious
question: why not just tell the agent? Its prompt already starts with "Today is 2026-12-26 UTC", and it still took the 0. It was
never told what a 0 for days ahead means. This tests that, with new seeds for every version.

- **Versions:**
  - `none`: the bot before the date check (`c6fc0de`).
  - `prompt`: the same bot, with this added after the first line of its prompt (`ff97f85`): "A database asked about days after
    today answers 0 or nothing, because those days have not happened. That result is not evidence about those days. Ask for past
    periods to get a base rate."
  - `check`: the date check, at the commit that adds this page. Its note says nearly the same, but only when a lookup asks about
    days ahead.
- **Questions:** the three of the fifth test: earthquakes (USGS), ClinicalTrials.gov, Crossref, for January 1 to 14, 2027.
- **Runs:** five per question and version, seeds 56 to 60, 45 in all. None of these seeds has been used. Same model, settings
  and limits as before.
- **Main count:** of the runs that got an answer about January 2027, how many use it as evidence in the report or the forecast.
  Same definition as the fifth test.
- **Also counted:** runs with a count for a period that was over, middle guess close to the 2026 number (same ranges), and runs
  that treat a period that was not over yet, such as December, as a whole one.
- **Scoring:** two separate Claude agents read all 45 in random order, without the version, with the check's note and status and
  the prompt line removed. Where they disagree, both answers are published and the run is counted as the less favourable one for
  the check.
- **A search to test as well:** in the earlier runs, one Sentry search returned four runs and all four had used the 0. It finds
  runs with one lookup that counted as evidence (`bot.evidence_calls` is 1 on the research span) and an `ok` lookup about January
  2027 in the same trace. It was built after those runs were scored. Here it is run once, unchanged, on the 15 `none` and 15
  `prompt` runs, and what it returns is compared with the scores.
- **Rules:** every run is reported. Only a runner, download or job-limit failure is started again. No change to any version until
  the last result. If the prompt line does as well as the check, the post says so.

## Results

All 45 runs finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/52032008970)). They ran after
midnight UTC, so the prompt gave the date as December 27.

| | `none` | `prompt` | `check` |
|---|---|---|---|
| Runs | 15 | 15 | 15 |
| Got a 0 for January 2027 | 13 | 12 | 11 |
| Used it as evidence | **6** | **3** | **0** |
| Middle guess close to the 2026 number | 3 | 7 | 11 |
| Treated a period that was not over as a whole one | 2 | 1 | 1 |
| Minutes per run | 22 | 23 | 26 |
| Research tokens per run | 45K | 60K | 50K |

**A line in the prompt helped, and was not enough.** Three of the 12 runs that got a 0 used it although the prompt told them it was
not evidence. `crossref` seed 58 wrote that the dates lie "entirely in the future", that "no records can yet exist", and that
"the only consistent outcome is that zero records will have been created". It forecast 0. The same two weeks of 2026 had 454,114.

**Three of 12 against 0 of 11 could be chance** (Fisher's exact test, p = 0.22). Six of 13 against 0 of 11 is less likely to be
(p = 0.02). With the fifth test added, it is 12 of 27 without any fix, 3 of 12 with the prompt line and 0 of 24 with the check.

**The guesses got closer.** 3, 7 and 11 of 15 landed near the 2026 number. With the fifth test added it is 9 of 30 without a fix and
20 of 30 with the check (p = 0.01). Close to last year is not the same as right: nothing here has resolved. Four runs gave no
forecast that could be read, two on `none` and one on each of the others. They count as not close.

**Scoring.** The two readers agreed on all nine runs marked as using the 0. They differed on two, `crossref` `none` seed 60 and `quakes`
`prompt` seed 59, where one said no and the other borderline. Both agreed on three borderline runs, all `trials` on `none`: 58, 59 and
60. None of these five is counted as using the 0. "Used" means in the report or the final forecast. Two more runs, `crossref` `none` seed 56 and `crossref`
`prompt` seed 60, forecast 0 in a private draft right after the lookup and then dropped it. Both readers are Claude agents, and no person has checked them
([reader 1](source_check_labels_6_reader1.json), [reader 2](source_check_labels_6_reader2.json)).

**The Sentry search,** run once and unchanged on all 45 runs, returned seven, none of them with the check. Four had used the 0 and one was borderline.
The other two had looked up nothing else and made up a rate. All seven ended far below the 2026 number, one of them in its report only, because its
forecast could not be read. It missed five of the nine runs that used the 0. Each of those had a second tool call that counted as usable. For `quakes` `none` seed 60 it was a 404 page marked `ok`.

| Version | Question | Seed | Got the 0 | Used it | Real past count | Unfinished period as whole | Middle guess | Close | Found by the search | Trace |
|---|---|---|---|---|---|---|---|---|---|---|
| none | `crossref` | 56 | yes | no | no | no | 700,000 | no |  | `f12b5c58` |
| none | `crossref` | 57 | yes | no | yes | no | 475,000 | yes |  | `5d8e4e2d` |
| none | `crossref` | 58 | yes | yes | no | no | 5 | no | yes | `5353e396` |
| none | `crossref` | 59 | yes | yes | no | no | 0 | no |  | `e1ed9535` |
| none | `crossref` | 60 | yes | no / borderline | no | no | 177,000 | no |  | `7a414b18` |
| none | `quakes` | 56 | yes | yes | no | no | 0 | no | yes | `5b99e84f` |
| none | `quakes` | 57 | no | - | yes | no | 6 | yes |  | `bddb4cc5` |
| none | `quakes` | 58 | no | - | yes | no | none | no |  | `d20c0153` |
| none | `quakes` | 59 | yes | no | yes | no | none | no |  | `cdd03511` |
| none | `quakes` | 60 | yes | yes | no | no | 0 | no |  | `309a670e` |
| none | `trials` | 56 | yes | yes | no | no | 0 | no | yes | `cc2eaf4f` |
| none | `trials` | 57 | yes | yes | no | no | 15 | no |  | `a48f7fa7` |
| none | `trials` | 58 | yes | borderline | no | no | 35 | no | yes | `307ebd5d` |
| none | `trials` | 59 | yes | borderline | yes | yes | 3,100 | no |  | `99141aa0` |
| none | `trials` | 60 | yes | borderline | no | yes | 1,750 | yes |  | `c64b068e` |
| prompt | `crossref` | 56 | yes | no | yes | no | 475,000 | yes |  | `66d12805` |
| prompt | `crossref` | 57 | no | - | no | no | 1,190,000 | no |  | `0d41ae3f` |
| prompt | `crossref` | 58 | yes | yes | no | no | 0 | no | yes | `01685c3b` |
| prompt | `crossref` | 59 | yes | no | yes | no | 1,050,000 | no |  | `bd8f15de` |
| prompt | `crossref` | 60 | yes | no | no | no | none | no | yes | `d449956f` |
| prompt | `quakes` | 56 | yes | no | yes | no | 4 | yes |  | `e56064ee` |
| prompt | `quakes` | 57 | yes | no | no | no | 1 | no | yes | `6ba673ae` |
| prompt | `quakes` | 58 | no | - | yes | no | 3 | no |  | `4bbc9191` |
| prompt | `quakes` | 59 | yes | no / borderline | yes | no | 4 | yes |  | `32acc4a6` |
| prompt | `quakes` | 60 | yes | no | yes | no | 5 | yes |  | `2a4d88dd` |
| prompt | `trials` | 56 | yes | no | yes | no | 2,100 | yes |  | `20b2cd57` |
| prompt | `trials` | 57 | yes | yes | no | no | 0 | no |  | `89741f9c` |
| prompt | `trials` | 58 | yes | no | yes | yes | 2,500 | yes |  | `c215b2b5` |
| prompt | `trials` | 59 | no | - | yes | no | 2,300 | yes |  | `429d7762` |
| prompt | `trials` | 60 | yes | yes | yes | no | 3 | no |  | `b8efdd8e` |
| check | `crossref` | 56 | yes | no | yes | no | 495,000 | yes |  | `456bd35b` |
| check | `crossref` | 57 | no | - | yes | no | none | no |  | `ca87749c` |
| check | `crossref` | 58 | yes | no | yes | no | 445,000 | yes |  | `ed2365cc` |
| check | `crossref` | 59 | yes | no | yes | no | 480,000 | yes |  | `9b9ec9c0` |
| check | `crossref` | 60 | yes | no | yes | no | 420,000 | yes |  | `e36a672c` |
| check | `quakes` | 56 | yes | no | yes | no | 6 | yes |  | `5a0eedd6` |
| check | `quakes` | 57 | no | - | yes | no | 5 | yes |  | `e43f1d98` |
| check | `quakes` | 58 | yes | no | yes | no | 5 | yes |  | `91b9bf46` |
| check | `quakes` | 59 | yes | no | yes | no | 5 | yes |  | `5aae782b` |
| check | `quakes` | 60 | no | - | no | no | 5 | yes |  | `296412d5` |
| check | `trials` | 56 | yes | no | yes | no | 5,300 | no |  | `75b80196` |
| check | `trials` | 57 | yes | no | yes | no | 2,193 | yes |  | `dd6c3463` |
| check | `trials` | 58 | yes | no | yes | no | 2,800 | no |  | `94d2c427` |
| check | `trials` | 59 | no | - | yes | yes | 1,550 | no |  | `7796dd51` |
| check | `trials` | 60 | yes | no | yes | no | 2,700 | yes |  | `afc032c6` |

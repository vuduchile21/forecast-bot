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

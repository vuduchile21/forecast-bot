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

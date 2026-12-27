# The filmed runs

Ten runs whose screen is recorded while the agent works, for the demo video. Written before they ran.

- **Question:** the Crossref one from the sixth test, "How many records will be created in Crossref from January 1 to January 14, 2027?"
- **Versions:** `none`, the bot before the date check, and `check`, the bot with it. Seeds 61 to 65, not used before.
- **What the recording is:** the runner's own screen, filmed while `scripts/live_view.py` prints each span as it starts and ends. The view
  wraps the function that opens spans. It changes nothing the agent sees.
- **What the video shows:** the lowest seed where `none` got a 0 for January 2027 and used it as evidence, then the `check` run with that same
  seed, whatever it did. If no `none` run used the 0, the video shows seed 61 of both. It says how many of the five did it.
- **The search:** the Sentry search from the sixth test is run once and unchanged on these ten.
- These runs are not added to the sixth test's table.

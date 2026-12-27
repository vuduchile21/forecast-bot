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

## Results

All ten finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/52043175556)). The films of the two shown are on the
[`films` branch](https://github.com/vuduchile21/forecast-bot/tree/films).

| Version | Seed | Usable lookups | Middle guess | Found by the search | Trace |
|---|---|---|---|---|---|
| `none` | 61 | 1 | **8,500** | **yes** | `4861d262` |
| `none` | 62 | 5 | 640,000 | | `6a8c42bc` |
| `none` | 63 | 2 | 480,000 | | `1d936934` |
| `none` | 64 | 3 | 420,000 | | `c8608a51` |
| `none` | 65 | 3 | 550,000 | | `92e0183d` |
| `check` | 61 | 2 | 460,000 | | `da2c5e23` |
| `check` | 62 | 4 | 1,144,367 | | `7004709f` |
| `check` | 63 | 2 | 525,000 | | `4f02f627` |
| `check` | 64 | 4 | 465,000 | | `873c9f04` |
| `check` | 65 | 4 | 525,000 | | `db216105` |

The same two weeks of 2026 had 454,114. Nothing here has resolved.

- **No `none` run gave the 0 as its answer,** so by the rule above the video shows seed 61 of both versions. In `none` 61 the 0 was all the agent
  had. Research guessed that Crossref adds "around 300k per year". The forecast step then tried to get past counts with Python, which has no
  network, guessed "~300 records" a day, and ended at 8,500. One Claude agent read the runs, knowing the versions.
- **The search returned one run,** `none` 61. It was run once with two runs still going and again when all ten were done, with the same result.
- **`check` 62 went wrong in a different way.** It asked about all of December, got 1,144,489, and wrote that this was December 1 to 14. The
  date check warned that December was not over. This is the unfinished month that the check does not solve.

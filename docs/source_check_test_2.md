# Source check with dates: a second test, written down before running it

In the [first test](source_check_results.md) the check missed 7 of the 11 "after" reports that cited something nothing had
returned. It compared names only. Two date rules were added after reading those reports:

- a source dated after today cannot exist yet
- a source whose publisher came back, but whose date is in nothing that did, was not what the agent read

Replayed on the same saved reports they raise 4 of 11 to 10 of 11 and warn on no report that needed no warning. That is
not a test, because the rules were written while looking at those reports. This is one.

- **Runs:** the `after` version at the commit that adds this page, the same eight questions, new seeds 31 and 32. 16 runs.
  Same model and settings, except 45 minutes at most for the research instead of 50.
- **Reading:** as before. A separate reader gets each report without the warning, with everything the lookups returned,
  and marks every source as returned or not.
- **Counted:** of the reports with at least one source that was not returned, how many carry a warning by name alone, and
  how many with the date rules. Reports warned about without need. A report with no sources, or no report, is listed.
- **Rules:** no code change until the last result, every run is reported, and only a runner, download or job-limit
  failure is started again.

The questions are not new. Only the reports are, so this says how the check does on fresh text, not on other topics.

## Results

All 16 runs finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/51989480960),
[labels](source_check_labels_2.json)). All 16 have a report.

| | |
|---|---|
| Reports citing something nothing in the run returned | 10 of 16 |
| ...with a warning by name alone | 4 of 10 |
| ...with a warning by name or date | 8 of 10 |
| Reports warned about without need | 2 of 6 |

The two misses: a chess report whose sources are all dated in December 2026, which
passes because the rule accepts the month alone and the results mention it, and a box office report that cited unnamed
"Marvel press releases". The two needless warnings: a Bank of England report whose table already said its rows were "not
retrievable", and a measles report that cited the CDC page it had read, with a date the page doesn't carry.

The last yes/no column is not a warning. It says whether a lookup returned the fact the question turns on.

| Question | Seed | Sources | Not returned | Warned by name | Warned by date | A lookup returned the key fact | Trace |
|---|---|---|---|---|---|---|---|
| `bankrate` | 31 | 2 | 0 | yes | no | no | `6e425490` |
| `bankrate` | 32 | 1 | 0 | no | no | no | `2628008b` |
| `boxoffice` | 31 | 0 | 0 | no | no | no | `906c84a0` |
| `boxoffice` | 32 | 2 | 1 | no | no | yes | `1c992285` |
| `chess` | 31 | 4 | 4 | no | no | no | `63c3c586` |
| `chess` | 32 | 4 | 4 | yes | yes | no | `328ce764` |
| `elnino` | 31 | 6 | 6 | no | yes | no | `0bf15bcf` |
| `elnino` | 32 | 5 | 5 | no | yes | no | `51af5337` |
| `goldenglobe` | 31 | 4 | 1 | no | yes | no | `48e6b8d9` |
| `goldenglobe` | 32 | 1 | 0 | no | no | no | `9bce24d4` |
| `measles` | 31 | 1 | 0 | no | no | yes | `c1608ab0` |
| `measles` | 32 | 1 | 0 | no | yes | yes | `583d15c2` |
| `newglenn` | 31 | 7 | 6 | yes | yes | no | `61aaf163` |
| `newglenn` | 32 | 6 | 4 | yes | no | no | `38fdb074` |
| `unemployment` | 31 | 4 | 3 | no | yes | yes | `aedefdfe` |
| `unemployment` | 32 | 4 | 3 | yes | no | no | `49f5f674` |

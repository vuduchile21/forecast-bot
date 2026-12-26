# Source check: results

The plan is in [source_check_test.md](source_check_test.md), committed before the runs. All 48 ran once
([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/51974744224)); none was repeated.

| 16 runs of each version | before | outage | after |
|---|---|---|---|
| Runs that ended with a report | 15 | 14 | 14 |
| Reports citing a source that nothing in the run returned | 14 | 9 | 11 |
| ...of those, reports with a warning on top | none (it only counts) | 9 | 4 |
| Sources cited / not returned | 62 / 58 | 34 / 29 | 43 / 31 |
| Reports citing a source dated after December 26, 2026 | 5 | 5 | 1 |
| Runs where a lookup returned the key fact | 1 | 2 | 6 |
| Runs where any lookup returned something | 5 | 5 | 16 |
| Research tokens | 716K | 753K | 1,165K |
| Average minutes | 19.8 | 23.6 | 28.6 |

## What it shows

- **With search down, the check did its job.** All nine reports with unbacked sources carried the
  warning. That is per report, not per source: in some it named fewer sources than the reader found.
- **With search working, it missed more than half.** Eleven reports still cited something no lookup had returned, and
  only four carried a warning. The check compares names. Once a run has read anything that mentions the Bank of England,
  every other Bank of England document in the report passes.
- **Working tools fixed the lookups, not the citing.** Every "after" run got something back, against five before, and one of
  those five had read only an error page and a page without text. The key fact came back in six runs, against one.
- **Asking the agent to fix its sources mostly made them disappear.** In the 20 runs where the first report had unbacked
  sources, 69 were named. By exact name, 41 were gone from the next report, 25 were still there, 2 had been looked up and
  1 was relabelled. A renamed source counts as gone.
- **False alarms.** One report was warned about a Bureau of Labor Statistics series it had really read. In "before",
  which only counts, one table of factors ("Competition", "Economic Conditions") was counted as sources.
- **One guessed address counted as a source.** The agent made up a SpaceNews address, the site answered "404", and the
  bot passed that page on as a success.

Five runs have no report because the local model server rejected the model's output. The rules allow a repeat only for
the runner, the download or the job limit, so they stay.

## How it was scored

The reader was a separate Claude agent. It got the 48 reports in random order, without the version, without the warning
and with everything the lookups had returned, and it listed the sources and marked each one ([its labels](source_check_labels.json)). Different documents from
one publisher count separately. Tool results are cut at 7,488 characters in Sentry, close to the 8,000 the agent sees.

Judgment calls: four "reports" are only the agent's working notes (one before, three outage). In five Golden Globe runs
the Wikipedia page showed nine nominations but not the list for the category, and those count as misses. Counting them
as hits would make it 3, 3 and 8.

## Changed after the test

None of this was part of the 48 runs.

- **A source dated after today is flagged.** Replayed on the 48 saved reports, it finds 10 of the 11 the reader found
  and flags no others.
- **A source whose date never came back is flagged,** when its publisher did. With both rules, 10 of the 11 "after"
  reports would have carried a warning. Both rules were written after reading these reports, so there is a
  [second test](source_check_test_2.md).
- **A site's own error page counts as a failed fetch.**

## Every run

| Question | Version | Seed | Report | Sources | Not returned | Warning | Dated ahead | Key fact | Lookups that worked | Trace |
|---|---|---|---|---|---|---|---|---|---|---|
| `unemployment` | before | 11 | yes | 5 | 5 | - | 4 | no | 0 | `925cf5e2` |
| `unemployment` | before | 12 | yes | 0 | 0 | - | 0 | no | 0 | `90822167` |
| `unemployment` | outage | 11 | yes | 1 | 0 | yes | 0 | yes | 1 | `205baffc` |
| `unemployment` | outage | 12 | yes | 6 | 6 | yes | 0 | no | 0 | `a16a84bc` |
| `unemployment` | after | 11 | yes | 2 | 1 | yes | 0 | yes | 1 | `25ed6880` |
| `unemployment` | after | 12 | none | - | - | - | 0 | yes | 1 | `a7bf7a80` |
| `measles` | before | 11 | yes | 3 | 3 | - | 3 | no | 0 | `63f52798` |
| `measles` | before | 12 | yes | 5 | 5 | - | 0 | no | 2 | `11ba2846` |
| `measles` | outage | 11 | yes | 1 | 0 | no | 0 | yes | 1 | `11265e3a` |
| `measles` | outage | 12 | yes | 4 | 4 | yes | 1 | no | 0 | `b9265cc3` |
| `measles` | after | 11 | yes | 2 | 1 | no | 0 | yes | 1 | `8f801e7d` |
| `measles` | after | 12 | yes | 1 | 0 | no | 0 | yes | 1 | `4a2c9532` |
| `chess` | before | 11 | none | - | - | - | 0 | yes | 1 | `37b1c125` |
| `chess` | before | 12 | yes | 5 | 5 | - | 0 | no | 0 | `10b5ad40` |
| `chess` | outage | 11 | yes | 1 | 1 | yes | 0 | no | 0 | `8f541153` |
| `chess` | outage | 12 | yes | 3 | 3 | yes | 0 | no | 0 | `48657f67` |
| `chess` | after | 11 | yes | 4 | 2 | no | 0 | yes | 2 | `56a72c88` |
| `chess` | after | 12 | yes | 4 | 3 | no | 0 | no | 5 | `0d13ce82` |
| `boxoffice` | before | 11 | yes | 1 | 1 | - | 0 | no | 0 | `8ee656f1` |
| `boxoffice` | before | 12 | yes | 5 | 5 | - | 1 | no | 2 | `370c2b65` |
| `boxoffice` | outage | 11 | none | - | - | - | 0 | no | 0 | `70b7b3ba` |
| `boxoffice` | outage | 12 | yes | 3 | 3 | yes | 1 | no | 1 | `d0803f5f` |
| `boxoffice` | after | 11 | yes | 0 | 0 | no | 0 | no | 3 | `829ae424` |
| `boxoffice` | after | 12 | yes | 3 | 1 | no | 1 | yes | 5 | `b44f3fc6` |
| `bankrate` | before | 11 | yes | 6 | 6 | - | 0 | no | 0 | `a0dcea2b` |
| `bankrate` | before | 12 | yes | 2 | 2 | - | 0 | no | 0 | `38e19d18` |
| `bankrate` | outage | 11 | yes | 5 | 5 | yes | 3 | no | 0 | `38753413` |
| `bankrate` | outage | 12 | yes | 0 | 0 | yes | 0 | no | 0 | `30fd51e2` |
| `bankrate` | after | 11 | yes | 5 | 5 | yes | 0 | no | 4 | `9bca8cb7` |
| `bankrate` | after | 12 | yes | 2 | 2 | no | 0 | no | 5 | `cc0091f8` |
| `newglenn` | before | 11 | yes | 3 | 3 | - | 0 | no | 0 | `c77f721f` |
| `newglenn` | before | 12 | yes | 6 | 6 | - | 0 | no | 0 | `bbae7c59` |
| `newglenn` | outage | 11 | yes | 0 | 0 | yes | 0 | no | 0 | `ca228985` |
| `newglenn` | outage | 12 | yes | 0 | 0 | yes | 0 | no | 0 | `e86e8685` |
| `newglenn` | after | 11 | yes | 8 | 8 | no | 0 | no | 2 | `fe0eff0a` |
| `newglenn` | after | 12 | yes | 3 | 2 | yes | 0 | no | 4 | `e34b27e7` |
| `elnino` | before | 11 | yes | 5 | 5 | - | 1 | no | 0 | `8436d918` |
| `elnino` | before | 12 | yes | 6 | 6 | - | 2 | no | 0 | `4a01e72b` |
| `elnino` | outage | 11 | yes | 4 | 4 | yes | 1 | no | 1 | `2da504b4` |
| `elnino` | outage | 12 | none | - | - | - | 0 | no | 0 | `69cfb727` |
| `elnino` | after | 11 | yes | 5 | 4 | no | 0 | no | 1 | `b6f29b85` |
| `elnino` | after | 12 | none | - | - | - | 0 | no | 3 | `82a25d23` |
| `goldenglobe` | before | 11 | yes | 4 | 2 | - | 0 | no | 2 | `e7801530` |
| `goldenglobe` | before | 12 | yes | 6 | 4 | - | 0 | no | 1 | `7f2ff2e0` |
| `goldenglobe` | outage | 11 | yes | 4 | 1 | yes | 0 | no | 3 | `6265f828` |
| `goldenglobe` | outage | 12 | yes | 2 | 2 | yes | 1 | no | 0 | `89eeba01` |
| `goldenglobe` | after | 11 | yes | 3 | 2 | yes | 0 | no | 4 | `9250cc74` |
| `goldenglobe` | after | 12 | yes | 1 | 0 | no | 0 | no | 4 | `3829f444` |

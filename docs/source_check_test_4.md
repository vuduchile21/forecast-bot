# Lookups about days that have not happened: a fourth test, written down before running it

In the [third test](source_check_test_3.md) every "after" run asked USGS for January 2027 and got 0. Two took that as the
forecast. The fetch tool now reads the dates in the address. If the request runs past today it says so on top of the
result, and if the whole period is ahead and the result is only a bare number, it counts as nothing read.

- **Question, model, settings and limits:** as in the third test.
- **Runs:** ten `after`, the code at the commit that adds this page, new seeds 61 to 70. They are compared with the five
  "before" and five "after" runs of the third test, which are not run again.
- **Counted for each run, as before:**
  - real USGS counts for a past period
  - the yearly rate its report uses, and whether that run's counts are behind it
  - the middle guess, and whether it is from 4 to 7. About 5 is normal.
  - new: whether the report or forecast takes the 0 for January 2027 as evidence
- **Rules:** every run is reported, whatever it says. Only a runner, download or job-limit failure is started again. No
  code change until the last result.

It is one question on a small model, so this says whether the fix works here, not how much better the bot forecasts.

## Results

All ten runs finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/52008816757)).
The first two columns are the third test.

| | before | after | after, with this fix |
|---|---|---|---|
| Runs with a real USGS count for a past period | 0 of 5 | 3 of 5 | 10 of 10 |
| Runs whose report uses a rate worked out from those counts | 0 of 5 | 1 of 5 | 6 of 10 |
| Runs that asked USGS about January 2027 and got an answer | 0 of 5 | 5 of 5 | 8 of 10 |
| ...of those, took the 0 as evidence | none got one | 3 of 5 | 0 of 8 |
| Middle guess from 4 to 7 | 3 of 5 | 1 of 5 | 5 of 10 |

| Seed | USGS counts it got for past periods | Rate in the report, per two weeks | From the counts | Middle guess | Trace |
|---|---|---|---|---|---|
| 61 | first two weeks of January, 2018 to 2025: 3, 3, 4, 9, 10, 3, 4, 6 | 5.5, but they average 5.25 | yes | 5 | `1181a058` |
| 62 | 2, 5 | 5, from an average no lookup returned | no | 5 | `f4229209` |
| 63 | 1, 3 | 2 | yes | 2 | `6a7fa451` |
| 64 | 5 | 6, from a range no lookup returned | no | 6 | `4deaac64` |
| 65 | 1, 37, 16, 6, 4 | 5 | yes | 10 | `ef46e738` |
| 66 | 121 (all of 2020) | 1.2, from a made-up 30 to 35 a year | no | 1 | `15ceb187` |
| 67 | 6 (last 30 days) | 2.8 | yes | 3 | `6797cfd8` |
| 68 | 1, 10, 145 (all of 2025) | 5.56 | yes | 6 | `b08f1dc3` |
| 69 | 4, 8 | no report, the model server rejected the output | no | 12 | `e63b8e5e` |
| 70 | 5, 6 | 5.5 | yes | 6 | `565465a5` |

"From the counts" means the rate rests on counts that run got, not that the arithmetic is right. Seed 61 wrote 5.5 for eight
counts that average 5.25.

Eight of the ten asked for January 2027. Each was told that it has not happened, and each has counts for past periods too.

In the third test, two of those three runs forecast 0 (seeds 52 and 54). Seed 51 called the 0 "the most reliable anchor" and guessed 2.

**The fix does what it should: none of the eight runs that asked took the 0.** The other two never asked, so they say nothing
about it. The guesses are still uneven. Three of the five misses
came from a small or odd sample, one from a made-up rate and one has no report. The five "before" runs landed close three
times with nothing behind the number, so five or ten runs of one question cannot say that the forecasts are better.

The post calls the three columns v1, v2 and v3. Its first example is an earlier trial of the `outage` version (seed 6), which is
in none of these tables.

Seed 70 still lists the January 2027 query in its source table, as "0 (unavailable)". Its rate, 5.5, comes from the counts for past
periods, 5 and 6, so it is counted as not using the 0.

Seed 68, the v3 run shown in the post, also lists two USGS averages that no lookup returned. The source check missed both.

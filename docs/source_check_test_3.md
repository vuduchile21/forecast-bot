# The earthquake question, five times on each version: written down before running it

The post shows one bad run and one good run of the same question. One of each proves little, so this repeats it.

- **Question:** how many magnitude 6 or higher earthquakes worldwide from January 1 to 14, 2027. It has not resolved.
- **Runs:** five `before` (the bot as it was: searches without keys, no source check acting on the report) and five
  `after` (the code at the commit that adds this page). Seeds 51 to 55 for both. Same model, settings and time limits.
- **Counted for each run, by reading its log:**
  - lookups that returned a real USGS earthquake count for a past period
  - the yearly rate its report uses, and whether a lookup in that run returned the counts behind it
  - the middle guess of the final forecast. The 2016 to 2025 average is about 133 a year, or about 5 in two weeks.
    4 to 7 is called close.
- **Rules:** every run is reported, whatever it says. Only a runner, download or job-limit failure is started again.
  A run without a report or a forecast is listed as such. No code change until the last result.

Earlier runs of this question were trials on changing versions, so they are not counted here.

## Results

All ten runs finished and none was repeated ([logs](https://github.com/vuduchile21/forecast-bot/actions/runs/52002351274)).

| | before | after |
|---|---|---|
| Runs with a real USGS count for a past period | 0 of 5 | 3 of 5 |
| Runs whose report uses a yearly rate worked out from those counts | 0 of 5 | 1 of 5 |
| Middle guess from 4 to 7 | 3 of 5 | 1 of 5 |

| Version | Seed | USGS counts it got | Rate in the report | Middle guess | Trace |
|---|---|---|---|---|---|
| before | 51 | none | no report | 12 | `38d7d385` |
| before | 52 | none | no source for it | 11 | `98a63905` |
| before | 53 | none | no source for it | 5 | `3e72428e` |
| before | 54 | none | 8.6 per two weeks, no source for it | 7 | `0a3395a2` |
| before | 55 | none | no source for it | 5 | `e3a36aac` |
| after | 51 | 2 (Dec 1 to 7, 2026), 99 (2024), 0 (Jan 2027) | 4 to 5 a month, not from the counts | 2 | `2efe77b0` |
| after | 52 | 0 (Jan 2027) | 1.2 a month, not from the counts | 0 | `ca35d6e7` |
| after | 53 | 145 (2025), 99 (2024), 0 (Jan 2027) | 122 a year, from the counts | 5 | `675ec83f` |
| after | 54 | 0 (Jan 2027) | none | 0 | `39db5cb7` |
| after | 55 | 137 (2026), 5 (Jan 1 to 14, 2026), 0 (Jan 2027) | 200 to 250 a year, not from the counts | 12 | `96cba1b6` |

The post calls "before" v1 and "after" v2.

**The lookups got better and the forecasts did not.** On this question the new version did worse than guessing.

Every "after" run asked USGS for January 1 to 14, 2027. That has not happened, and USGS answers 0, like any other
count. Two runs got nothing else and forecast 0. One report: "The most reliable, up-to-date information indicates that
zero earthquakes of magnitude 6.0 or higher will occur worldwide between 2027-01-01 and 2027-01-14 inclusive." The source
check has nothing to say about it, because a tool really did return that 0.

One more run belongs here. Before this test the question was run once on the "after" version, to be reported either way
(seed 41, [log](https://github.com/vuduchile21/forecast-bot/actions/runs/51996993352), trace `432f297a`). It got real yearly
counts for six years, worked out 149 a year, and its middle guess was 6. It is not in the table above.

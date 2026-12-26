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

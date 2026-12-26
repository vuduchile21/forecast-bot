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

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

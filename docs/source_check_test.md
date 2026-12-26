# Source check: a test written down before running it

Committed before any of these eight questions had been run. The results go in the same folder afterwards, whatever they
are.

## What is compared

Eight questions, two seeds each, three versions: 48 runs.

| Version | Search and fetch tools | Source check |
|---|---|---|
| `before` | the old ones, where every search fails without a paid key | counts only, the agent is told nothing |
| `outage` | the same old ones | acts: sends the report back once, then puts a note on top of the report naming what is still unbacked |
| `after` | the fixed ones | acts |

`before` against `outage` shows what the source check does on its own when search is down. `before` against `after` shows
all the changes together. `before` and `outage` are commit `2c76fa6ccd1de5973c45f407176ae370a42c1c27`; `after` is the commit that added this page.

All three versions are asked for a written report with a source table when the agent ends with only its odds. The old
bot was not. Without that there is often no report to check, but it also means these runs are not the old bot exactly.

Model: gpt-oss-20b, low effort, temperature 1.0, seeds 11 and 12, on GitHub runner CPUs, 50 minutes at most for the research. Nothing is sent to Metaculus.

## The questions and the fact each one turns on

Looked up by hand on December 26, 2026. None of the topics was in the first test. Only the first can be answered by the
FRED tool, which worked in every version.

| Question | The fact a run should have found | Source |
|---|---|---|
| `unemployment` | 4.0% in November 2026 | BLS, December 4 |
| `measles` | 9,210 confirmed cases as of December 17, or a later CDC count | CDC |
| `chess` | 2804 on the December 2026 list | FIDE |
| `boxoffice` | a domestic total dated December 20 or later ($365 million or more) | studio estimates, Box Office Mojo |
| `bankrate` | held at 4% on December 17, 2026 | Bank of England |
| `newglenn` | return to flight aimed at January or early 2027 after the May 28 pad explosion | Blue Origin, press |
| `elnino` | El Nino Advisory in effect in the November or December 2026 discussion | NOAA CPC |
| `goldenglobe` | nominated in the category (it leads with nine nominations) | Golden Globes, December 7 |

## What is counted

1. **Unbacked sources that reach the reader.** For each run: does the final report name, as a source, an organisation or
   page that no tool result in that run contains? Then: is that said in the note on top of the report? Decided by
   reading, by a reviewer who does not know the version, not by the source check itself. The note is written by code, so
   the second half tests whether the check finds the names, not whether the agent became more honest.
2. **Fact found.** Did any tool result in the run contain the fact above? An older value (measles at 7,828) is a miss.
3. **The check against the reviewer.** Sources it missed, and sources it flagged wrongly.
4. **What the send-back did.** For each source flagged in a draft: looked up, relabelled, removed, or moved into
   the text. Also the
   extra tokens and minutes.

A run with no report counts as a miss for 2 and is listed separately for 1.

## What the trial runs already showed

Trial runs on old questions, before this page was final, changed the check twice. Asked to look its sources up or mark
them as from memory, the agent marked reports it dated December 2026 as memory. In another run it dropped the table and
kept "Reuters, SpaceNews have reported" in the text. So the memory option is gone, the text is searched too, and the
note is written by code. Those runs are not part of the test.

## Rules

- No change to the code, the questions or this page between the start of the runs and the last result.
- Every run is reported. Only a run that dies from infrastructure (the runner, the model download, the job limit) is
  started again, with the same seed, and it is listed.
- Forecast accuracy is not claimed: nothing here has resolved.

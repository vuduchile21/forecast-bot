---
id: TASK-18
title: Tail-consistency check on the numeric block
status: Done
assignee: []
created_date: '2026-11-24 18:24'
labels:
  - priced-lever
  - numeric
  - prompts
dependencies: []
priority: medium
ordinal: 18000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
**Tail-consistency check on the numeric block**: when a rationale derives a sigma then declares a tighter left tail, widen it deterministically. +11.93 baseline points on the q44453 cohort, from arithmetic the models already did.

Migrated from FUTURE.md (deleted 2026-11-24), section "Open, priced levers not yet built".
<!-- SECTION:DESCRIPTION:END -->

## Implementation notes

edges-2 (2026-12-17): built as a publish-time REPAIR per 17_seasonal_plan_locked "Build" 4, with the
declaration-free trigger (`numeric/tail_consistency.py`): a terminal run of at least 3 open-side bins under 2x
the min step is lifted to 3x by the smallest uniform mix (at most 3%), then the tail floors are re-applied.
Default on seasonal questions only (`TAIL_CONSISTENCY_REPAIR`). Replay on the shipped seasonal floors,
logistic 0.075 base: summer +0.028 [+0.001, +0.062], fall +0.034 [-0.007, +0.097] nats/q
(scripts/seasonal_floor_replay.py). The rationale-sigma variant in the description was not built.


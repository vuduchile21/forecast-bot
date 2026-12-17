---
id: TASK-21
title: Anchor-date discipline
status: Done
assignee: []
created_date: '2026-11-24 18:24'
labels:
  - priced-lever
  - prompts
  - numeric
dependencies: []
priority: medium
ordinal: 21000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
**Anchor-date discipline**: make a member state the date of the anchor it used. Weakened but not retired now that rendered values carry dates; do not quote q44553's +58 as an expected value.

Migrated from FUTURE.md (deleted 2026-11-24), section "Open, priced levers not yet built".
<!-- SECTION:DESCRIPTION:END -->

## Implementation notes

edges-2 (2026-12-17), 17_seasonal_plan_locked "Build" 6. Prompt half: `prompts._ANCHOR_DATE_RULE` (numeric and
binary) asks for "Anchor: <value> as of <YYYY-MM-DD> (<source>)". Deterministic half: `research/anchor_date.py`
checks the bundle's newest dated anchor line against the question's open date minus a cadence allowance (daily 7,
weekly 14, monthly 45, quarterly 120, annual 400, else 30 days) on numeric and tracker-binary questions; stale or
missing logs `ANCHOR_CHECK` and runs one targeted native search appended as "## Anchor refresh". Behind
`ANCHOR_DATE_CHECK_ENABLED`; never when benchmarking, on the fast path, in FLOOR, or under 240 s of budget.


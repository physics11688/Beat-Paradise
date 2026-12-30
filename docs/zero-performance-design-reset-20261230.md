# Performance development reset / decision ledger — 2026-12-30 JST

User feedback: repeated optimization has increased complexity without reaching zero frame gaps. Stop accumulating candidate mechanisms. The main branch (Claude v0.73, ceed296e8c3e819f7beaee53587cabbdbaed72a9 at inspection time) has not been modified by these experiments. Preserve its design and coordinate before changing main. 25 date-matched Codex zero branches existed at inspection; keep them as evidence, do not delete or merge them without reviewing ownership and results.

Measured complexity (simple count of inline JS function declarations; script characters excluding the huge inline authored song literal, not a cyclomatic-complexity metric):
- main: 85,578 chars, 118 functions
- compound experiment: 108,077 chars, 153 functions
- chart-worker experiment: 108,840 chars, 157 functions

The production candidate code grew by ~27% excluding chart data and ~33% in function declarations. Worker separation shrinks document bytes by removing data, but does not itself reduce implementation complexity. Do not adopt any branch simply because it reduces DOM, heap, startup, or has a green workflow.

## Rejected or not established
- Reusable score slots: 7 paired full songs, 17 -> 25 >25ms independent rAF gaps; 32 exact pixel comparisons; no zero candidate. Reject adoption.
- Full connected score strip: 21 -> 124 gaps; pixel threshold failure. Reject.
- External forced start/end GC: 18 -> 22 matched gaps, same number of zero individual trials, none consecutive. Browser-only diagnostic, not production.
- Other experimental branches remain evidence, not a cumulative architecture. The already launched chart-worker test (52706875315) should be read and logged, not automatically merged.

## Revised development approach
1. Rebase the investigation conceptually on the current main commit, not on the last experimental branch. Preserve scoring, rhythm, sound, UI and actual timing, with baseline tests initially outside production HTML.
2. Keep one canonical experimental implementation and one clear measurement harness rather than more independent branch chains. No additional production paths/flags or caches without evidence from isolated experiments.
3. Draw explicit responsibilities: audio clock, judgment state, rendering, chart data. No dependency from renderer into scoring. Establish regression tests before refactoring; remove dead experimental fallback paths only with behavioral proof. Avoid reorganizing merely to reduce line count.
4. Select one concrete measured bottleneck (e.g. no-input layout or GC), compare current main and a minimal modification under identical alternating repeats. If it fails, revert it rather than combine it with another approach. Report gap counts, worst gap, input timing, screenshot/geometry, audio sync and actual complexity delta.
5. Zero goal remains: repeated full songs, input/no-input, 4x/8x CPU, zero independent rAF intervals >25ms. Distinguish from physical display; measure real-device presentation separately when possible. Green CI is not the optimization criterion.

Do not claim the goal achieved. Do not merge into main without the user's permission.

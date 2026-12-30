# Performance reset (2026-12-30)

Base: Claude's v0.73 main, `ceed296e8c3e819f7beaee53587cabbdbaed72a9`.
This branch is the single ongoing experimental branch. Main is not modified.

Previous experiments accumulated production code without reproducing zero stalls.
Most recent worker/shard variant: seven paired full-song tests, 14 → 17 intervals
over 25 ms. No paired run achieved zero. The app shrank from 1,153,106 to 156,299
bytes but JS heap before gameplay increased in all seven pairs. Chart and
scheduler regressions passed; this is not a performance improvement.
Run: https://github.com/physics11688/Beat-Paradise/actions/runs/52706875315

## Method

- Do not change product code merely to investigate. Serve exact base HTML
  with one isolated test-only substitution per experiment. Every substitution
  must match exactly once; validate JavaScript before running.
- Control: base unchanged. Head-transform: move cursor with compositor
  translation instead of left; retain hit-ring coordinate.
- Scene-off: skip recurring dancer transforms only. Score-off: skip scrolling
  only. These intentionally alter visuals and are diagnostic, never release
  candidates. Do not adopt feature removal.
- Same Chrome, 390 × 844 DPR 2, hard chart, menu navigation, fresh browser per
  trial, silent duration-matched Web Audio backing (not an audio-quality test).
  ABBA/BAAB order per runner, 4× or 8× CDP throttling. Include all target hits
  from the first note and no-input full songs.
- Independent rAF probe, no frame wrappers or forced GC, typed sample arrays.
  Counts >25 ms during play through completion, and count-in separately.
  Record max gap, layout/script/task duration and heap/DOM counters.
  Each synthetic hit must score 1000; all targets judged, no extras.
  CDP metrics include the count-in and completion transition.
- Keep failed trials. Compare pairs and repeat before adopting any change.
  Regenerate the unchanged main control if main moves. Only minimal, proven
  replacement in existing functions may be promoted after geometry, visual and
  real-audio regression checks. Do not merge without authorization.

This is an attribution test, not a proof of zero dropped display frames on
physical devices. No explicit browser GC timing control is assumed.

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

## Cursor invariant (local verification)

Current `scoreSpacing` explicitly assigns each position to its corresponding
time. Therefore `scoreNotationBeat` is the identity map (up to floating point
roundoff), and `anchor + scoreNotationX*glyphScale - scoreX*glyphScale` is the
fixed anchor. Checked 100 songs, original plus four difficulty settings,
five viewport widths (220/320/390/768/1100), 5,469,700 positions at 1/16-beat
steps: maximum deviation 1.8189894035458565e-12 px, no invalid coordinates.
The fixed-cursor test case sets `left` once during `draw` and removes its
per-frame recomputation; hit rings continue using the same `head.style.left`.
If nonlinear notation spacing is reintroduced, restore or revise this
assumption (the geometry test must fail).

## First clean experiment — run 52708033051

All seven jobs, 28 full-song trials completed. Every synthetic hit scored
1000 (240/240 Electric Signal, 183/183 Turbo Quest); all targets judged, no
extra hits. No zero-gap trial. These are same-runner ABBA/BAAB comparisons;
runner-to-runner variability is substantial. Do not pool different controls.

| Condition | Baseline gaps, each trial | Intervention gaps, each trial | Baseline task sum (s) | Intervention task sum (s) |
| --- | ---: | ---: | ---: | ---: |
| Electric no input 8×, scene-off | 9, 8 | 14, 5 | 69.40 | 63.98 |
| Electric no input 8×, head-transform | 155, 239 | 139, 229 | 116.60 | 117.30 |
| Electric hits 4×, head-transform | 9, 5 | 5, 1 | 66.59 | 64.54 |
| Turbo hits 8×, head-transform | 186, 187 | 77, 186 | 47.83 | 41.83 |
| Electric no input 8×, score-off | 65, 50 | 36, 29 | 106.74 | 64.57 |
| Electric hits 8×, scene-off | 403, 355 | 338, 336 | 115.98 | 104.76 |
| Electric hits 8×, head-transform | 188, 239 | 168, 262 | 95.37 | 96.95 |

Score scrolling is the largest measured no-input load in this experiment.
Removing dancer movement cut layout counts substantially, but not no-input
gap counts. Moving the playhead to a compositor layer was inconsistent; not
adopted. Score-off/scene-off are not release candidates.

Run: https://github.com/physics11688/Beat-Paradise/actions/runs/52708033051

## Next isolated tests

- **head-fixed:** set cursor position at geometry construction; no new
  production state or subsystem. No changes to scoring or note geometry.
- **score-motion:** one linear Web Animation per visible score strip, started
  at the audio-derived position, drift corrected above 8 ms. Cancel on redraw
  and stop. No extra worker, timer loop, or virtualized renderer. Test-only
  substitution; no product change.
- Compare each independently to exact unchanged base; do not combine until
  repeatable gains are established. Dedicated sync tests sample computed
  score transform against the audio clock, before/after resizing, and check
  cursor position and animation cancellation on stop. Silent audio backing
  remains a limitation; physical audio/display sync is not established.

## Second clean experiment — run 52709645510

All 24 full-song trials and three separate sync checks passed. All synthetic targets in input trials scored 1000; no zero-gap trial.

| Condition | Control gaps | Candidate gaps | Control task sum (s) | Candidate task sum (s) |
| --- | ---: | ---: | ---: | ---: |
| electric-none-fixed | 222, 233 | 237, 231 | 124.10 | 121.43 |
| turbo-hits-motion | 198, 168 | 197, 185 | 47.57 | 40.68 |
| electric-none-motion | 303, 292 | 266, 284 | 139.80 | 98.76 |
| electric-hits-motion-4 | 3, 3 | 3, 3 | 58.94 | 46.24 |
| electric-hits-motion | 217, 262 | 22, 264 | 96.31 | 69.73 |
| electric-hits-fixed | 486, 495 | 476, 430 | 130.67 | 126.77 |

The score-motion case lowered main-thread task duration in each of its four pairs, but gap improvements were not repeatable (Turbo worsened; Electric 4× unchanged; Electric 8× hits varied 22 to 264). Head-fixed eliminated a provably redundant calculation but did not produce reliable gap reduction. Neither is promoted to production yet.

Separate CPU1× short sync checks (silent duration-matched audio): control max phase 0.799 ms, score-motion 0.581 ms, head-fixed 0.501 ms; zero cursor error; 306→346px resize, stop succeeds. Linear start-to-end score transform differs from original by at most 7.28e-12px across the 5,469,700 coordinate samples. This is mathematical/DOM-clock equivalence, not physical display/audio measurement.

Run: https://github.com/physics11688/Beat-Paradise/actions/runs/52709645510

## Third clean experiment

Isolate judgment ink (`marks-off`) and HUD feedback (`hud-off`) independently, retaining the core hit/miss logic. Compare each to unchanged main. Separate trace runs (not counted as lean timing tests) correlate long intervals with main-thread GC, paint, layout, script/task events; overlap is not proof of cause. Also exercise the actual repository MP3 backing and existing decode-offset calibration in dedicated score/audio-clock sync tests for both songs. Keep all tests on the same branch; still no production changes.

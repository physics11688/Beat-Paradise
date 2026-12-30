# 2026-12-30 zero-gap cause isolation

Goal: complete song, hits and no input, independent rAF interval >25 ms = 0, unchanged score and audio timing. Do not merge to main yet. CPU throttle is Chromium simulation, not actual presentation timing.

## Ablation (run 52678521497)
- 36 s Turbo Quest, hard, 8x throttle. Correct scores in all hit tests.
- HUD disabled: 52.4 ms callback gap, MajorGC 40.8 ms; tap/feedback audio disabled: 67.4 ms gap, MajorGC 59.0 ms; mark disabled: 45.6 ms gap, MajorGC 38.8 ms; score scroll and mark disabled: 66.8 ms gap, MajorGC 53.2 ms; no input: 53.9 ms gap, MajorGC 42.9 ms. These gaps were around 26–27 s, and the trace included V8.GCFinalizeMCReduceMemory and embedder tracing. GC is observed, not just inferred.
- Control-first runs typically had 2 initial documents, second variant trials 6; order/startup confound matters. No-input standalone traces still had two gaps with MajorGC. Do not claim that any subsystem is exonerated or that 6 documents alone cause GC.
- Sampled allocation: no input ~2.13 MB, input ~2.66 MB. Highest stack self-size samples were syncScoreMotion, audioAt, playWakeDelay, mountScoreWindow. Heap sampling is a diagnostic, not the pass/fail timing gate.

## Reuse + bounded clock resync (run 52698669316)
- Reuse preview SVG between starts/stops/retries; parse score in one batch; score layout identity allows stationary playhead; check compositor clock correction at 100 ms intervals.
- Paired lean gaps baseline/candidate: Turbo 1/1, 3/4; Electric hits (8x) 2/1, 2/1; no input (8x) 1/1, 2/1; Electric hits (4x) 1/1. Total 12/10; worst 59.4/50.9 ms. None met strict zero; no promotion.
- All lean scoring correct (182 or 239 timed hits per full song, no extras); 100 charts/all levels, 347700 geometry positions and idle/synchronization regressions passed. Candidate clock comparison max 0.137 ms; a forced 180 ms main-thread block yielded 9 distinct moving score captures (compositor, not physical panel). 15 seconds natural no-input rAF 0 gaps, max 22.3 ms.
- Heap samples baseline/candidate ~2.64/2.48 MB input and 2.06/1.97 MB no input. Nodes at six-document starts decreased ~93; initial docs remained 6. The score XML parsing change alone did not remove delayed memory reduction.
- Next isolate pre-count-in GC only with CDP as diagnostic, not production. Remove runtime parse documents for static scene and trusted score glyph markup, compare with previous branch under alternate-order tests. Keep actual user visual presentation and correctness.

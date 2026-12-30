# Idle work and compositor investigation — 2026-12-30

Parent candidate: `61fc1bac0d81d07123c09c5c7e1b7d0704db3f7e`, not main. Do not merge this experiment until the zero-gap gate passes and real-device testing is done. Claude's branches are untouched.

## Changes
- Home/help/select/ready/result screens stop recurring Gamepad API timers. Connection/disconnection, visibility, startup and settings events wake discovery; settings retains polling for discovery/binding. In play/calibration only exposed controllers enable recurring polling, preserving 4 ms input sampling. With no controller, connection events wake the scanner. Physical gamepad/Safari verification remains necessary.
- Open PCM IndexedDB on demand rather than on app startup. Preserve cache semantics.
- Track scheduled Web Audio sources through their ended events. Suspend AudioContext after the last source ends plus a short idle guard (150 ms). Start/calibration/audio-test guard against suspension during setup; new user gesture resumes. Preserve final backing tail and victory tones.
- Latency mode moves the existing compact SVG strip with a browser document-timeline linear transform animation, anchored to the audible clock via the existing audioAt() mapping. Resync origin when it differs by more than 3 ms, rebuild on tile changes, stop at the safe mounted window boundary; fallback for unsupported APIs and normal visual mode. No changes to note data, hit timing, corrections, input scoring, sound generation, or fixed staff geometry. Main-thread judgment/HUD still require the main thread.

## Independent idle and forced-stall tests (headless Chromium, 390×844, DPR 2, 8x CPU)
The test measures actual captured score-region pixel hashes with CDP Page.startScreencast, not getComputedStyle-only or synthetic requestAnimationFrame extrapolation. Samples strictly inside the intentional 180 ms spin interval, excluding 16 ms of startup and 8 ms of exit. Screencast is a compositor-image proxy, not a physical-display measurement.

| Run | Home polls in 3 s (old → new) | Script duration (ms) | Captured distinct score frames during main-thread stall | Max scroll/audio discrepancy (20 samples) |
|---|---:|---:|---:|---:|
| [52670609183](https://github.com/physics11688/Beat-Paradise/actions/runs/52670609183) | 12 → 0 | 0.284 → 0 | 0 → 9 | 2.802 → 0.120 ms |
| [52670911101](https://github.com/physics11688/Beat-Paradise/actions/runs/52670911101) | 11 → 0 | 7.102 → 0 | 1 → 10 | 2.403 → 0.120 ms |

Both runs passed 100 authored song / all-level data round-trip, 347,700 notation-geometry positions, input/pad binding/visibility state tests, mock audio lifetime assertions and real Chrome tail/suspend/restart/direct-test checks. Candidate's idle AudioContext suspended after natural tail (baseline kept running). Candidate did not open PCM DB on home. Playback uses silent decoded accompaniment for benchmarking rather than fetching music.

## Strict gate (25 ms rAF callback interval; not a physical-display measurement)

| Track | CPU | Compositor v1 gaps >25 ms | v2 (disconnected pad scans removed) gaps >25 ms | v2 worst gap | v2 points | v2 pad polls |
|---|---:|---:|---:|---:|---:|---:|
| Electric Signal | 4x | 1 | 0 | 22.3 ms | 239,000 | 0 |
| Electric Signal #1 | 8x | 2 | 3 | 49.0 ms | 239,000 | 0 |
| Electric Signal #2 | 8x | 6 | 2 | 41.2 ms | 239,000 | 0 |
| Turbo Quest #1 | 8x | 4 | 4 | 63.1 ms | 182,000 | 0 |
| Turbo Quest #2 | 8x | 1 | 1 | 44.8 ms | 182,000 | 0 |

All five playbacks in both runs scored every scheduled hit with no extras. The same strict gate still fails for all four 8x runs in v2. The old app performed 331–759 disconnected-pad polls during full playback; v2 performed zero. The forced-stall compositor result is repeatable, but does not imply that all visible dropped frames are eliminated or that UI hit feedback survives a main-thread pause. Do not relax the 25 ms threshold. Do not claim real iPhone results: only hosted Chromium was used.

Next: measure compositor-submission or actual screen frame timestamps independently of main-thread rAF through an uninterrupted full song, including no-input periods and tile changes, then compare on Safari/iPhone. Continue investigating residual main-thread stalls and GC/paint scheduling without changing hit timing. Consider event-driven HUD updates only if an independent frame probe is retained so skipped callbacks cannot be mistaken for successful rendering.

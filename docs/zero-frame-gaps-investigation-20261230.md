# Zero-gap investigation: event-driven scheduling, GC and controls — 2026-12-30

Best current experimental code: `c3002ac38f2cad159b2f73a4b0cfca90dae0bd81` on `codex/reuse-zero-20261230`. No merge to main; maintain all prior score/audio correctness. The remaining strict acceptance objective is zero independent rAF intervals >25ms on repeated full-song trials (input and no-input, 4x and 8x), and actual presentation verification on a real device. Neither a single passing run, nor purely moving compositor pixels, nor a green functional test is a complete-zero claim.

## Tested architecture
- Parent `3520c6e7290d1f0c38918cc5af2e6db4f0f3e8a2` has idle Gamepad/AudioContext improvements and audio-clock-based compositor score animation.
- Event-driven branch `codex/event-driven-zero-20261230`: wake game JS at input/visual deadline, retain immediate next rAF for hit/miss/HUD, count-in and normal/demo rendering; retain audio clock and safe score-window resync; independent rAF probe is not the game's intentionally sparse frame callback. 15 s no-input game wake count 899→467, 0 gaps >25 ms in both. [Instrumented CI 52675305851](https://github.com/physics11688/Beat-Paradise/actions/runs/52675305851). All 5 candidate scoring tests passed, zero gap gate failed all 5.
- [Trace 52675661229](https://github.com/physics11688/Beat-Paradise/actions/runs/52675661229): in candidate Turbo trace all three >25 ms independent callback gaps overlapped MajorGC (11.55, 14.91, 14.77 ms); baseline two gaps overlapped BeginMainFrame/layout/paint. Trace recorded ~100 MB per run, adds overhead; timing should not be compared as uninstrumented.
- [Audio node reservation 52676139641](https://github.com/physics11688/Beat-Paradise/actions/runs/52676139641): 382/501 runtime BufferSource creations → 0 in all candidates; GC and worst 8x Electric gaps remained. Rejected for adoption, corrected mock setup locally and documented at [preallocation report](https://github.com/physics11688/Beat-Paradise/blob/codex/preload-audio-zero-20261230/docs/preallocation-zero-investigation-20261230.md). No change to default engine.
- [Controls and opt-in Worklet 52676617590](https://github.com/physics11688/Beat-Paradise/actions/runs/52676617590): on empty page 2 gaps (34.4 ms max), silent AudioContext only 2 (29.4 ms), trivial compositor animation + silent AudioContext 1 (56.6 ms near startup). Plain browser scheduler can gap without any game; the repeatedly observed ~26 s game gap was not observed at that same time in these controls. Opt-in Worklet still had 1/1 Turbo, 3/3 Electric gaps, including 26 s region. Do not change audio engine on this evidence.
- [Lean independent CI 52677046945](https://github.com/physics11688/Beat-Paradise/actions/runs/52677046945): remove app frame/hit/scroll/HUD wrappers and unrelated periodic timer probe; unchanged >25ms threshold, full song, same intended input timestamps and exact score/done/extra assertions. No-input full run catches background gameplay overhead including misses. Results:
| Build | Song | CPU | Input | Gaps | Max |
|---|---|---:|---|---:|---:|
| candidate | Electric Signal | 8x | none | 2 | 37.6 ms |
| baseline | Electric Signal | 8x | none | 2 | 38.6 ms |
| candidate | Electric Signal | 8x | hits | 1 | 38.2 ms |
| candidate | Electric Signal | 4x | hits | 0 | 23.8 ms |
| candidate | Electric Signal | 8x | none | 1 | 29.4 ms |
| baseline | Electric Signal | 8x | hits | 2 | 35.2 ms |
| candidate | Turbo Quest | 8x | hits | 1 | 29.1 ms |
| candidate | Electric Signal | 8x | hits | 10 | 53.5 ms |
| candidate | Turbo Quest | 8x | hits | 1 | 25.9 ms |

## Reusable objects candidate
Fixed-size reusable input diagnostics (512), judgment visuals (64 with safe overflow), miss scratch list, skip redundant SVG marks on remount, remove fallback latency array allocation. No modifications to audible signal, tempo, input correction, hit score calculation, note data or animation timing. Full state/geometry local and hosted unit tests passed, 100 authored songs and all levels / 347,700 positions. Input buffer ordering and overflow/clearing tested; no hidden benchmark exceptions.

[Run 52677543891](https://github.com/physics11688/Beat-Paradise/actions/runs/52677543891) — lean gate:
| Build | Song | CPU | Input | Gaps >25 ms | Worst | Points |
|---|---|---:|---|---:|---:|---:|
| candidate | Electric Signal | 8x | hits | 3 | 71.0 ms | 239,000 |
| candidate | Turbo Quest | 8x | hits | 1 | 29.2 ms | 182,000 |
| candidate | Electric Signal | 8x | hits | 1 | 25.1 ms | 239,000 |
| candidate | Electric Signal | 8x | none | 0 | 24.5 ms | 0 |
| candidate | Turbo Quest | 8x | hits | 1 | 26.8 ms | 182,000 |
| candidate | Electric Signal | 8x | none | 1 | 31.8 ms | 0 |
| baseline | Electric Signal | 8x | hits | 4 | 54.9 ms | 239,000 |
| candidate | Electric Signal | 4x | hits | 0 | 20.3 ms | 239,000 |
| baseline | Electric Signal | 8x | none | 1 | 38.2 ms | 0 |

Every scheduled hit scored 1000, no extras, all targets concluded, and full songs completed. Candidate: 2 of 7 lean trials passed (4x hits and one 8x no-input); other 5 fail. One 8x Electric input trial missed threshold by 0.1 ms, a separate trial peaked at 71 ms. The more heavily instrumented Turbo trial failed 5 gaps, max 57.2 ms, 182,000 points and visual mark p95 8.3 ms. No consistent improvement of worst case established.

Hosted regression succeeded. Idle 0 polls and context suspension/resumption passed, no audio tail truncation. 180–182 ms deliberate main-thread stall: 10 distinct captured score changes on both parent/candidate. Normal 15 s no-input candidate 463 game wakes / 899 independent callbacks; 0 >25ms callback gaps, vs parent 1. Captured pixels (CDP screencast) changed 787 times in both, with 107/109 capture gaps >25 ms, so capture delivery itself is not a reliable physical-presentation metric. Candidate clock discrepancy max 0.066 ms (20 early samples); physical audio-output latency unmeasured.

## Decision
Keep the reusable-object branch as a fully tested **experiment**; all zero-gap thresholds remain hard failures; no main merge. Neither the preallocation experiment nor Worklet test established reproducible complete zero. Actual Safari/iPhone display and audio-output clock/latency have not been tested. Need hardware-presented frame timestamps and controlled isolated browser/device measurements, correlate with GC/layout trace while real score remains visible, then continue rate/paint/GC optimizations. Do not misrepresent an empty-page scheduler gap as application frame failure or a callback pass as verified physical presentation. Do not change timing/score or lower visual refresh rate to pass the benchmark.

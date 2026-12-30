# Mobile performance investigation — 2026-12-30

## Scope / non-merge condition

The stable branch `main` (v0.73, `ceed296e`) and Claude's commits were not modified. This work starts from the previous low-latency SVG candidate `14b804923184e11cee1e1b19f4bb166935301498`. PR #4 is still a draft. Do not merge an experiment merely because a comparison workflow is green; correctness asserted in comparison workflows is not the zero-frame-gap target.

All runs use headless Chromium, 390×844 CSS px, DPR 2, CPU throttling at 4x/8x, a silent decoded accompaniment, and synthetic hits stamped with intended event times. The >25 ms `requestAnimationFrame` callback interval is a proxy for a dropped frame, not a hardware display measurement. The 78 s Electric Signal (hard) test covers the full 40-bar track (239 scheduled hits; the first target is deliberately outside the stimulus window). Turbo Quest (hard) is the densest chart by hit rate (225.0522 BPM, 183 targets in 34.125 s; 182 scheduled).

## Experiments and outcomes

All counts below are paired baseline → candidate; repeated 8x runs use counterbalanced execution order on separate hosted runners.

| Candidate | 4x Electric | 8x Electric (two pairs) | 8x Turbo | Actions |
|---|---:|---:|---:|---|
| Full pre-raster score | 0→2 | 4→2076, 2→416 | — | [52662857397](https://github.com/physics11688/Beat-Paradise/actions/runs/52662857397) |
| Bounded pre-raster score | 0→0 | 2→4, 2→4 | — | [52663298799](https://github.com/physics11688/Beat-Paradise/actions/runs/52663298799) |
| Compact SVG + runtime chart packing | 0→0 | 9→5, 3→5 | — | [52663897100](https://github.com/physics11688/Beat-Paradise/actions/runs/52663897100) |
| Compact SVG + direct lazy chart parsing | 0→0 | 1→4, 0→1 | — | [52664208966](https://github.com/physics11688/Beat-Paradise/actions/runs/52664208966) |
| Lazy chart + pre-rendered combo chime | 0→0 | 0→0, 2→2 | — | [52664555106](https://github.com/physics11688/Beat-Paradise/actions/runs/52664555106) |
| Composited pad visual states | 0→0 | 5→4, 1→3 | 7→4 | [52664899727](https://github.com/physics11688/Beat-Paradise/actions/runs/52664899727) |
| Stagger ancillary HUD paint | 0→0 | 7→4, 4→1 | 1→1 | [52665359989](https://github.com/physics11688/Beat-Paradise/actions/runs/52665359989) |

Full raster and bounded raster are rejected: despite pre-preparation and unchanged glyph coordinates, render/compositor cost and memory increase. Full raster consumes about 24.36 MB at DPR 2 and 54.82 MB at DPR 3 for this chart. Do not repeat bulk raster as a performance assumption.

## Trace findings

[Trace and blank-page reference, run 52663069810](https://github.com/physics11688/Beat-Paradise/actions/runs/52663069810): baseline game had 7 gaps >25 ms. Two gaps (near 17.136 s and 35.184 s) overlapped MajorGC / V8 mark-compact events (14.11 and 8.43 ms). Other gaps overlap BeginMainFrame, Layout, Paint and/or commit; tracing adds overhead, so this is diagnostic rather than a quantitative comparison. An otherwise empty page had 2 intervals >25 ms, one >50 ms (max 64 ms), even without game code. Shared-runner/OS/browser scheduling is not a deterministic zero environment.

## Verified retained improvements

- Keep score as SVG with moving ink only, static staff layer, one-bar overscan. All 100 songs × 4 difficulties × 5 screen widths, 347,700 forward/backward scroll positions and score restoration tests passed. Peak mobile mounted bars 7→5. Conservative glyph element estimate 78,672→57,036 (400 charts total; no claim about actual FPS). Chromium visible-note geometry audit max CSS-coordinate deviation 0.003235 px.
- Authoring catalog remains byte-for-byte identical in its one-line JSON literal for tools/composer_ai.py. A non-invoked catalog function stores authored JSON; select only requested chart data by slicing JSON values, parsing metadata and one chart. All 100 authored default charts and every level exactly round-trip in the regression suite. Pre-play JS heap for 8x paired lazy tests: 14.36→3.22 MB and 14.34→3.31 MB; heap is only JS heap, not whole browser RSS.
- The source of the tap sound, timing calculation, hit/miss scoring, and notation generator stays unchanged. Combo chime uses the original synthTone oscillator/gain settings, pre-rendered before audio clock starts. Offline comparison against the old time-shifted chime at 48kHz (three pitches) passed relative RMS error <=0.002; fallback preserves original oscillator scheduling. 
- Pad opacity/transform layers in latency mode, and stagger the ancillary HUD (points/combo/rank/hype, progress and decorative windows) away from the immediate input frame. Input judgment/mark/pad, tap audio, and groove audio are immediate. Actual score counters are not delayed. HUD display delay p95 17.4–18.3 ms, measured max 25.4 ms in comparison. Normal visual mode retains its synchronous update.
- Staggered 8x Electric: synthetic delivery p95 11.87→10.26 ms and 8.59→8.27 ms. All 239 scheduled hits scored 239,000 with zero extras. Turbo: 182,000 from 182 scheduled hits. No need to modify the beat grid, timing correction, or tempo.

## Strict acceptance

The branch `codex/mobile-perf-zero-gate-20261230` uses the staggered candidate and a hard CI gate that fails if **any** measured frame interval exceeds 25 ms. Tests include 4x Electric Signal and two separate 8x runs each of Electric Signal and Turbo Quest. [Gate run 52665873579](https://github.com/physics11688/Beat-Paradise/actions/runs/52665873579). 

The strict run completed: **2 of 5 jobs passed; 3 failed the zero-gap assertion**, not the functional score assertions.

| Track / CPU | Frame gaps >25 ms | Worst interval | Points | Result |
|---|---:|---:|---:|---|
| Electric Signal / 4x | 0 | 20.4 ms | 239,000 | PASS |
| Electric Signal / 8x #1 | 3 | 28.6 ms | 239,000 | FAIL |
| Electric Signal / 8x #2 | 2 | 32.7 ms | 239,000 | FAIL |
| Turbo Quest / 8x #1 | 1 | 27.5 ms | 182,000 | FAIL |
| Turbo Quest / 8x #2 | 0 | 24.8 ms | 182,000 | PASS |

All five runs delivered every scheduled input, no extras, no >50 ms frame intervals. Test code deliberately exits nonzero if any >25 ms interval occurs. **Do not merge yet.** The candidate reaches zero in individual severe-CPU runs and consistently in the observed 4x runs, but does not establish repeatable zero at 8x.

Next: capture compositor presentation / dropped-frame measurements on the candidate separately from callback gaps, compare actual Safari/device timing rather than claiming that hosted scheduler noise equals visible stutter, and investigate late remaining layout/paint/GC/scheduling events without modifying audio-clock accuracy. The zero threshold is retained. No iPhone hardware tests, physical controller input, or actual audio-output timing were performed. Preserve Claude's concurrent work and review before any integration.

# Mobile performance: zero >25 ms frame gaps (2026-12-30)

Candidate branch: `codex/mobile-perf-zero-fx-20261230`; tested commit `14b804923184e11cee1e1b19f4bb166935301498`.
Baseline: safe full chart preload commit `235f134f012e85d103321c2e7982fc3b752b9c40` (not main).
Do not merge without reviewing concurrent Claude changes.

## Design
- Keep full selected-chart preparation outside gameplay, bounded mounted score window, chart data and audio/hit/miss code.
- Default to low-latency mode unless the user has explicitly saved normal mode; expose the existing checkbox so full presentation remains selectable.
- In low latency, keep notation marks, judgment text, combo/score, pad highlight, count-in and audio; skip in-game decorative pop/ripple/ring/dancer motion. Preserve non-low-latency effects.
- Move playhead using compositor-friendly transform, cache coordinates, and round to 0.001 CSS px (max 0.0005 px difference).
- Avoid redundant HUD text/style writes; update progress every 125 ms rather than 80 ms; update the hype fraction by transform in latency mode.

## Reproduction and scope
GitHub Actions [short comparison](https://github.com/physics11688/Beat-Paradise/actions/runs/52652029142).
Headless Chromium, 390×844 CSS px, DPR 2, 4x and 8x CPU throttling. Electric Signal (hard), 40 bars, BPM 125.0018, 240 targets. 18 s × 3 trials per build per CPU rate. Both versions use a silent predecoded accompaniment; real game frame, score, hit, miss, and tap sound code. Synthetic hits have intended event timestamps and actual JS timer delivery delays recorded separately. A >25 ms interval between requestAnimationFrame callbacks is the defined test proxy for dropped frames, not a physical display measurement. No real iPhone/audio/MIDI/controller end-to-end validation. 
Local Node geometry/regression tests pass: 400 charts, 5 widths, 347,700 positions; score position/window/mark/miss cutoff/pad polling/binding/visibility checks.

## Short runs
| CPU limit | Safe full preload gaps >25 ms | New gaps >25 ms |
|---|---:|---:|
| 4x | 0, 0, 0 | 0, 0, 0 |
| 8x | 4, 2, 1 | 0, 0, 0 |

Every trial had 55 synthetic hits, 55,000 points, zero extra hits (the first chart target was outside the timer window; the same for both builds).
8x medians:
| Metric | Safe full preload | New |
|---|---:|---:|
| rAF JS call p95 | 6.7 ms | 0.9 ms |
| Inter-frame p99 | 21.1 ms | 18.2 ms |
| Hit processing p95 | 2 ms | 1.8 ms |
| Synthetic delivery p95 | 12.33 ms | 11.41 ms |
| Timer probe p99 | 19.9 ms | 11.2 ms |
| Layout time (18s total) | 473.86 ms | 192.96 ms |
| Style recalc time (18s total) | 904.60 ms | 266.04 ms |
| Main-thread task time (18s total) | 6732.52 ms | 4272.98 ms |
| Initial draw | 127.4 ms | 125.9 ms |

The candidate was at zero in all six short runs. Worst new frame interval 24.3 ms at 8x, so remaining headroom is limited; this is not a guarantee of zero on other devices or songs.

## Extended run (75.5 seconds)
[Actions run](https://github.com/physics11688/Beat-Paradise/actions/runs/52652546042). Same chart and setup, one repeat per CPU rate (nearly all of the 76.8s chart).

| CPU limit | Frame gaps >25ms | Max gap | rAF JS p95 | Synthetic hit points |
|---|---:|---:|---:|---:|
| 4x | 0 | 21.8 ms | 0.4 ms | 235000 |
| 8x | 3 | 49.5 ms | 0.7 ms | 235000 |

All 235 scheduled hits were received with 235,000 points each and zero extra hits. At 8x, 3 gaps of 35.6, 49.5 and 31.5 ms remained; the immediately preceding gameplay JS callbacks lasted 0.7, 0 and 2.5 ms. The remaining delays cannot be attributed solely to gameplay JS, and browser rendering/host scheduling is possible but not proven. The 18s zero target was met, but the extended 8x target was not. 

## Second candidate (experimental)
Branch `codex/mobile-perf-zero-fx2-20261230` commit `463421ad69faee143db863b81c2581f5197daa8a`. Further isolate layout/paint invalidation, promote pad and hype transforms during gameplay, predefine score-mark typography and avoid reapplying identical mark colors/symbols, skip decorative window lighting updates and extend progress update interval to 250ms. The hit, miss, score-position and audio logic remains unchanged. Local 400-chart geometry/regression suite passed again.

[Independent 8x long test repeats](https://github.com/physics11688/Beat-Paradise/actions/runs/52653331621), 75.5 seconds each:

| Repeat | Frame gaps >25 ms | Max gap | rAF JS p95 | Synthetic delivery p95 | Points |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 24.5 ms | 0.8 ms | 8.56 ms | 235000 |
| 2 | 4 | 35.6 ms | 0.8 ms | 9.73 ms | 235000 |

Both delivered 235/235 hits, zero extras. One long run achieved zero, the other did not. The second candidate does not demonstrate a reproducible improvement over the first. The first candidate is the conservative recommended starting point (more decorative feedback, six verified short runs at zero, 4x long zero). Keep the second as an experiment. A stricter zero goal requires investigating recurring browser/compositor/scheduling latency, for example isolating rasterization when changing score windows and measuring actual Safari / device performance. Do not interpret simulated event-time results as actual physical input latency. No changes merged into main or Claude's work.

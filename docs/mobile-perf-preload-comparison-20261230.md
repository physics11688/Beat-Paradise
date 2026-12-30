# Score preloading vs. bounded lookahead — 2026-12-30 JST

Player input latency and gameplay stability are higher priority than launch speed and memory.
No main or PR #4 changes. All candidate branches are independent of Claude's work.

## Builds
- Prepared full (existing): 96db17ccc34a6da0563869fd2cac66a803f404ae
- Bulk full: 85e142ad4a05e664d123321fc1dc551b4d713fc2 — one detached SVG parse for all measures, skip hidden draw and reuse layout.
- Bounded: 602d31a1a5992c81c5e479cd4ecba8e66a210ae7 — current window + 3 ahead/1 behind, single-bar idle preparation, synchronous fallback to avoid missing notation.
- Conservative safe full: 235f134f012e85d103321c2e7982fc3b752b9c40 — only skip hidden draw, reuse layout and prepare before scheduling audio; exact prior per-frame mount/position/hit code.

## Test 1
[Actions run 52644863185](https://github.com/physics11688/Beat-Paradise/actions/runs/52644863185)
Chrome 159 hosted, 390×844 CSS pixels, DPR 2, Electric Signal / hard, 18 sec, 3 repeats per build and CPU rate; rotated order, silent predecoded backing, synthetic scheduled hit calls. 55 hits and 55,000 points, no extra hits in all 18 runs. Local geometry PASS: 400 charts × 5 widths, 347700 positions, marks, fixed bound; bounded simulated forward sweeps with idle callbacks have zero fallback.

### 4x CPU
| Build | initial draw ms | scheduled hit p95 ms | probe p95 ms | >25ms gaps | mount max ms | DOM nodes | cache peak bars | idle builds | fallback builds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prepared | 110.7 | 7.04 | 7 | 0 | 1.4 | 4387 | 40 | 0 | 0 |
| bulk_full | 74.9 | 7.22 | 6.6 | 0 | 1.2 | 4370 | 40 | 0 | 0 |
| bounded | 44.3 | 7.98 | 7.4 | 0 | 1.5 | 2607 | 10 | 11 | 0 |

### 8x CPU
| Build | initial draw ms | scheduled hit p95 ms | probe p95 ms | >25ms gaps | mount max ms | DOM nodes | cache peak bars | idle builds | fallback builds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prepared | 234.6 | 8.61 | 11 | 5 | 2.3 | 4387 | 40 | 0 | 0 |
| bulk_full | 139.8 | 10.18 | 11.2 | 6 | 2.6 | 4370 | 40 | 0 | 0 |
| bounded | 89.6 | 12.77 | 10.1 | 3 | 2 | 2705 | 10 | 11 | 0 |

Bounded: 10 vs 40 cached bars (75% reduction), 89.6 vs 234.6ms initial draw, zero fallback in all 6 browser trials. But 8x scheduled hit P95 worsens from 8.61 to 12.77ms, even though >25ms gaps decrease from 5 to 3. Do not enable bounded as the default in a timing-critical game based on these results. Actual hit delivery varies with shared-runner load and is not physical input or touch-to-audible latency. Full preload is the safer choice. DOM counters represent node counts, not measured bytes; "mount max" is median of per-trial JS maxima, not pure paint duration.

## Test 2: conservative full preload
[Actions run 52645818957](https://github.com/physics11688/Beat-Paradise/actions/runs/52645818957)
Same chart, 18 sec, 8x CPU, 3 repeats per build, 55 hits and 55000 points in all 6 runs. Same local geometry tests PASS. Existing frame, scroll/mount, scoring and audio paths unchanged; only pre-play selection/layout/preparation logic differs.

| Build | initial draw ms | scheduled hit p95 ms | probe p95 ms | >25ms gaps | >50ms gaps | mount max ms | task ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prepared | 224.3 | 10.03 | 11.1 | 5 | 1 | 2.2 | 6950.62 |
| safe | 156.6 | 9.65 | 11.7 | 5 | 0 | 2.9 | 7202.56 |

Safe full reduces initial draw by 30.2% (224.3 → 156.6 ms), with same median >25ms gaps and comparable scheduled hit P95 (10.03 → 9.65ms). Other metrics vary slightly, including probe P95 (11.1 → 11.7ms) and task duration (6950.62 → 7202.56ms); small samples do not demonstrate universal equivalence or faster gameplay. No speculative DOM work while playing. Recommend safe full preload after Safari/device verification. No merge, no actual iPhone or physical pad test. Total 24 browser trials across both experiments.

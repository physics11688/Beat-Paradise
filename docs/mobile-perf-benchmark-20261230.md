# Mobile performance: independent CPU-throttled Chromium benchmark
2026-12-30 JST. No main or PR #4 code modifications. Reproducible benchmark script: `tests/mobile-perf-browser.cjs`.

## Method
Hosted GitHub runner, Chrome 159.0.8154.58, 390×844 CSS px, DPR 2, mobile/touch emulation, Electric Signal / hard, 12 seconds of real game loop after count-in, 3 trials/build, rotated order; silent predecoded accompaniment to remove downloads/decoding. Direct scheduled hit calls with recorded intended timestamp, **not** hardware or touch-to-audible latency. 37 scheduled inputs per trial; all 37 recorded, 37000 points, 0 extra. 3 builds pinned: v073 ceed296e8c3e819f7beaee53587cabbdbaed72a9; virtual 6260d84deeb5a688a9d91be3a3fd83f06b9d8689; no_virtual c8d458ad3471deaa2f013767f20ace2295c1f0d3.

## CPU 4x
[Actions run](https://github.com/physics11688/Beat-Paradise/actions/runs/52639954892)
Medians of 3 trials:
| Build | gaps >25ms | gaps >50ms | gap P99 ms | task ms | synthetic timer delivery P95 ms | hit JS P95 ms | polls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v073 | 1 | 0 | 20.1 | 5240.19 | 9.04 | 1.3 | 1963 |
| virtual | 0 | 0 | 17.5 | 2876.47 | 3.14 | 1 | 119 |
| no_virtual | 1 | 0 | 19.8 | 5125.96 | 5.02 | 1 | 119 |

## CPU 8x
[Actions run](https://github.com/physics11688/Beat-Paradise/actions/runs/52640510334)
Medians of 3 trials:
| Build | gaps >25ms | gaps >50ms | gap P99 ms | task ms | synthetic timer delivery P95 ms | hit JS P95 ms | polls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v073 | 43 | 0 | 38.5 | 8764.32 | 16.62 | 2.2 | 978 |
| virtual | 5 | 0 | 23.4 | 5117.12 | 20.37 | 2.2 | 118 |
| no_virtual | 40 | 1 | 36.1 | 8121.88 | 15.26 | 2.6 | 112 |

### Per-trial >25 ms gaps
- 4x: v073 [1, 0, 3]; virtual [0, 0, 0]; no_virtual [1, 0, 3]
- 8x: v073 [43, 43, 42]; virtual [5, 4, 6]; no_virtual [38, 40, 40]

## Interpretation
Under these conditions PR #4 was better for frame stability (8x: 43 → 5 gaps, 88.4% reduction) and overall main-thread TaskDuration (8764 → 5117 ms, 41.6% reduction). Without virtualization the 8x result is 40 gaps, so virtualization gives the large frame-side benefit in this particular dense-score test. However, at 8x synthetic timer delivery P95 was **worse** (16.62 → 20.37 ms); this is an input-side warning, despite equal simulated scores. PR score-window update also had higher maximum scroll JS time. Claude's reported regression has not been reproduced in this benchmark, not disproved: different chart, hardware, real audio, benchmark duration/CPU load and browser can change results. Do not automatically merge. Investigate timer deliveries around remounts and repeat Claude's exact scenario before selecting the renderer. Do not treat CDP TaskDuration as paint-only duration or as actual iPhone latency.

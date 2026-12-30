# Prepared score renderer (2026-12-30 JST)

## Scope
Based on PR #4 exact revision 6260d84deeb5a688a9d91be3a3fd83f06b9d8689.
Prepared candidate 96db17ccc34a6da0563869fd2cac66a803f404ae. No changes to main or PR #4.
Prebuild one chart's SVG groups and barlines; reuse detached nodes; fixed-size SVG surface with stable staff; preserve score coordinates, glyphs, hits, direct audio, polling. Preview pool reused if layout matches. No per-scroll creation or parsing of note SVG. Trade-off: additional detached DOM and upfront work.

## Tests
Local: `node tests/mobile-perf.cjs` PASS — all 400 charts, 5 viewport widths, 347700 positions, visible range, world position, playhead, note marks, no SVG creation during scroll, preview cache reuse, score state reset; existing miss and pad tests.

Browser: [actions run 52642409046](https://github.com/physics11688/Beat-Paradise/actions/runs/52642409046). Hosted Chromium 159, 390×844 CSS pixels, DPR 2, Electric Signal / hard, 12 sec per trial, silent predecoded backing, 4 repeats per revision per CPU rate in rotated order (16 trials). Real game loop; 37 scheduled hit() calls, 37000 points in all 16 trials. Independent timers at 29ms intervals. All displayed metrics are medians across trials; "mount max" is median of per-trial maximum mount-associated scroll JS time, not paint duration. "hit timer" is scheduling slippage of simulated hits, not hardware or touch-to-sound delay. DOM node count is CDP counter, not bytes.

## 4x CPU
| Build | hit timer p95 ms | probe p95 ms | hit JS p95 ms | mount max ms | gaps >25ms | gap p99 ms | task ms | initial draw ms | DOM nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| virtual | 8.38 | 7.3 | 1.2 | 3.7 | 0 | 17.6 | 3289.59 | 47.85 | 2206 |
| prepared | 7.51 | 7.25 | 1.15 | 1 | 0 | 17.5 | 3108.09 | 114.15 | 4357 |

## 8x CPU
| Build | hit timer p95 ms | probe p95 ms | hit JS p95 ms | mount max ms | gaps >25ms | gap p99 ms | task ms | initial draw ms | DOM nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| virtual | 20.2 | 13.5 | 2.45 | 7.1 | 4 | 23.2 | 4825.21 | 91 | 2206 |
| prepared | 10.74 | 11.45 | 1.9 | 1.65 | 4 | 22.65 | 4820.01 | 218.5 | 4357 |

### Per-run >25 ms gaps and scheduled hit p95
- 4x: virtual gaps [0, 0, 0, 0] / hit p95 [[object Object], [object Object], [object Object], [object Object]]; prepared gaps [0, 0, 0, 0] / hit p95 [[object Object], [object Object], [object Object], [object Object]]
- 8x: virtual gaps [12, 3, 4, 4] / hit p95 [[object Object], [object Object], [object Object], [object Object]]; prepared gaps [4, 4, 4, 4] / hit p95 [[object Object], [object Object], [object Object], [object Object]]

## Conclusion
At 8x, prepared reduces median scheduled hit delivery p95 from 20.20 to 10.74 ms (46.8% reduction); median per-trial remount maximum from 7.10 to 1.65 ms (76.8% reduction). Median >25ms gaps remain 4; independent timer p95 improves from 13.50 to 11.45 ms. No score changes in 16 runs. Initial draw total increases from 91 to 218.5 ms at 8x, and DOM nodes from ~2206 to ~4357; neither is a direct iPhone memory measurement. At 4x both have zero >25ms gaps, prepared mount max 3.70 → 1.00ms. No real iPhone or actual controller test. Recommend prepared renderer as the latency-first candidate pending Safari and actual controller checks; keep the revert path. Consider bounded prebuild/hidden draw elimination to reduce upfront/memory costs, but benchmark it before changing the default.

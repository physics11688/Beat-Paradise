# Frame-gap follow-up: bounded score slots (2026-12-30 JST)

Goal: eliminate all independent rAF intervals >25 ms on repeated full-song, 4x and 8x CPU-throttled runs, both no-input and hit modes, while preserving score visuals and judgment. This metric is not a physical iPhone frame-presentation guarantee. Do not modify main or interfere with Claude's branches.

## Prior compound-path result
Run 52703301739: 14/14 jobs successful. Across seven paired full-song trials, the deadline/hybrid baseline had 13 >25ms gaps, worst 61.3ms; the compound-score candidate had 21, worst 61.5ms; neither achieved a strictly zero full trial. All gameplay assertions passed (full completion, 182000 or 239000 hit score, no extra hits). The candidate reduced authored score glyph elements from 306969 to 246122 across all charts and levels (~19.8%); pixel regression (32 comparisons) max strong difference ratio 0.01877%. This is not a frame-gap success.

Diagnostic memory-reducer control was inconsistent: no-input baseline 0 gaps vs disabled reducer 2; hit baseline 1 vs disabled reducer 0. In the latter case reported embedder heap increased from ~7.7 to ~42.7 MB; the flag is diagnostic only and must not be a production requirement. Earlier trace findings include major V8/embedder GC around 26–27 s despite disabled input or visual paths; reducing live DOM may help but is not yet proven.

## New experiment
Compile bar glyphs to plain immutable descriptors, allocate enough SVG slots for the moving window plus two prefetched bars, and recycle each slot's SVG elements, text nodes and judgment bindings. Preconfigure upcoming bars in idle time as available; synchronous fallback preserves geometry and all marks. Retain static path compaction and audio-clock behavior. Full score geometry remains untouched.

Local Node test: 100 authored charts exactly equal; all 400 chart/level variants at 5 viewport widths and 347700 scroll positions, including reversals, pass, with no SVG node creation while scrolling; marks, audio lifetime, input and deadline scheduler regressions pass. CI will independently compare screenshots and full-song frame-gap tests against the prior compound version. The workflow records failures of the zero criterion separately from regression success; main remains unchanged.

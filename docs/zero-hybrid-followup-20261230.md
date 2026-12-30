# Hybrid deadline trial (run 52700953129)

Paired lean runs, baseline / candidate gaps >25ms, maxima:
- Turbo8a: 0 / 2, 21.7 / 30.0ms; Turbo8b: 2 / 1, 48.9 / 28.0ms
- Electric8a hits: 2 / 2, 36.9 / 56.2ms; Electric8b hits: 2 / 2, 45.5 / 52.4ms
- Electric8a no input: 2 / 2, 50.6 / 37.5ms; Electric8b no input: 4 / 2, 46.1 / 32.5ms
- Electric4: 1 / 1, 26.6 / 29.5ms
Total 13 / 12; no input 6 / 4; hits 7 / 8; worst 50.6 / 56.2ms. No candidate full-song strict-zero runs. All actual expected hits scored 1000 and all geometry/marking/clock/lifecycle regressions passed. 15s natural no-input JS wakes 193 / 192 and 20 sampled clock max 0.111ms. Approximate heap allocation 1.30 / 1.15 MB without input, 2.40 / 2.55 MB with input. Trace still saw memory reduction MajorGC 49ms at 26.7s and 48ms at 26.6s. Initial document count varied between 2 and 6, so allocation samples are exploratory, not guarantees. Do not merge.

Next isolate retained hidden song-list DOM (codex/lazy-menu-zero) and independently reduce the runtime authored chart catalogue scans (this branch). Original chart literal remains intact. Generated metadata/offset index is verified by length and two rolling signatures; any stale index uses the old parser, preserving the authoring workflow. To refresh the checked-in index after chart edits, run `node scripts/update-catalog-index.cjs`. `--check` validates the generated index for this branch. Compare both actual menu navigation and direct play; record startup metrics and independent frame gaps. No new music material.

# Startup GC follow-up, run 52699359712

The direct live-document SVG builder (branch codex/startup-gc-zero-20261230) and static scene performed worse. Matched full Electric Signal lean trials: previous GC reuse 8 gaps, new 12; worst 51.8 / 68.8 ms. All scoring and regressions passed. Rejected as a performance improvement.
- On paired 36s trace trials, both versions still showed 6 initial documents in some launches and the characteristic V8 memory reduction GC around 26–27 sec.
- Diagnostic CDP-only HeapProfiler.collectGarbage during count-in reduced 6 documents to 2 (94–142ms collection cost) but all four measured cases still showed later MajorGC and >25ms gaps. Largest 28.2, 39.5, 41.1, 41.7 ms. Thus startup garbage is not sufficient to explain the remaining pauses. Production does not use or rely upon forced GC.
- Natural scrolling still used compositor during intentional JS pause. Physical iPhone display not verified.
- Next: reduce redundant per-wake calculations and allocations from audioAt/frame/scheduler, skip already-settled miss deadlines and unchanged HUD, use bounded visual-only audio clock interpolation with exact refresh at imminent misses and actual input unchanged. Test lean full song in alternating paired order; do not merge until validated.

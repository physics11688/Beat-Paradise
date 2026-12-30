# Explicit pre/post garbage-collection experiment (2026-12-30 JST)

Requested: collect before and immediately after play. Browser JS has no standard API to force collection. Use Chromium DevTools protocol HeapProfiler.collectGarbage only in the test server; do not add a production GC requirement.

The test server injects a single await hook immediately before reserving the audio-clock start, after chart and backing preparation. The end hook runs immediately after synchronous finish returns (run=null and result UI constructed). Both control and forced tests have the same hooks and heap/DOM counter requests. Play the song twice in the same tab with the actual Retry button; record independent rAF intervals >25ms, scoring/completion, pre/post durations, JS and embedder heap and document counters. Pair order alternates, testing 4x/8x CPU, input/no input, two songs, and the prior compound score version as a no-input control. A pre-only pair tests incremental benefit of post-GC. A green workflow denotes successful measurement and gameplay assertions, not zero gaps.

References: MDN JavaScript memory management; Chrome DevTools Protocol HeapProfiler.collectGarbage. No application file is changed in this branch.

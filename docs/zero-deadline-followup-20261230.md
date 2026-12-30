# Deadline-based scheduler follow-up (run 52700206414)

The candidate reduces steady-state processing substantially, but the strict zero gate still fails overall. Paired independent rAF intervals >25 ms, baseline / candidate:
- Turbo8a 1 / 1, maxima 34.6 / 54.7 ms
- Turbo8b 1 / 0, maxima 49.2 / 23.4 ms
- Electric8a hits 1 / 3, maxima 26.8 / 48.7 ms
- Electric8b hits 2 / 5, maxima 64.8 / 45.8 ms
- Electric8a no input 1 / 2, maxima 39.2 / 33.1 ms
- Electric8b no input 3 / 0, maxima 57.3 / 23.7 ms
- Electric4 hits 0 / 1, maxima 22.2 / 28.6 ms

Total 9 / 12. No-input 4 / 2; input 5 / 10. Worst 64.8 / 54.7 ms. All 182/239 scheduled hits scored 1000, no extras; zero-input points zero, all target processing completed. Both builds had 0 >25ms at 15s natural no-input regression. Game callbacks 463 -> 193 (-58.3%), no late misses; 20 checked compositor/clock samples max 0.195 ms. Sampled allocation no-input 1,763,008 -> 1,433,956 bytes (-18.7%); hits 2,701,032 -> 2,333,352 bytes (-13.6%). Sampling is exploratory and has a 6-document startup confound. All unit and browser regressions passed. No promotion to main: zero is not repeatable and hit trial gap count worsened.

Next test: active input (past 300ms) retains exact clock reads and early wake; idle retains lean cadence. Precompute miss times and score window safe boundaries to reduce the allocations seen in playWakeDelay / mountScoreWindow; retain all marks/scoring. Re-check exact audio for misses after already-settled hits are skipped. Keep prior branches and report all trial results.

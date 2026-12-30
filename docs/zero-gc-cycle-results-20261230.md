# Pre/post GC experiment results (2026-12-30 JST)

[Run 52704751178](https://github.com/physics11688/Beat-Paradise/actions/runs/52704751178) — 6/6 successful jobs, 24 full-song attempts. All gameplay assertions pass; every simulated scheduled hit was scored 1000 points, no extras, all targets settled. Each treatment used two consecutive plays in the same tab using the Retry button after the first run. The start hook precedes audio clock reservation and the end hook follows the synchronous results transition. No production JS depends on forced GC.

| Build | Song | CPU | Input | Treatment A, gaps per play | Treatment B, gaps per play |
| --- | --- | --- | --- | --- | --- |
| candidate | Electric Signal | 8x | none | off: 1, 2 (max 29.0ms) | prepost: 2, 1 (max 32.1ms) |
| candidate | Turbo Quest | 8x | hits | off: 1, 1 (max 28.1ms) | prepost: 1, 1 (max 51.6ms) |
| candidate | Turbo Quest | 8x | none | pre: 3, 2 (max 34.5ms) | prepost: 1, 1 (max 43.7ms) |
| candidate | Electric Signal | 4x | none | prepost: 1, 0 (max 26.9ms) | off: 1, 0 (max 25.3ms) |
| candidate | Electric Signal | 8x | hits | prepost: 7, 6 (max 35.5ms) | off: 7, 0 (max 48.0ms) |
| baseline | Electric Signal | 8x | none | off: 4, 1 (max 52.8ms) | prepost: 3, 0 (max 44.0ms) |

Matched five off/prepost jobs, 10 full attempts per side: 18 gaps without GC, 22 with pre+post; each had two zero-gap trials but no condition achieved consecutive zero in either mode. Max gap 52.8ms without GC versus 51.6ms pre+post. Matched extra pre-only/prepost Turbo Quest none-input job: 5 vs 2 gaps, neither achieved consecutive zero. 24 total trials: off 10, prepost 12, pre-only 2.

Pre+post GC often reduced the DOM document counter from 6 to 2 and reclaimed multiple MB of embedder heap; recorded in artifacts. Enabled collections took about 24.3–199.2 ms in these hosted Chrome simulations, outside game timing by construction. GC alone is insufficient; forcing it is not available in ordinary production web JS. Do not adopt as a production fix. The slot renderer itself also failed to consistently improve gap count (17 -> 25 in seven separate paired trials), so do not merge it to main. Exact screen presentation and physical iPhone touch/audio latency remain unverified.

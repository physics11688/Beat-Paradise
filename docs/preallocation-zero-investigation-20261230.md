# Direct audio preallocation — 2026-12-30

Experiment only. Parent: event-driven candidate `a56dbf7e0bb51afed3001b39ef61eb149e0a6b4d`. No merge or change of default audio engine. Reserve direct tap/accent and pre-rendered combo-chime BufferSource nodes before the count-in, using the original AudioBuffer, connections and start times. Allocate a fallback when extra taps exceed the reservation; retain one-shot wrappers until the end, then drop the pool. Existing WebAudio tail/idle state is maintained by common ended handling.

[Run 52676139641](https://github.com/physics11688/Beat-Paradise/actions/runs/52676139641), hosted Chromium, silent predecoded accompaniment, 390×844, DPR2. Independent rAF gate remains >25ms = failure.

| Test | Gap count | Worst | New BufferSource while playing | Points |
|---|---:|---:|---:|---:|
| (8, Electric Signal, 78000, electric8a, candidate) | 3 | 58.4 ms | 0 | 239000 |
| (8, Turbo Quest, 36000, turbo-baseline, baseline) | 2 | 54.2 ms | 382 | 182000 |
| (8, Electric Signal, 78000, electric-baseline, baseline) | 5 | 54.4 ms | 501 | 239000 |
| (8, Electric Signal, 78000, electric8b, candidate) | 2 | 61.2 ms | 0 | 239000 |
| (4, Electric Signal, 78000, electric4, candidate) | 1 | 40.2 ms | 0 | 239000 |
| (8, Turbo Quest, 36000, turbo8a, candidate) | 1 | 32.4 ms | 0 | 182000 |
| (8, Turbo Quest, 36000, turbo8b, candidate) | 5 | 35.9 ms | 0 | 182000 |

Normal scheduled input caused zero new AudioBufferSourceNodes in all five candidate runs, compared with 382/501 in the control. All inputs scored perfectly. This did not establish zero gaps; **do not adopt on these results**. The Turbo 8x maximum improved in two trials but Electric Signal 8x max regressed in two trials. Trace diagnostic of candidate confirmed four MajorGC events (14.464, 10.771, 9.801, 9.339 ms); seven total >25ms rAF gaps while tracing, which itself imposes overhead. No evidence that direct audio-node creation alone causes the stalls.

The CI unit harness initially failed due to stale mock sources from its preceding test, not a production audio mismatch: it compared the wrong mock node's start time. Reset mock sources before the reservation test. Corrected full unit suite was rerun locally on the exact candidate HTML: 400 charts × 5 widths, 347,700 geometry positions, idle/audio lifetime and scheduler tests, reservation initial creation / unchanged start time / ended cleanup / overflow fallback all passed. The original CI browser diagnostic did not run because the initial mock test failed; no claim of passing that diagnostic. Functional full-song browser tests and trace executed independently.

Next: compare empty browser, silent AudioContext and trivial compositor-only controls under the same 8x throttle; do not infer that every browser callback gap is a physical-display drop. Evaluate opt-in Worklet without changing default playback or claiming audio-output latency equivalence. Keep strict gate. No actual iPhone / physical audio-output measurements.

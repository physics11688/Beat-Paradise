# Music research — 2026-12-16

Cumulative trials: 9/30. Stable main v0.55 protected; develop v0.56-dev.3. Existing workflow promotes only exact 0.55, so preview only.

Sources: Dai et al. (2024), https://doi.org/10.1177/20592043241234758 — evidence of hierarchical repetition interactions with melody, rhythm and harmony; de Clercq & Temperley (2011), https://doi.org/10.1017/S026114301000067X — rock harmony corpus; https://rockcorpus.midside.com/ — original research portal. These do not establish that our specific melodies sound better.

## Trial 1: Golden Street
Hypothesis/change: Pop: exact A motif return over the same harmony, contrasting answer and tonic cadence.
Original notes: 41; pitch range 72–84. Existing onset and duration arrays unchanged (exact comparison passed). Accompaniment unchanged. Candidate retained for A/B evaluation; audio render and listening pending. No copied melodies.

## Trial 2: Thunder Riff
Hypothesis/change: Rock: repeated C-minor riff across chord changes, contrasting dominant response, final tonic.
Original notes: 42; pitch range 60–74. Existing onset and duration arrays unchanged (exact comparison passed). Accompaniment unchanged. Candidate retained for A/B evaluation; audio render and listening pending. No copied melodies.

## Trial 3: Skyline Station
Hypothesis/change: City pop: recurring hook, rising contrasting section, descending tonic resolution.
Original notes: 43; pitch range 67–83. Existing onset and duration arrays unchanged (exact comparison passed). Accompaniment unchanged. Candidate retained for A/B evaluation; audio render and listening pending. No copied melodies.

Score commit: 2ea4dd3af7928026834a1de349278c89f740d892
Next: inspect workflow, compare decoded audio metrics with stable manifest, then test accompaniment/voice-leading separately. Do not count render success until verified.

## Trials 4–6: accompaniment voice leading
Sources: Wall et al. (2020), https://doi.org/10.1038/s41598-020-61645-4 (34 participants, reaction-time evidence, not preference); Harrison & Pearce (2020-02-01), https://doi.org/10.1525/mp.2020.37.3.208 (feature-based voice-leading model). Our independent dynamic programming minimizes sorted voice motion with register and lead clearance penalties, preserving chord pitch-class multiset and accompaniment timing. Rock retains power-chord intervals. No melody, bass or drum changes. Accept only reduced motion as candidate, not aesthetic proof.
Trial 4: {"title":"Golden Street","before":98,"after":30,"accepted":true,"stablePeak":0.65466,"previousPeak":0.66365,"previousFile":"v17-hook-track-013.mp3"}
Trial 5: {"title":"Skyline Station","before":146,"after":62,"accepted":true,"stablePeak":0.66541,"previousPeak":0.68665,"previousFile":"v17-hook-track-016.mp3"}
Trial 6: {"title":"Thunder Riff","before":30,"after":30,"accepted":false,"stablePeak":0.65966,"previousPeak":0.66725,"previousFile":"v17-hook-track-024.mp3"}
Previous render run 49570116406 succeeded; preview manifest peaks above. New render and listening pending. Score commit 58ce4c68e1db4a6756fe6d745d62cd1d9a7ce9ea; version commit f15cf3f13d096c7808328e4fdff1c34b150380dd. Next: verify render and investigate phrase-level accompaniment rhythm and dynamics.

## Trials 7–9: phrase dynamics and accompaniment
2026-12-16. Source: https://doi.org/10.3389/fpsyg.2023.1269715 (20 pianists, dynamics associated with pitch, timing, meter and phrasing); https://doi.org/10.1121/1.399766 (19 Beethoven performances, phrase-boundary lengthening). Classical evidence does not establish pop/rock preferences; our curves are independent hypotheses. Preserve lead onset, pitch and duration exactly, no tempo changes. Golden Street: longer verse chord support and dynamic arc; Skyline Station: offbeat second chord in verse, quieter comp and stronger melodic climax; Thunder Riff: shorter chorus power chords and restrained verse/chorus contrast. Bass/drums unchanged. All three pass target and bounds checks; candidates only, listening and rendering pending.
[{"name":"Golden Street","notes":41,"velocityBefore":[79,91],"velocityAfter":[75,99],"file":"v19-phrase-track-013.mp3"},{"name":"Skyline Station","notes":43,"velocityBefore":[79,91],"velocityAfter":[76,100],"file":"v19-phrase-track-016.mp3"},{"name":"Thunder Riff","notes":42,"velocityBefore":[79,91],"velocityAfter":[77,98],"file":"v19-phrase-track-024.mp3"}]
Previous dev.2 render 49582844611 succeeded; manifest peaks Golden Street .65953, Skyline Station .65963, Thunder Riff .66725. Stable main HTML still v0.55. Score commit 6de01adffd4591e32f80ab8fe36fd4a06e9f6a04; version commit 9c573cb1e6475290a54019e408dd17f95027f652. Next: verify render, investigate contrasting bass movement and arrangement density.

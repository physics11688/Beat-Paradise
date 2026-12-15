# Music research — 2026-12-16

Cumulative trials: 15/30. Stable main v0.55 protected; develop v0.56-dev.5. Existing workflow promotes only exact 0.55, so preview only.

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

## Trials 10–12: bass roles
2026-12-16. Source: Bechtold et al., 2026-05-05, https://doi.org/10.3758/s13428-026-02989-z (444 bass/drum patterns, listener ratings and structural measurements); Wright, 2024-11-08, https://www.cambridge.org/core/books/abs/cambridge-companion-to-the-electric-guitar/bass-guitar-in-popular-music/56BB190106B9C68A9412EDC99FACD86B (distinct accompaniment, groove and melodic bass roles). No source patterns copied. Independent candidates: pop sustained verse and denser second half; city pop syncopated octave figures and approach notes; rock kick-aligned riff. All 100 bars/catalog and explicit targets validated; all non-bass events unchanged. Render and listening pending. [{"name":"Golden Street","before":{"notes":32,"kickMatches":16},"after":{"notes":35,"kickMatches":15},"previous":{"title":"Golden Street","bpm":99,"bars":8,"swing":0.5,"file":"v19-phrase-track-013.mp3","peak":0.66434,"rms":0.0885,"duration":19.74395},"file":"v20-bass-track-013.mp3"},{"name":"Skyline Station","before":{"notes":32,"kickMatches":16},"after":{"notes":52,"kickMatches":16},"previous":{"title":"Skyline Station","bpm":113,"bars":8,"swing":0.5,"file":"v19-phrase-track-016.mp3","peak":0.66112,"rms":0.07276,"duration":17.34116},"file":"v20-bass-track-016.mp3"},{"name":"Thunder Riff","before":{"notes":48,"kickMatches":16},"after":{"notes":46,"kickMatches":30},"previous":{"title":"Thunder Riff","bpm":149,"bars":8,"swing":0.5,"file":"v19-phrase-track-024.mp3","peak":0.66512,"rms":0.11869,"duration":13.2359},"file":"v20-bass-track-024.mp3"}]
Score commit aa466adf8e8f00fecd2ecd70b29d64edc8ae2503; version commit 511760b40b4e36b6c6373b1ca7e321f9ecae4413. Next: verify rendered peaks, test arrangement density separately.

## Trials 13–15: sectional percussion texture
2026-12-16. Sources: Schwitzgebel (2025), https://doi.org/10.30535/mto.31.1.5; Adams (2019), https://theory.esm.rochester.edu/integral/33-2019/adams/. Texture changes mark formal boundaries in studied pop songs; our eight-bar percussion arrangements are independent hypotheses, not proven aesthetic improvements. Golden Street: thin early hats, add chorus tambourine and crash. Skyline Station: thin early hats, add chorus shaker and transition cymbals. Thunder Riff: sparse early hats, switch to ride and crash in second half. All non-drum events unchanged; all 100 catalog, bar, bounds and explicit target checks passed. [{"name":"Golden Street","before":[56,55],"after":[44,62],"file":"v21-texture-track-013.mp3"},{"name":"Skyline Station","before":[56,55],"after":[45,68],"file":"v21-texture-track-016.mp3"},{"name":"Thunder Riff","before":[60,59],"after":[48,61],"file":"v21-texture-track-024.mp3"}]. Previous preview manifest verified v20 files, peaks .67684/.66434/.65809 and RMS .08748/.07350/.12187 respectively. New render and listening pending. Candidates retained. Score commit a0a4bf6889a56791a160c3124b0859da8e8764ca; version commit 0577e9da0dd03bea8d03051bccfbbe26700fc4b5. Next: verify render, expand experiments to other genre representatives.

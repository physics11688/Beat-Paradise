# SkyTNT midi-model experiments (research only, not in the game)

CPU-only trials of [SkyTNT midi-model](https://github.com/SkyTNT/midi-model) (code and weights
Apache-2.0; the rights to its training data, the Los Angeles and Monster MIDI datasets, have not been
reviewed). Nothing here is wired into `docs/` or the catalog.

Setup: clone the SkyTNT repo and point `SKYTNT_CODE` at it. Then download `config.json` from
`skytnt/midi-model-tv2o-medium` and `onnx/model_base.onnx` / `onnx/model_token.onnx` from
`skytnt/midi-model-tv2om-jpop-lora` on Hugging Face into one folder. Pass that folder as `--model`.
Needs `onnxruntime`, `numpy`, `tqdm`. On 4 CPU cores it makes about 11 events per second.

- `gen.py`: free generation from instruments, key and tempo only. The result was monotonous and the
  chords hardly changed.
- `prompted.py`: continues an 8-bar J-pop progression intro (王道, 小室, カノン, 丸の内). The chords
  change about once a bar, but it loops the given progression and the melody is sparse.
- `planned.py`: decodes under a song plan (intro, A×2, B, chorus×2, chorus×2 up a whole step). Each
  pitch is masked to the bar's chord: bass uses chord tones, the lead uses the scale with chord tones on
  strong beats, and the other parts use chord tones. `GAP=n` forces the lead part after n silent beats.
  The model picks which track plays next almost deterministically, so a probability boost did nothing
  and forcing was needed.
- `chords.py`, `stats.py`: per-bar chord estimate and lead-line statistics for the generated MIDI.

Round 4, after listening feedback that notes clashed or sounded muddy and that the melody sounded wrong:

- The lead is always a flute (GM 73).
- No non-drum note may sustain past the next chord change: duration is capped at the sixteenths left in
  the current chord.
- The accompaniment uses chord tones only, with just the root and fifth below G3.
- The lead uses chord tones on every beat. Off the beat it uses scale tones that are not a half step
  above a chord tone. Leaps are at most 7 semitones and a note repeats at most twice.
- The last two beats of every two-bar phrase are left free, so the lead is not forced to play there.
- `clash.py` measures how much of the overlapping note time forms a minor second, major seventh or
  minor ninth. It was 1.5-2.4% before these rules and 0.4-1.0% after.
- `mix.py` brings the lead forward, pulls strings and piano back, raises strings below C4 by an octave
  and adds reverb.

Game trial (preview only, not in `docs/`):

- `PLAN=game32` selects a 32-bar form: intro 4 bars, A 8, B 4, chorus 8, and a chorus a whole step up 8.
- `game_ai.py` turns a planned MIDI into Easy / Normal / Hard stages. Charts tap the lead's onsets,
  and the recording is rendered after `mix.py`. It reuses `research/jpop/game_song.py` for the
  notation and install checks.
- Stages are marked `source: "ai-skytnt"`. `tools/composer_ai.load_catalog` only skips `ai-jpop`, so
  this mark must be handled there before any such stage goes into the repo's `docs/`.

Round 5, after feedback that the songs were playable but unnatural and not cool:

- `LOOSE=1` relaxes the lead rules: chord tones are required only on beats 1 and 3, leaps may reach
  9 semitones and a note may repeat 3 times. Run it with `GAP=0`, so the lead is never forced.
- Each song gets 8 candidates (two seeds, batch 4). `pick.py` scores them on melody density, steps,
  leaps, repeats, lead-against-backing clashes and backing that drops out, and keeps the best one.
  The lead now moves by step 38-41% of the time in four of the six picks (22% and 29% in the other two); the strict versions were
  9-29%.
- `polish.py` (`game_ai.py --plan PLAN.json`) adds expression and arrangement:
  - section dynamics, a phrase arch every two bars, beat accents, and a near-legato lead;
  - a hi-hat accent pattern, plus a crash and a fill at each section start;
  - pan, reverb and chorus per part.
- Renders use MuseScore General (Debian `musescore-general-soundfont-lossless`, MIT).

# Variable-order Markov backend — rejected for music generation

**Listening rejection (2026-12-19):** the user reported that the audio was unintelligible and machine-like. Do not promote this generation backend or present prediction-loss improvement as musical improvement. Keep previous accepted composers and stable game intact.

In run 50326082390, Beethoven group01 variable-order lead has 10 consecutive octave reversals in 43 notes; the theme-memory arm has 11 in 40. These counts are diagnostics of the rejected examples, not universal rules against octave figures. The source's upper-staff maximum was a melody proxy, rhythm and interval sampling were independent, and meters were normalized to 4/4. These design choices may contribute to the failure. Teacher-forced heldout prediction cannot measure free-generation or listener quality.

Next, validate on actual S3 expert-annotated melodic instrument roles and phrase boundaries (pin f845a46314fc603259bbe9bdf773a7bb2d235295). Preserve original timing and local harmony; select strictly monophonic single parts with predominantly pure melodic role. Compare original phrases against matched pitch shuffling, octave displacement, onset permutation, key shift with accompaniment annotations unchanged, and fragment swapping. Hold out an entire composer. Compare interval Markov, joint event Markov, and a separate pairwise phrase ranker. These are synthetic integrity probes, not definitive musical judgments; even perfect discrimination cannot certify generation. No new audio in this experiment. No promotion without listener approval.

Sources: Lin et al., S3, ISMIR 2024 late-breaking demo, https://ismir2024program.ismir.net/lbd_463.html ; Pachet & Roy, Markov constraints, 2011, https://doi.org/10.1007/s10601-010-9101-4 .

## Rejected backend details retained for reproducibility
A new opt-in melody backend for the composer-ai branch. The main game,
published score assets, and default Prism backend are unchanged.

```sh
python tools/composer_ai.py --backend markov --genres jazz orchestra --candidates 3
python -m unittest discover -s tools -p 'test_*composer*.py'
python research/markov/study.py --render
```

- Learn two chains: a pitch-interval chain (up to 6 prior intervals) and
  a bar-rhythm chain (up to 3 prior bars). Features include metric position,
  duration and backing bass-relative harmonic context. Interpolated suffix
  distributions use support thresholds and one view per suffix length.
  Rare long contexts are pruned when the context table exceeds 300k;
  counts lost to pruning are reported. This is not the IDyOM implementation.
- The experimental memory arm blends a short-term model learned on the
  newly generated piece with the trained distribution, recalls the generated
  first two bars' rhythm at later positions, and biases their interval contour.
  Fixed recall positions, register and game-play constraints are design choices,
  not learned classical form; no claim of real thematic development.
- Existing accompaniment and swing remain fixed. Only the melody is generated.
  Two onsets per bar minimum and a compatible last pitch are explicit preview
  constraints. No full orchestral or counterpoint model.
- Catalog backend leaves its target track out of training; for a sparse genre
  it pools related genres (or all other tracks if no related examples).
- Historical study incrementally learns pinned DCML corpus stages from Bach
  through Mozart, Beethoven, Romantic, Tchaikovsky. Complete works grouped
  before training and evaluation; test data not used for fitting. Some groups
  are individual character pieces inside cycles. Melody is an upper-staff,
  highest-attack proxy, not identified melody. The score's notated bar is
  rescaled to 16 subdivisions, so original non-4/4 meter is not preserved;
  rests and ties are approximate. The backing of preview pieces is fixed.
- Compare contextual zero-order, first-order, and variable order in held-out
  bits/event (lower is better). Rhythm loss is only for known bar patterns;
  separately report OOV counts. The variable-order + memory audition tests
  a designed recurrence prior, not a statistically validated quality metric.
- Research sources: Pearce & Wiggins, 2012, *Auditory Expectation: The Information
  Dynamics of Music Perception and Cognition*, https://doi.org/10.1111/j.1756-8765.2012.01214.x ;
  Pachet, 2003, *The Continuator*, https://doi.org/10.1076/jnmr.32.3.333.16861 ;
  Pachet, Roy & Barbieri, 2011, *Finite-Length Markov Processes with Constraints*,
  https://ijcai.org/proceedings/2011/113 . Design inspired by, not a reproduction
  of, these systems.
- Existing DCML corpus manifest and CC BY-NC-SA 4.0 apply to the historical
  research stage, including generated comparison artifacts as a conservative
  research-only restriction. No raw corpus data or model weights committed.
- Local development smoke test used nine actual pinned-source scores (three
  each from Bach, Beethoven, Tchaikovsky), with one heldout piece per source;
  used to debug smoothing and rhythmic feasibility, NOT independent evidence
  of quality. Run full manifest and listen to outputs before promoting anything.


## Theme-first isolated audition
The new audition deliberately separates a human-designed original seed, a
four-phrase sixteen-bar harmonic/metric plan, and learned phrase ranking.
A constrained candidate beam retains the motif, anchors and compatible chord
tones; a pairwise ranker fitted to pure single-part S3 phrases chooses a feasible
variation. The accompaniment is explicit sparse piano/cello, not learned.
This is not a fully autonomous composer and has not passed human listening.
The initial local MP3 used 62 annotated phrases in a limited three-composer
fixture subset; the complete corpus run previously stopped at Dvorak II
because that CSV uses the part column instead of theme. The parser now accepts
that schema and excludes percussion. Full-corpus validation and rendering
run separately, with the old Markov audio generator remaining manual-only.

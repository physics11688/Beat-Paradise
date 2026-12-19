# J-pop corpus learning (research only)

Do not replace the accepted composer or stable Beat-Paradise engine with this experiment.
The rejected Markov generation backend remains off. The theme-first audition is the
reference for artistic direction: recurrent motif, contrasting sections, a melodic chorus,
explicit harmony and meter. This experiment learns candidate-evaluation features; it does
not generate a song, train a fully autonomous composer, or claim musical quality from
synthetic probes.

## Separate datasets, provenance, and limitations

- RWC 2.0: RWC-P 001–080 are labeled J-pop. Use the published aligned MIDI vocal-track
  mapping, human chord/beat annotations, and AIST section annotations (not the highest
  pitch across tracks). Filter mapped voice overlaps, uncertain harmony, known backing
  vocal contamination and empty/small excerpts. Use 4-bar analysis windows within sections
  and 2-bar windows for shorter sections, not manually labeled musical phrases.
  Pin the curated annotations and archive commits in the workflow. RWC CC BY-NC 4.0
  and AIST archive research-only terms apply; no corpus files or fitted weights are committed.
  RWC is a 2001 corpus, not a representative sample of every modern J-pop decade.
- JSMel public-domain subset: 547 melodies from songs widely familiar in Japan.
  The separate licensed data collection is CC BY-NC 4.0, and many melodies are foreign-origin
  or historic. The 413 restricted contemporary works are not fetched. No chord, section,
  accompaniment or genre inference is made from melody-only data. The joint event model
  is a descriptive candidate-evaluation likelihood, not an autonomous generator. Pin
  Zenodo 20078158, verify archive checksums, and never redistribute source data.

## Evaluations

- RWC: feature-based regularized pairwise ranker distinguishes real voice windows from
  matched synthetic pitch shuffle, octave displacement, pitch shift and duration shuffle
  probes. Split by artist and remove exact relative melody/rhythm overlaps across sets.
  Report all probes separately, valid and excluded songs, section profiles, and actual
  sample counts. These negatives are integrity checks and do NOT measure listener quality.
- JSMel: compare independent vs joint interval-duration-rest models on held-out complete
  melodies grouped by exact transposition-invariant duplicate signature; these scores
  are prediction metrics only.

The next experiment should use this evaluator to select feasible variations around
an independently composed theme, preserve pitch/rhythm/harmony jointly, check for source
copying, render multi-genre auditions, and require user listening approval before promotion.

References:
- Goto et al., *RWC Music Database*, ISMIR 2002.
- Goto, *AIST Annotation for the RWC Music Database*, ISMIR 2006.
- Balke et al., *RWC Revisited: Towards a Community-Driven MIR Corpus*, TISMIR 2026, https://doi.org/10.5334/tismir.326
- Matsunaga et al., *JSMel: A dataset of 960 song melodies widely shared in contemporary Japan*, Data in Brief 2026, https://doi.org/10.1016/j.dib.2026.112869
- JSMel public subset: https://zenodo.org/records/20078158

## Further learning: structure and recurrence

- `sections_learning.py`: learn transposition-invariant chord-root movement conditioned on
  preceding quality and structural role, harmonic rhythm and section-duration summaries.
  Compare global, preceding-quality-only, and section-conditioned held-out likelihood.
- `motif_learning.py`: fit a recurrent-section pair evaluator from AIST section labels.
  Compare relative pitch contour and rhythmic similarity with matched contrasting sections;
  exclude exact transposed repetitions from training and report held-out nonexact/hard pairs.
  Section labels are proxies, not human judgments of melodic motif similarity.
- Historical hit statistics: Singh & Nakamura, 2022, DOI 10.1098/rsos.220516,
  Figshare 10.6084/m9.figshare.21378112.v1, file 37935493, MD5 aace241daf0972e243cd651a2095980e.
  The repository advertises CC BY 4.0; the accompanying README explicitly limits use to
  paper reproduction/inspection and forbids code reuse and redistribution. No training on
  these 1,399-song statistics was conducted because of this conflict. The inventory script
  is not run automatically; resolve the terms with the authors before any composer training.

## Controlled original-pop audition

`pop_generate.py` selects variations of an original 32-bar theme and chord
plan in `pop_seed.py`. It reads the trained integrity and recurrence model
outputs from the RWC job. Each four-bar window receives 256 constrained
mutation attempts; fixed hook bars, phrase-ending notes, pitch range, beat
length, non-overlap and leaps are checked. The score combines clipped learned
integrity/recurrence preferences, broad section feature ranges (only for
well-sampled roles), and musical identity preservation. The accompaniment and
harmony are deliberately fixed. This is a small controlled prototype, not
autonomous composition or evidence of listening-quality improvement. In
particular, synthetic corruption ranking may prefer overly simple melodies
and remove legitimate passing tones. The recurrence term may trade off against
other criteria; it is not guaranteed to increase.

Run with the downloaded RWC research-model artifact (extract to `models/`):

```sh
OPENBLAS_NUM_THREADS=1 python research/jpop/pop_generate.py --models models --out audition
# Optional local Debian/Ubuntu audio audition; requires numpy, libfluidsynth.so.3,
# a GM SoundFont and ffmpeg. Original and generated versions use the same arrangement.
OPENBLAS_NUM_THREADS=1 python research/jpop/pop_generate.py --models models --out audition --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2
```

The existing research workflow generates and validates the candidate melody
and reports per-window metrics; model data and audio do not enter production.

## Expressive phrase study

`expressive_study.py` is a separate original candidate generation prototype.
It uses an authored 32-bar form, two variable motif cells, a planned climactic
register, cadence targets and rhythm slots. It explores compatible pitch
alternatives, reuses motif identity across harmonies, checks duration,
nonoverlap and unwanted leaps, and ranks viable *whole songs*. The expressive
score explicitly rewards controlled leap recovery and stepwise dissonance
resolution, with learned integrity/recurrence terms clipped and weighted
lightly. The preference weights and contour grammar are authored hypotheses,
not a previously learned aesthetic model. The same accompaniment is retained
for comparison with the earlier study. Run:
```sh
OPENBLAS_NUM_THREADS=1 python research/jpop/expressive_study.py --models models --out expressive
# optional: --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2
```
Output is research-only until listening review and rights verification. The
workflow uploads the original melody and summary, without production changes.

## Local voice-leading refinement

`detail_learning.py` fits a separate local note-context ranker with paired
nearby pitch substitutions (+/-1–4 semitones), balanced across probes with
same vs changed chord membership when available. Context features describe
incoming/outgoing intervals, metrical downbeat, duration, harmony at three
adjacent notes, passing/neighbor shape and resolution. Artist-held-out
evaluation compares with chord-membership-only ranking; alternate pitches
can be valid, so accuracy is not artistic quality.

`detail_refine.py` starts with the expressive study and changes only eligible
interior pitches. Hook bars, structural ends, planned leaps, peak anchors and
rhythm are protected. The score checks the whole context including affected
neighbor notes; passing motions cannot be flattened and a sustained chord
tone cannot become a tension without stepwise resolution. Optional rendering
uses authored phrase-level dynamics/articulation with unchanged accompaniment.
No commercial/production use without rights and listening review.

```sh
OPENBLAS_NUM_THREADS=1 python research/jpop/detail_refine.py --models models --out detail
# optional: --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2
```

## Joint melodic / rhythmic connection

`connection_learning.py` fits a local three-note contextual ranker combining
harmonic/melodic features with rhythm features: inter-onset intervals,
duration, gaps, metric position, crossing a beat, and correlations of pitch
movement with note length. Both the real and altered notes use the same
sixteenth-note grid. Nearby rhythm-only, joint, and same-harmony pitch
alterations are tested separately on artist-held-out songs, against a
pitch-context-only baseline. This is symbolic note editing, not performance
microtiming or proof of listening quality.

`connection_study.py` refines the previous expressive/detail composition.
It preserves anchors and harmonic/section plan, selects constrained
rhythm/pitch edits and connecting notes jointly within four-bar spans,
checks note overlap, range and cross-bar harmonic compatibility, and uses
one authored pre-chorus anticipation as a separate design choice. Phrase
identity is protected: only two selected automatic edits per four-bar span;
hook pitches and other structural anchors remain intact except that the
entrance's repeated D is joined to an identical pitch. Note rhythm is
quantized consistently for model scoring; rendering retains actual gates.
Outputs are research auditions, not source melody reuse or production changes.

```sh
OPENBLAS_NUM_THREADS=1 python research/jpop/connection_study.py --models models --out connection
# optional: --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2
```

# RelationLM v1 — experiment 2 (2026-12-16)

Listener hypothesis: musical expression is learned context and sometimes purposeful deviation from it, not arbitrary note sequences. This experiment implements a small **new trainable neural model** to test that idea, independently of Text2midi. It does not claim to be a recreation of GETMusic, BandCondiNet or IDyOM.

## Evidence
- Cheung et al., Current Biology (2019), https://doi.org/10.1016/j.cub.2019.09.067 : pleasure in a Western pop chord study depends nonlinearly on uncertainty and surprise. This is not evidence for our particular sampling targets.
- Gold et al., J Neurosci (2019), https://doi.org/10.1523/JNEUROSCI.0428-19.2019 : predictability and uncertainty relate to melodic pleasure.
- GETMusic (IJCAI 2025), https://www.ijcai.org/proceedings/2025/1127 : joint representation and masked diffusion for multitrack generation.
- BandCondiNet (2026), https://doi.org/10.1016/j.eswa.2025.130059 : parallel transformer / cross-track conditioning.
- 2026 review: https://doi.org/10.1007/s10462-026-11582-x : structure, representation, and evaluation remain challenges.

## Implemented
16th-note time grid, four ordered roles (bass, accompaniment, melody, percussion), onset-set / rest / sustain tokens. Temporal causal Transformer sees previous frames; same-frame GRU conditions each role on earlier generated roles. Training maximizes joint conditional likelihood by role factorization. Bar position, phrase position and genre embeddings. No future leakage tests. A single trained model is sampled with ordinary vs expectation-aware decoding, same tempo/ensemble/initial seed. Conditional entropy and surprisal measured in bits. At specific phrase positions an experimental probability-mass target biases sampling, not arbitrary note injection. Subsequent lower-surprisal targets are a **test hypothesis**, not a validated tension-resolution or aesthetic rule. The model does not yet plan a theme, learn a listener's preferences, or guarantee actual resolution. Need future relative-pitch representations, joint bidirectional inpainting, long-range phrase plans, learned expectation trajectories and trained preference model.

## Major limitation
First run uses ONLY the existing generated Beat-Paradise catalog as an engineering test, not real human repertoire. The model may inherit its weaknesses. Title-level holdout is not a guarantee of independent compositions; OOV targets excluded from loss and OOV rate reported. Genre labels are template tags. Polyphonic note gates are approximated and all notes in one role onset set share a release; lead is monophonic, 4/4 only. The probability of a model token is not the probability a listener expects it. Absolute pitches currently used; relative pitch and transposition normalization are a next step. Do not describe metrics as human musicality. Actual MIDI and audio must be reviewed, and approved human-composed corpora added before quality conclusions.

## Trial
GitHub Actions trains and generates up to 12 candidates (6 genres x 2 modes) and packages an anonymized local listening page, raw MIDI, MP3, checkpoint, training history and event-level expectations. Some candidates may be rejected or selected with different seeds, so use paired comparisons only when seeds match. No deployment, no stable catalog changes. The code-level tests are separate from audio/quality evaluation. No output or successful training is claimed until Actions completes.

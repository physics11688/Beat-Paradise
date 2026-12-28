# Broad research agenda — 2026-12-16

This is a research roadmap, not a claim that the current composer produces better music. Keep experiments isolated from main/develop. Research evidence and proposed engineering decisions are explicitly separated.

## Evidence from primary sources
| Source | Finding / resource | Proposed experiment |
|---|---|---|
| [2026 review, Recent advances in music generation](https://doi.org/10.1007/s10462-026-11582-x) | No unified objective metric for musicality; listening tests remain important. | Report feature vectors, not a universal musicality score. |
| [CAST, 2026-04-14](https://doi.org/10.1038/s41598-026-46750-0) | Skeleton-to-texture planning for long-range structure. | Compare direct generation vs phrase-plan-conditioned generation. |
| [Dai et al., 2024](https://doi.org/10.1177/20592043241234758) | Repetition-based analysis of hierarchical pop structure and its relation to rhythm, melody and harmony. | Compare within-phrase and between-phrase similarities independently. |
| [NotaGen, IJCAI 2025](https://ijcai.org/proceedings/2025/1134), [code](https://github.com/ElectricAlexis/NotaGen) | Score-based generation and CLaMP-DPO preference optimization; reported subjective results in its evaluated domain. | Benchmark classical generation separately; assess preference learning for other genres rather than assume transfer. |
| [Lightweight conditioning, 2026-11-17](https://doi.org/10.1007/s44163-026-02725-8) | Structured genre, tempo, density conditioning; LSTM and Transformer compared. | Compare lightweight statistical/LSTM baselines with transformer under identical prompts. |
| [Pearce, 2018](https://doi.org/10.1111/nyas.13654) | IDyOM learns stylistic expectations from musical exposure. | Measure surprise and entropy against genre-specific reference models; avoid treating surprise alone as quality. |
| [Morgan et al., 2019](https://doi.org/10.1016/j.cognition.2018.12.015) | Statistical learning and Gestalt-like principles predict melodic expectations. | Compare interval, contour and learned context metrics. |
| [Witek et al., 2014](https://doi.org/10.1371/journal.pone.0094446) | Medium syncopation rated highest for movement and pleasure in tested drum breaks. | Sweep syncopation by genre and difficulty, not globally maximize it. |
| [Lucerne Groove Library, 2026-05-05](https://doi.org/10.3758/s13428-026-02989-z) | 444 bass/drum patterns with behavioural and structural measurements. | Test whether beat/bass metrics predict groove ratings on held-out material. |
| [MusPy metrics](https://muspy.readthedocs.io/en/latest/metrics.html) | Reproducible symbolic music statistics. | Use standardized measures alongside phrase-level diagnostics. |

## Corpus candidates — no downloads or training authorized by this document
- [GigaMIDI v2](https://huggingface.co/datasets/Metacreation/GigaMIDI): over 2.1M MIDI files; CC BY-NC 4.0 dataset terms. Broad pretraining research; separate underlying musical rights and output rights review.
- [MetaMIDI](https://github.com/Metacreation-Lab/MetaMIDI-Dataset): 436,631 files, 143,868 with scraped genre metadata according to creator's corpus page. Beware noisy labels, duplicated arrangements, overlap with GigaMIDI.
- [Groove MIDI](https://magenta.withgoogle.com/datasets/groove): expressive drummer performances, genres include afrobeat, afrocuban, funk, jazz, Latin, reggae and rock. Inspect dataset terms and use its genre-level splits.
- [POP909](https://github.com/music-x-lab/POP909-Dataset): 909 professionally arranged pop songs with melody/bridge/piano and beat/chord annotations. Analyze rights before training or redistribution.
- [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/download/download.html): 456 transcribed solos, ODbL database; underlying compositions and performances may have separate rights.
- [ComMU](https://pozalabs.github.io/ComMU/): conditioned short MIDI samples, CC BY-NC-SA 4.0. Research only pending review.
- [OpenScore Lieder](https://github.com/OpenScore/Lieder) and [music21 corpus](https://music21.org/music21docs/moduleReference/moduleCorpus.html): classical candidates; verify each edition and work license.
- Obtain original or expressly licensed examples for underrepresented subgenres (city pop, samba, bossa nova, Celtic, chiptune, marches, ska). Do not conflate broad model tags with those styles.

## Experiment design
1. Establish baseline: existing catalog, simple statistical composer, MIDI-GPT conditional/full generation and a score-oriented model. Freeze versions, seeds and prompts.
2. Separate composition, score quantization and performance timing. Compare raw and quantized MIDI; require exact game target agreement; preserve syncopations, ties and rests. Triplets and non-4/4 remain unsupported in the current adapter.
3. Compare phrase plans (motif/response/development/return), without hard-coding one form for all genres. Measure transposition-invariant melodic and rhythm recurrence, cadence placement and tonal changes.
4. Model distinct accompaniment roles; separate bass/drum interplay, voicing/voice-leading, texture and rhythmic style. Analyze before imposing constraints.
5. Compare genre and difficulty conditioned reference distributions. Report melody span, interval histogram, note density, rest ratio, onset patterns, syncopation, repetition and harmonic/arrangement diagnostics. No single heuristic is proof of preference.
6. Listening: randomized anonymized A/B, matched tempo/loudness/instruments, separate musicality, genre authenticity, groove, memorable theme, replay desire and gameplay readability. Collect user preferences separately from automatic scores.
7. Prevent leakage: split by underlying composition and ideally artist before augmentation; fingerprint transposition-invariant phrases; document provenance, licenses, and near-duplicates. Treat any similarity rejection as a risk screen rather than a guarantee.
8. Only train on approved data and record per-item provenance and allowed uses; distinguish private research from public game distribution. No model weights or source music in repository by default.

## Current status
Research bibliography expanded, no new trained model, datasets or human listening results. The composer adapter's synthetic tests passed in the initial CI run; actual model API/weights and generated audio have not been verified. No stability or aesthetic claims. Next priority: authorize a model or compatible local checkpoint, establish a reproducible baseline, and implement phrase-level and genre-conditioned evaluation.

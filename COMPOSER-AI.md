# Composer AI research and prototype (2026-12-16)

The goal is learned symbolic music generation, not sound-wave generation or another hand-written note lottery. Stable main and ongoing develop experiments remain untouched. This branch uses the current score catalog as an optional backing/instrument template. Model outputs are isolated in composer-output, not deployed.

## Research
- MIDI-GPT (AAAI 2025): https://arxiv.org/abs/2501.17011 ; https://github.com/Metacreation-Lab/MIDI-GPT ; current Prism model supports 18 broad genre groups, 4/8/12/16 bars and infill. MIT code; gated weights limited to noncommercial research/education: https://huggingface.co/Metacreation/MIDI-GPT . Public deployment and generated material rights require separate review.
- PhraseVAE/PhraseLDM (Dec 2025 preprint): https://arxiv.org/abs/2512.11348 ; https://github.com/Sonata165/PhraseLDM_code . Phrase-scale latent generation for full-song multitrack music; candidate for longer forms.
- CAST (14 Apr 2026): https://www.nature.com/articles/s41598-026-46750-0 . Skeleton-to-texture generation for long-term structure; motivates a separate phrase plan, not evidence our implementation sounds better.
- BEAT (ICML 2026): https://github.com/Lekai-Qian/BEAT-code . Beat-wise representation; useful for accurate rhythm extraction.
- HCDMG++ (2026): https://www.mdpi.com/2078-2489/17/6/568 . Hierarchical harmony/accompaniment/detail generation.
- Agogic (Aug 2026 preprint): https://arxiv.org/abs/2608.03999 . Performance-timed token representation, relevant to future notation/performance separation.
- SkyTNT MIDI event transformer: https://github.com/SkyTNT/midi-model ; https://huggingface.co/skytnt/midi-model (Apache-2.0 model card; training/output rights still require review). Alternative backend to evaluate.

## Run locally (Python 3.11 recommended)
    python -m pip install "midigpt[inference]"
    python tools/composer_ai.py --list-genres
    python -m unittest discover -s tools -p test_composer_ai.py

For hosted weights, independently accept the provider terms and authenticate with hf auth login. Do not commit tokens or weights. Example for authorized research only:

    python tools/composer_ai.py --genres jazz pop rock latin --candidates 4 --accept-research-license

Use --checkpoint PATH for an authorized local compatible Prism checkpoint. --mode full generates all four roles; default melody regenerates lead while keeping the existing backing. Genre aliases are broad conditioning labels, NOT evidence of accurate subgenre generation. The 18 game genres map onto the model's broader groups; separate subgenre learning needs curated data. Only 4/4 and sixteenth grid supported currently; full mode uses straight time. Melody mode retains template swing. Existing backing is not a learned composition in melody mode.

Candidate JSON contains paired renderer score and game stage, metrics, seeds and rejection reasons. The renderer accepts the score format (programs, events, target); the stage uses the game notation format. No automatic publication. Tests use synthetic note fixtures, not model output. Model execution and listening are not verified yet. Need next: test upstream API against authorized weights, audition and compare full vs conditional, implement A/A'/B/A phrase planning, add triplets and expressive timing, add held-out human evaluation. Preserve catalog and existing audio until an explicitly validated import.

## Private game preview
Install FluidSynth, FFmpeg and TimGM6mb (or set SOUNDFONT to a compatible licensed SoundFont). After generating authorized candidates, run:

    python tools/preview_composer.py composer-output/candidates.json --per-genre 1
    python -m http.server 8765 --bind 127.0.0.1 --directory composer-output/preview

Open http://127.0.0.1:8765/. The preview contains only selected AI candidates and their rendered recordings. It does not modify the existing game, scores, or manifest. This preview path is not yet exercised with real model output. Do not publish it without rights review.

# ACE Music V1 Flash trials (research only, not in `docs/`)

[ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) writes an ABC score first (melody and
chord symbols), then renders audio that follows it. The code is Apache-2.0. The weights use the ACE Music v1
Flash Community License:

- Commercial use is allowed below USD 500k annual revenue.
- Use inside a game is allowed.
- No rights are claimed in outputs.
- A product that uses it must show "ACE Music" linked to the project.

CPU setup used here (4 vCPU, 16 GB RAM):

1. Download `lm/`, `dit/`, `decoder/` and `config.json` from `ACE-Music/ACE-Music-V1-Flash` on Hugging Face
   (about 10 GB).
2. Convert them to GGUF with the repository's `src/cpp/convert/*.py` and the pinned llama.cpp
   `convert_hf_to_gguf.py`, then make `lm-Q8_0.gguf` with `llama-quantize`.
3. Build `acemusic-lm` / `acemusic-audio` from source. The prebuilt CPU package uses half the logical cores;
   a one-line patch in `src/cpp/src/backend.h` reads `ACEMUSIC_THREADS` instead.
4. `python -m acemusic.generate --backend cpp --bits 8 --abc --whole-song --duration 64 ...`

A 64-second song takes about 24 minutes with 4 threads (2 threads: about 50 minutes for 30 seconds).

Findings: the audio keeps the score's tempo exactly. The first and second half of a 32-bar song align to within
5 ms. At the right offset the score's lead pitches are about 5x more salient in a constant-Q spectrum than at
other offsets, so charts can be made from the score.

- `abc_score.py`: parses the ABC subset ACE writes (L:1/32, voices Vocal / Ins, chord symbols, sections).
- `game_ace.py`: run directory to Easy / Normal / Hard stages. It finds bar 1 in the audio, shifts the audio so
  bar 1 starts at 0 s, and charts the lead.

## Remaking the catalog on GitHub Actions

`.github/workflows/ace-remake.yml` (push to this branch, or `remake_only.txt` to redo some songs):

1. Job `models` builds ACE at a pinned commit and downloads the weights at a pinned Hugging Face
   revision. It converts them (`ci_setup.sh models`) and hands about 8.6 GB of GGUF to the next jobs
   as a short-lived run artifact. Generation needs no raw `*.safetensors` files, and the audio worker
   only reads the vocabulary from `lm.gguf`, so that file links to the 8-bit model.
2. Job `make` runs 20 shards (`ci_batch.py`). Each makes about five songs from `songs100.json`
   (`songs100.py`: the catalog's titles, tempos and genres, a lead instrument and a key per song).
   It tries up to three seeds per song and pushes each finished song to the `ace-remake-output`
   branch as `songs/NNN-title/`, which holds the mp3, `stages.json` (Easy / Normal / Hard),
   `tracks.json`, `score.abc` and `meta.json`.

Nothing is written to `docs/` or `main`; the songs go into the game only after a listening review.

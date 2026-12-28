#!/usr/bin/env bash
# Set up ACE Music V1 Flash on a CPU-only Linux runner (used by .github/workflows/ace-remake.yml).
#   ci_setup.sh build    clone ACE at $ACE_REV, build the C++ programs, install its Python env
#   ci_setup.sh models   download the weights at $ACE_HF_REV and convert them to GGUF in $MODELS
# The C++ worker uses half the logical cores by default; a one-line patch lets ACEMUSIC_THREADS
# set the count (all four cores of a runner: about twice as fast).
set -euo pipefail
: "${ACE_REV:?}" "${ACE_HF_REV:?}"
ACE_DIR=${ACE_DIR:-$PWD/ace}
MODELS=${MODELS:-$PWD/ace-models}
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=$ACE_DIR/src/cpp/build

build() {
  [ -d "$ACE_DIR/.git" ] || git clone -q https://github.com/ACE-Music/ACE-Music-V1-Flash.git "$ACE_DIR"
  git -C "$ACE_DIR" checkout -q "$ACE_REV"
  sed -i 's|int n = (int) std::thread::hardware_concurrency() / 2;|const char * env = getenv("ACEMUSIC_THREADS"); int n = env ? atoi(env) : (int) std::thread::hardware_concurrency() / 2;|' \
    "$ACE_DIR/src/cpp/src/backend.h"
  grep -q ACEMUSIC_THREADS "$ACE_DIR/src/cpp/src/backend.h"
  cmake -S "$ACE_DIR/src/cpp" -B "$BUILD" -DLLAMA_BUILD_TOOLS=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release > /tmp/ace-cmake.log
  cmake --build "$BUILD" -j"$(nproc)" --target acemusic-lm acemusic-audio llama-quantize >> /tmp/ace-cmake.log 2>&1 \
    || { tail -40 /tmp/ace-cmake.log; exit 1; }
  (cd "$ACE_DIR" && uv sync -q)
  ls "$BUILD"/acemusic-lm "$BUILD"/acemusic-audio
}

models() {
  local base=https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/$ACE_HF_REV
  local llama=$BUILD/_deps/llama-src
  mkdir -p "$MODELS/gguf"
  while read -r f; do
    mkdir -p "$MODELS/$(dirname "$f")"
    curl -fsSL --retry 5 --retry-all-errors -o "$MODELS/$f" "$base/$f"
  done < "$HERE/model_files.txt"
  du -sh "$MODELS"
  uv venv -q -p 3.12 /tmp/convenv
  VIRTUAL_ENV=/tmp/convenv uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  VIRTUAL_ENV=/tmp/convenv uv pip install -q transformers sentencepiece protobuf safetensors numpy "$llama/gguf-py"
  local P=/tmp/convenv/bin/python C=$ACE_DIR/src/cpp/convert
  $P "$llama/convert_hf_to_gguf.py" "$MODELS/lm" --outfile /tmp/lm-f16.gguf --outtype f16
  $P "$C/convert_lm.py" --gguf /tmp/lm-f16.gguf --lm "$MODELS/lm" --out /tmp/lm.gguf
  rm -f /tmp/lm-f16.gguf "$MODELS/lm/model.safetensors"
  "$(find "$BUILD" -name llama-quantize -type f -perm -u+x | head -1)" /tmp/lm.gguf "$MODELS/gguf/lm-Q8_0.gguf" Q8_0
  rm -f /tmp/lm.gguf
  $P "$C/convert_dit.py" --dit "$MODELS/dit" --out "$MODELS/gguf/dit.gguf"
  $P "$C/convert_audio_decoder.py" --decoder "$MODELS/decoder" --out "$MODELS/gguf/decoder.gguf" --f16
  find "$MODELS" -name '*.safetensors' -delete
  du -sh "$MODELS"; ls -la "$MODELS/gguf"
}

# The audio worker reads only the vocabulary from lm.gguf; the 8-bit file has the same one.
# (Made after the models are downloaded from the run's artifact, which would copy a link.)
link() { ln -sf lm-Q8_0.gguf "$MODELS/gguf/lm.gguf"; }

"$@"

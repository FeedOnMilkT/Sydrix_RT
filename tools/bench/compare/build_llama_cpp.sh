#!/usr/bin/env bash
# Clones llama.cpp at one pinned release tag and builds llama-bench (scripts/dev bench) and
# llama-server (scripts/dev agent --llama, scripts/dev tasks) with Metal, outside the repo
# (development-conventions.md §3: model-side tools live under $SYDRIX_HOME). The comparison
# numbers in tools/bench/run_bench.py are only meaningful for this exact tag + commit, so both
# are hard-coded here and checked after cloning. To move the pin: pick the newest release tag
# (`git ls-remote --tags https://github.com/ggml-org/llama.cpp.git`, numeric bNNNN order), update
# the two constants, and re-run; then regenerate the baselines and note the change in the report.
set -euo pipefail

LLAMA_CPP_REPO="https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_TAG="b13151"
LLAMA_CPP_SHA="f7c9e791ea1695e3c3ae5912e387d707d37284d3"

SYDRIX_HOME="${SYDRIX_HOME:-$HOME/.sydrix}"
SRC_DIR="$SYDRIX_HOME/tools/llama.cpp/$LLAMA_CPP_TAG"
BUILD_DIR="$SRC_DIR/build"
export PATH="/opt/homebrew/bin:$PATH"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  mkdir -p "$(dirname "$SRC_DIR")"
  # A shallow clone of the tag is enough: we never check out another revision.
  git clone --depth 1 --branch "$LLAMA_CPP_TAG" "$LLAMA_CPP_REPO" "$SRC_DIR"
fi

head_sha="$(git -C "$SRC_DIR" rev-parse HEAD)"
if [[ "$head_sha" != "$LLAMA_CPP_SHA" ]]; then
  echo "error: $SRC_DIR is at $head_sha, expected $LLAMA_CPP_SHA (tag $LLAMA_CPP_TAG)" >&2
  echo "       remove the directory and re-run to get a clean clone" >&2
  exit 1
fi

# Only what the two need: Metal backend, no examples/tests, no network at build time (curl and the
# web UI would download during configure), no shared libraries.
# --fresh: a build directory from before an update of Xcode names an SDK that is gone.
cmake --fresh -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_SUBPROCESS=ON
cmake --build "$BUILD_DIR" --config Release --target llama-bench llama-server \
  -j "$(sysctl -n hw.ncpu)"

echo "llama.cpp $LLAMA_CPP_TAG ($LLAMA_CPP_SHA)"
for name in llama-bench llama-server; do
  bin="$BUILD_DIR/bin/$name"
  if [[ ! -x "$bin" ]]; then
    echo "error: build finished but $bin is missing" >&2
    exit 1
  fi
  echo "$bin"
done

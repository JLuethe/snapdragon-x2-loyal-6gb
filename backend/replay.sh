#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
runtime=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/llama.cpp
lib=$runtime/build/bin
mkdir -p build
flags=(-std=c++17 -O2 -I"$runtime/ggml/include" -L"$lib" -Wl,-rpath,"$lib")
c++ "${flags[@]}" kernels/fixture.cpp -lggml-cpu -lggml-base -o build/fixture
build/fixture "${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/loyal-6gb.gguf"
c++ "${flags[@]}" backend/replay.cpp -lggml -lggml-cpu -lggml-base -o build/replay
build/replay build/rows.bin

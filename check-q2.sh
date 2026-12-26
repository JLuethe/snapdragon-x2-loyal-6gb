#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
s=$d/llama.cpp
mkdir -p build
c++ -std=c++17 -march=armv8.7-a+dotprod+i8mm -O3 -I"$s/ggml/include" kernels/q2.cpp \
    -L"$s/build/bin" -Wl,-rpath,"$s/build/bin" -lggml-cpu -lggml-base -o build/check-q2
exec build/check-q2 "$d/loyal-6gb.gguf" "$d/loyal-q2.gguf"

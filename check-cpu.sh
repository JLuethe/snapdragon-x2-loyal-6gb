#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
s=$d/llama.cpp
mkdir -p build
c++ -std=c++17 -march=armv8.7-a+dotprod+i8mm -O3 -I"$s/ggml/include" kernels/test.cpp \
    -L"$s/build/bin" -Wl,-rpath,"$s/build/bin" -lggml-cpu -lggml-base -o build/check-cpu
exec build/check-cpu "$d/loyal-6gb.gguf"

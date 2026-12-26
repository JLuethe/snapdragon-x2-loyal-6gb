#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
s=$d/llama.cpp
case "${1:-}" in
  "") report=block ;;
  --attention) report=layer ;;
  *) echo "usage: $0 [--attention]" >&2; exit 2 ;;
esac
mkdir -p build
c++ -std=c++17 -O3 -march=armv8.7-a+dotprod+i8mm -I"$s/include" -I"$s/src" -I"$s/ggml/include" \
  kernels/block.cpp -L"$s/build/bin" -Wl,-rpath,"$s/build/bin" -lggml-cpu -lggml-base -o build/block
build/block "$d/loyal-6gb.gguf" "$d/loyal-q2.gguf" "$@" | tee "build/$report.csv"

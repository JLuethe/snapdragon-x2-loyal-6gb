#!/usr/bin/env bash
set -euo pipefail
root=${LOYAL_HOME:-"$HOME/local-ai/loyal-x2"}
src=$root/llama.cpp
lib=$src/build/bin
c++ -std=c++17 -O2 -Wall -Wextra -I"$src/ggml/include" -I"$src/ggml/src" \
    "$(dirname "$0")/probe.cpp" -L"$lib" -Wl,-rpath,"$lib" -lggml-cpu -lggml-base -o "$root/probe"
exec "$root/probe" "$root/loyal-6gb.gguf"

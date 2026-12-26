#!/usr/bin/env bash
set -euo pipefail
root=${LOYAL_HOME:-"$HOME/local-ai/loyal-x2"}
src=$root/llama.cpp
lib=$src/build/bin
cmake --build "$src/build" -j "${JOBS:-1}" --target llama
c++ -std=c++17 -Wall -Wextra -I"$src/ggml/include" -I"$src/include" \
    "$(dirname "$0")/preflight.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama -o "$root/preflight"
exec "$root/preflight" "$root/loyal-6gb.gguf"

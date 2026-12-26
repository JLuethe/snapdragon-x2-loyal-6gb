#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
s=$d/llama.cpp
exec 9>"$d/convert.lock"
flock -n 9
c++ -std=c++17 -O3 -Wall -Wextra -I"$s/include" -I"$s/ggml/include" convert.cpp \
  -L"$s/build/bin" -Wl,-rpath,"$s/build/bin" -lggml-base -o "$d/convert"
exec "$d/convert" "$d/loyal-6gb.gguf" "$d/loyal-q2.gguf" "$d/tensors.csv"

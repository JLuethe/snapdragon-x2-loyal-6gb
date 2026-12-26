#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
lib=$d/llama.cpp/build/bin
g=$PWD/build/loyal-ggml
h=$g/src/ggml-hexagon
out=$PWD/build/v81
c++ -std=c++17 -O1 -I"$g/include" -I"$g/src" -I"$h" -I"$h/htp" -I"$out" backend/check.cpp \
    -Wl,-rpath,"$out:$lib" -L"$out" -L"$lib" -lggml-loyal -lggml-base -o build/check-host
build/check-host "$d/loyal-6gb.gguf"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}
s=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/llama.cpp
python backend/overlay.py "$s"
g=$PWD/build/loyal-ggml
h=$g/src/ggml-hexagon
out=$PWD/build/v81
cmake -S "$h/htp" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$h/htp/cmake-toolchain.cmake" -DHEXAGON_SDK_ROOT="$sdk" \
    -DHEXAGON_TOOLS_ROOT="$tools" -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv21_v81
inc=(-I"$out" -I"$sdk/incs" -I"$sdk/incs/stddef" -I"$h/htp")
"$sdk/ipc/fastrpc/qaic/bin/qaic" -I"$sdk/incs" -I"$sdk/incs/stddef" -o "$out" "$h/htp/htp_iface.idl"
cc -fPIC -O2 "${inc[@]}" -c "$out/htp_iface_stub.c" -o "$out/stub.o"
c++ -std=c++17 -fPIC -O2 -DNDEBUG -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    "${inc[@]}" -I"$h" -I"$g/include" -I"$g/src" -shared "$h"/*.cpp "$out/stub.o" \
    -L"$s/build/bin" -Wl,-rpath,"$s/build/bin" -lggml-base -ldl -pthread -o "$out/libggml-loyal.so"
cmake --build "$out" -j1

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
g=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/llama.cpp/ggml
h=$g/src/ggml-hexagon
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
mkdir -p build
c++ -std=c++17 rpc/test.cpp -o build/resident-test
build/resident-test
patch -s -o build/backend.cpp "$h/ggml-hexagon.cpp" < rpc/resident.patch
"$sdk/ipc/fastrpc/qaic/bin/qaic" -I"$sdk/incs" -I"$sdk/incs/stddef" -o build "$h/htp/htp_iface.idl"
c++ -std=c++17 -fPIC -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -Ibuild -Irpc \
    -I"$h" -I"$h/htp" -I"$g/src" -I"$g/include" -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -c build/backend.cpp -o build/backend.o

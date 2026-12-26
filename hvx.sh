#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}/Tools
mkdir -p build
runtime=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/llama.cpp
lib=$runtime/build/bin
c++ -std=c++17 -O2 -I"$runtime/ggml/include" kernels/reference.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml-base -o build/reference
build/reference > build/reference.h
case ${1:-synthetic} in
  synthetic) test_src=sim ;;
  replay)
    test_src=replay
    c++ -std=c++17 -O2 -I"$runtime/ggml/include" kernels/fixture.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml-cpu -lggml-base -o build/fixture
    build/fixture "${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/loyal-6gb.gguf" ;;
  *) echo "Usage: ./hvx.sh [synthetic|replay]" >&2; exit 2 ;;
esac
q=$sdk/rtos/qurt/computev81/include
src=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}/llama.cpp/ggml/src/ggml-hexagon/htp
sed "/HTP_TYPE_Q2_0    = 42,/i\    HTP_TYPE_TQ1_0 = 34," "$src/htp-ops.h" > build/loyal-ops.h
cc=("$tools/bin/hexagon-clang++" -Ibuild -I"$q" -I"$q/qurt" -I"$q/posix" -mcpu=v81 -mhvx=v81 -mhvx-length=128B -O2 -std=c++17 -G0)
"${cc[@]}" -fPIC -c kernels/hvx.cpp -o build/hvx.o
"${cc[@]}" "kernels/$test_src.cpp" build/hvx.o -lm -o "build/hvx-$test_src"
sim=("$tools/bin/hexagon-sim")
if [[ -n ${SIM_LIBS:-} ]]; then sim=(qemu-x86_64-static -E "LD_LIBRARY_PATH=$SIM_LIBS" "${sim[@]}"); fi
cd build
"${sim[@]}" -mv81 --simulated_returnval "./hvx-$test_src"

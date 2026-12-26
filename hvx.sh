#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}/Tools
q=$sdk/rtos/qurt/computev81/include
mkdir -p build
cc=("$tools/bin/hexagon-clang++" -I"$q" -I"$q/qurt" -I"$q/posix" -mcpu=v81 -mhvx=v81 -mhvx-length=128B -O2 -std=c++17 -G0)
"${cc[@]}" -fPIC -c kernels/hvx.cpp -o build/hvx.o
"${cc[@]}" kernels/sim.cpp build/hvx.o -lm -o build/hvx-sim
sim=("$tools/bin/hexagon-sim")
if [[ -n ${SIM_LIBS:-} ]]; then sim=(qemu-x86_64-static -E "LD_LIBRARY_PATH=$SIM_LIBS" "${sim[@]}"); fi
cd build
"${sim[@]}" -mv81 --simulated_returnval ./hvx-sim

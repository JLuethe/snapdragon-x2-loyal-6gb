#!/usr/bin/env bash
# Raw completion with the patched upstream example. Use on an idle machine.
set -euo pipefail
root=${LOYAL_HOME:-"$HOME/local-ai/loyal-x2"}
model=$root/loyal-6gb.gguf
[[ -f "$model" ]] || { echo "Run ./setup.sh first" >&2; exit 1; }
check_idle() {
    if pgrep -u "$UID" -f '(^|[ /])(quality\.py|long_v81\.py|phase35\.sh|llama-bench)( |$)' >/dev/null; then
        echo 'A known benchmark is active. Skipping full-model execution.' >&2
        exit 75
    fi
}
check_idle
cmake --build "$root/llama.cpp/build" -j "${JOBS:-1}" --target llama-simple
check_idle
exec "$root/llama.cpp/build/bin/llama-simple" -m "$model" -ngl 0 -n 8 \
    "${1:-The capital of France is}"

#!/usr/bin/env bash
# Build a standalone ARM64 CPU distribution from verified source archives.
set -euo pipefail
cd "$(dirname "$0")"
base=${LOYAL_HOME:-$HOME/local-ai/loyal-x2}
mkdir -p "$base" build
work=$(mktemp -d "$base/package.XXXXXXXX")
echo "$work" >&2
export LOYAL_HOME="$work"
for file in source.tar.gz loyal.patch; do
    if [[ -f "$base/$file" ]]; then cp "$base/$file" "$work/"; fi
done
export CFLAGS="-ffile-prefix-map=$work=/src -ffile-prefix-map=$PWD=/project"
export CXXFLAGS="$CFLAGS"
./setup.sh runtime
cmake --build "$work/llama.cpp/build" -j "${JOBS:-2}" --target llama
python build-cpu.py
python compare.py build
pkg="$work/loyal-x2-arm64"
mkdir -p "$pkg/runtime/experimental"
cp loyal setup.sh compare.py README.md BENCHMARKS.md LICENSE "$pkg/"
cp "$work/llama.cpp/LICENSE" "$pkg/LICENSE-llama.cpp"
cp "$work/trace" "$pkg/runtime/"
cp -L "$work/llama.cpp/build/bin/"{libllama,libggml,libggml-base,libggml-cpu}.so.1 "$pkg/runtime/"
cp "$work/experimental/libllama.so.1" "$pkg/runtime/experimental/"
curl -fsSL --retry 3 https://huggingface.co/LoyalAI/loyal-6gb/resolve/5a1e0aadca6e25468146e0ef18e1f191102de693/LICENSE -o "$pkg/LICENSE-LoyalAI"
cat >"$pkg/NOTICE" <<'TEXT'
Loyal 6GB ARM64 community CPU runtime
Source and build instructions https://github.com/JLuethe/snapdragon-x2-loyal-6gb
Includes llama.cpp (MIT, see LICENSE-llama.cpp), modified with the LoyalAI
explicit-post Hadamard patch (Apache 2.0, see LICENSE-LoyalAI).
The experimental library adds paired NEON, Q8_K activation matching,
fused Hadamard and graph validation changes by Jpluethe.
No model weights or Qualcomm SDK libraries are included.
TEXT
cat >"$work/clean.cmake" <<'CMAKE'
file(RPATH_REMOVE FILE "${FILE}")
CMAKE
for f in "$pkg"/runtime/{trace,*.so.1,experimental/*.so.1}; do
    cmake "-DFILE=$f" -P "$work/clean.cmake"
    if strings "$f" | grep -F "$HOME/" > /dev/null; then
        echo "Private build path in $f" >&2
        exit 1
    fi
done
tar -C "$work" -czf build/loyal-x2-arm64.tar.gz loyal-x2-arm64
(cd build && sha256sum loyal-x2-arm64.tar.gz > SHA256SUMS)

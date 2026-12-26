#!/usr/bin/env bash
set -euo pipefail
root=${LOYAL_HOME:-"$HOME/local-ai/loyal-x2"}
mkdir -p "$root"
cd "$root"
revision=5a1e0aadca6e25468146e0ef18e1f191102de693
base=1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c
url=https://huggingface.co/LoyalAI/loyal-6gb/resolve/$revision
fetch() {
    local file=$1 hash=$2 source=$3
    if [[ ! -f "$file" ]]; then
        curl -fLSs --retry 5 --limit-rate "${RATE:-20M}" -C - -o "$file.part" "$source"
        echo "$hash  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    else
        echo "$hash  $file" | sha256sum -c -
    fi
}
exec 9>.setup.lock
flock -n 9 || { echo 'Setup is already running' >&2; exit 1; }
case ${1:-all} in
    model|all)
        fetch loyal-6gb.gguf fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079 "$url/loyal-6gb.gguf"
        [[ ${1:-all} == model ]] && exit 0 ;;
    runtime) ;;
    *) echo 'Usage: ./setup.sh [model|runtime|all]' >&2; exit 2 ;;
esac
fetch source.tar.gz b529c6955021d857770c66827abf3139377442f1ac0245ba75031cfd772691e1 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$base"
fetch loyal.patch ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6 "$url/runtime/llama-cpp-explicit-post.patch"
if [[ ! -d llama.cpp ]]; then
    tmp=$(mktemp -d ./source.XXXXXXXX)
    tar xf source.tar.gz -C "$tmp" --strip-components=1
    (cd "$tmp" && git apply ../loyal.patch)
    mv "$tmp" llama.cpp
fi
cd llama.cpp
git apply --reverse --check ../loyal.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH=armv8.7-a+dotprod+i8mm
cmake --build build -j "${JOBS:-1}" --target ggml

#!/usr/bin/env bash
# Build the loader against the patched llama.cpp tree and its shared libraries.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 LLAMA_SOURCE LLAMA_LIBRARY_DIR OUTPUT_SO" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -O3 -march=x86-64-v3 -shared -fPIC \
    -I"$1/include" -I"$1/ggml/include" "$root/engram.cpp" \
    -L"$2" -lllama -lggml-base -o "$3"

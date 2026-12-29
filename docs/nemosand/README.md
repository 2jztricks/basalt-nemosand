# Mistral 5 Nano Unbound + NemoSand M4

This branch reproduces a single-stream text experiment on two unequal Blackwell GPUs. The model generates with the Nano Unbound MXFP4 weights and their native MTP drafter. A DeepSeek V4.1 Flash Engram file supplies additional embeddings through the M4 sparse adapter. No second DeepSeek decoder runs.

- [Timings and comparisons](performance.md) and [raw evidence](evidence/README.md)
- [Precision, model changes and limitations](../precision/nemosand.md)
- [Controlled fixture driver](../../tools/nemosand/README.md), [asset manifest](../../tools/nemosand/assets.json) and [other experiments](../../tools/nemosand/experiments/README.md)
- [Settings from a single-card configuration tested on two cards](settings.md)

## Four-slot service

The [R112 service profile](../../tools/nemosand/experiments/m4-vision-batch/README.md) adds four shared slots, a 1,048,576-token limit, dynamic vision and disk restore. It includes a two-patch reconstruction from a pinned revision, configuration examples and paired measurements. The [history and prefetch trials](../../tools/nemosand/experiments/history-prefetch/README.md) explain the choice of the earlier R86 engine. The instructions below describe the original single-stream baseline.

## Scope and provenance

The base is [Basalt 468552bf](https://github.com/jesdga95/basalt/commit/468552bf6a082ac527a7133d749c5702ff7da019). This private copy omits upstream workflow files at the tip of main and retains the release's CUDA 13.0 minimum in CMake. Normal builds leave the experiment off. Only enable it for this specific Linux x86-64, Mistral 5, one-slot setup. No support is claimed for vision, multi-user isolation, tensor parallel execution, other models or production traffic.

The M4 helper and integration derive from [NemoSand v0.2.1](https://github.com/RNA4219/NemoSand/tree/7a3903452055d2e687830d4bf6d5c79ad57c23a6). Read the [included MITNC-1.0 terms](../../tools/nemosand/LICENSE.NemoSand) for NemoSand and derivative material before using or sharing it. Basalt retains its own [license](../../LICENSE). Model files, adapter and donor have separate terms. This repository contains no weights, local binaries, customer prompts, host configuration, credentials or conversation cache files.

## Build on a Linux x86-64 build host

Use a recent C++20 toolchain, CMake, Ninja, CUDA 13 with sm_120 support and Python 3.9+. Run from this checkout. Use a fresh build directory. The pinned upstream Basalt build sets its executable output to the source tree's bin directory.

```bash
export BASALT_ROOT="$PWD"
cmake -S . -B build-m4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=mistral5 -DBASALT_NEMOSAND_M4=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_CUDA_RUNPATH=OFF \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
cmake --build build-m4 --target basalt -j 8
```

The loader reads both vocabularies with a pinned, patched llama.cpp. Keep these sources and build outputs outside this repository. The shell snippet assumes a new working directory.

```bash
export DEPS="$(mktemp -d)"
git clone https://github.com/RNA4219/NemoSand.git "$DEPS/NemoSand"
git -C "$DEPS/NemoSand" checkout --detach 7a3903452055d2e687830d4bf6d5c79ad57c23a6
git clone https://github.com/ggml-org/llama.cpp.git "$DEPS/llama"
git -C "$DEPS/llama" checkout --detach 66ec941668edabe27c88a0dfcd1c2a4825d6ceea
patches="$DEPS/NemoSand/patches/llama_cpp_b13522"
git -C "$DEPS/llama" apply "$patches/llama.h.diff" "$patches/nemochonk.cpp.diff"
git -C "$DEPS/llama" apply "$BASALT_ROOT/tools/nemosand/tokenizer.patch"
cmake -S "$DEPS/llama" -B "$DEPS/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=ON \
  -DGGML_CCACHE=OFF -DLLAMA_BUILD_NUMBER=13522 -DLLAMA_BUILD_COMMIT=66ec94166
cmake --build "$DEPS/build" --target llama -j 8
bash tools/nemosand/helper.sh "$DEPS/llama" "$DEPS/build/bin" "$DEPS/ns.so"
export LD_LIBRARY_PATH="$DEPS/build/bin:${LD_LIBRARY_PATH:-}"
```

For separate build and inference hosts, transfer the engine, shared libraries, helper and matching Basalt data directory, including the draft vocabulary. Set the library path on the inference host. Load a trusted helper only. The engine executes the shared library named by NS_LIB.

## Prepare assets and run

Obtain the exact files in [assets.json](../../tools/nemosand/assets.json) from their pinned sources. Keep both Unbound GGUF shards together. The donor header supplies the tokenizer. The separate 208,902,215,392-byte Q8_0 lookup file must be readable by the process. Place the adapter directory in the asset directory with the relative names in the manifest. Verify the archive before extraction. Model and cache data belong outside version control.

```bash
export ASSETS=/path/to/verified-assets
python3 tools/nemosand/profile.py --assets "$ASSETS" --check
python3 -B tools/nemosand/test_sources.py
python3 -B tools/nemosand/test_bench.py
python3 -B tools/nemosand/verify_evidence.py
python3 tools/nemosand/bench.py --suite greedy --output results.json -- \
  python3 tools/nemosand/profile.py --assets "$ASSETS" \
  --engine "$BASALT_ROOT/bin/basalt" --helper "$DEPS/ns.so"
```

The check reads every file and checks SHA-256. Normal launch checks the sizes and small adapter hashes only. The launcher clears inherited NS and NEMOSAND overrides, chooses one child process and uses its standard streams. There is no HTTP listener. For the JSON fixture use the match suite with a fresh output name. Exit code 3 retains results for inspection when greedy IDs differ.

## What runs

| Component | Choice and effect |
| --- | --- |
| M4 | Resolve the last eight tokens against mapped donor rows. Stage the host lookup and apply the gate and projection on GPU at alpha 0.8. The adapter changes the target function. |
| Expert layout | Enable the MXFP4 sector layout for 28 target blocks with the second device active. Keep the draft block in its original layout. |
| Arithmetic | Share latent Q8 codes, align CPU rounding and activation evaluation with CUDA, and group block products consistently. |
| Fused verification | NS_MK_MASK=2 fuses the weighted merge of ten expert slots and RMS normalization on eligible windows of at most four rows. Other layers and drafting still issue separate kernels. |
| Placement | NS_LAYER_COUNTS assigns a 29-entry weight vector totaling 2,929. It was chosen using eight unrelated prompts. The tier can resize to available memory and promote experts dynamically. In the reference run the peer held 148 experts per block and the primary held 2,929 copy slots. |
| Transfers | NS_PEER_PIPE=3 sends packed input with the plan and returns peer results into the host slots. Transfers were host mediated. No assumption of direct PCIe peer access. |
| CPU | NS_GRAIN=3 splits the eligible down projection into 12 groups of 64 rows. Eleven workers plus the coordinator were used in the original run. OMP_NUM_THREADS=16 is separate. |
| Recurrent projection | NS_DENSE=0 preserves the original layout. The paired layout was slower. |
| Runtime | GPU order 0,1 by PCI bus, peer mode, one slot, FP8 KV, 262,144 maximum context, spec 4, reserve 512 MiB primary, 1,280 MiB peer and 8,192 MiB host. Both reuse caches disabled. |

The [launcher](../../tools/nemosand/profile.py) is the authoritative list of flags, placement weights and environment names. Check startup for both devices, the M4 alpha, donor activation, pool size, actual tier capacities and MXFP4 sectors. Run the tests on an idle system and record clocks and power caps separately. Switching the build flag off and rebuilding from a clean directory restores the upstream engine path. Never point a production service at this research build without separate qualification.

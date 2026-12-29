# Reproducing the expert placement trials

Start from [the R86 source set and run parameters](https://github.com/2jztricks/basalt-nemosand/blob/a52542ab3d389b2cc4be43cbd935e5c16ffcc377/tools/nemosand/experiments/verifier-split/settings.md) at commit `a52542ab3d389b2cc4be43cbd935e5c16ffcc377`. Use the R86 research changes, including its R67 dependencies. Each placement patch is an independent addition to that build. The [file list](sources.csv) gives input and output hashes for the affected files. Both builds used CUDA 13.0 on Linux x86-64 targeting SM 120a. The unmodified R86 binary is the control.

Set `D` to this folder's absolute path. From a separate engine source tree, choose R100, R101 or R104. Apply one patch per tree. Build the engine with the R86 compilation settings. The placement header is in `src`. Include this directory when compiling both affected translation units. A separate C++ test checks slot mapping, capacity and ownership.

```sh
trial=R101
git apply --check "$D/$trial.patch"
git apply "$D/$trial.patch"
clang++ -I src -I include -DBASALT_NEMOSAND_M4=1 -std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined "$D/$trial-test.cpp" -o "$trial-test"
"./$trial-test"
```

The measured setup has exactly 2,929 primary slots and one helper with 146 to 148 slots per layer before redistribution. The patch sets an experimental, process-wide layout at initialization. Use one process per setting. Start with the R86 environment including the following values.

```sh
export NS_ADMIT=3 NS_TILE_FEED=0 NS_SINGLE_MASK=1 NS_QUARTER_MASK=0 NS_WIDTH_PLAN=2
```

Override both variables below together for the selected mode. Launch the native one-slot engine with the R86 arguments. Use temperature 0.6, top-p 0.95 and top-k 20. The short forward order uses seeds 1, 211 and 3, with conversation followed by prose. Reverse both orders for the second batch. The long ledger uses greedy decoding. Each trial requires a fresh process, zero prompt reuse, equal placement capacities across a pair, identical input and output token IDs and byte-matching forced scores. The workload and score probes are described in [the R86 report](https://github.com/2jztricks/basalt-nemosand/blob/a52542ab3d389b2cc4be43cbd935e5c16ffcc377/tools/nemosand/experiments/verifier-split/README.md).

## Control

```sh
export NS_PEER_MAP=0
export NS_LAYER_COUNTS='276 276 276 216 257 152 96 73 128 20 30 39 73 22 104 30 87 20 114 102 70 20 20 36 20 20 58 107 187'
```

## R100 mode 1

```sh
export NS_PEER_MAP=1
export NS_LAYER_COUNTS='276 252 252 216 233 128 96 73 128 32 42 39 73 34 104 30 87 32 114 102 70 32 32 36 32 32 58 107 187'
```

## R100 mode 2

```sh
export NS_PEER_MAP=2
export NS_LAYER_COUNTS='276 228 228 216 209 104 96 73 128 44 54 39 73 46 104 30 87 44 114 102 70 44 44 36 44 44 58 107 187'
```

## R100 mode 3

```sh
export NS_PEER_MAP=3
export NS_LAYER_COUNTS='276 204 204 216 185 80 96 73 128 56 66 39 73 58 104 30 87 56 114 102 70 56 56 36 56 56 58 107 187'
```

## R101 mode 1

```sh
export NS_PEER_MAP=1
export NS_LAYER_COUNTS='276 228 228 216 209 104 96 105 128 20 30 71 73 22 104 54 87 20 114 126 70 20 20 68 20 20 106 107 187'
```

## R101 mode 2

```sh
export NS_PEER_MAP=2
export NS_LAYER_COUNTS='276 228 228 216 209 104 96 105 128 20 30 71 73 22 104 54 87 20 114 126 70 20 20 68 20 20 106 107 187'
```

## R104 mode 1

Use the R101 mode 1 environment above with `R104.patch` alone. It includes the placement changes and reorders physical slots so that contractions retain the R86 draft count. This also changes the code in `src/core/expert_tier_plan.cpp`. Test the per-layer prefixes and every supported memory limit before use.

```sh
clang++ -I src -I src/core -std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined "$D/R104-cuts.cpp" -o check-cuts
./check-cuts
```

With a 2,449-slot partial restoration, look for `NS_DRAFT_RANKS mapped=2449 draft=168`. The amount returned depends on free GPU memory. The initial snapshots in `placements.csv` describe allocation before the long prompt. For the long run, use `draft-ranks.csv` to see the memory changes during use.

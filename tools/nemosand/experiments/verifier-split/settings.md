# Controlled run parameters

The test used the native stdin interface with one newly loaded engine process per arm. The engine arguments are below.

```text
--max-context 262144 --kv fp8 --spec 4 --vram-reserve-mib 512 --ram-reserve-mib 8192 --pool-workers 11 --peer-reserve-mib 1280 --max-running 1 --gpu 0,1 --gpu-mode peer --prompt-cache 0 --conversation-cache-min-tokens 8192 --conversation-cache-mib 0
```

All experiments use the following environment. Asset paths come from the verified helper setup.

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
OMP_NUM_THREADS=16
NEMOSAND_REQUIRED=1
NEMOSAND_ENGRAM_AUTO=1
NEMOSAND_WKV_Q8=0
NEMOSAND_ALPHA0=0.80
NEMOSAND_ALPHA1=0.00
NEMOSAND_TAU0=0.05
NEMOSAND_TAU1=0.00
NEMOSAND_SMOOTH_TEMP0=0.00
NEMOSAND_PREFILL_ONLY=0
NEMOSAND_PHASE_ENABLE=0
NEMOSAND_THINK_BRIDGE=0
NEMOSAND_WINDOW=8
NEMOSAND_READ_AHEAD=1
NS_ASYM=2
NS_ASYM_PATH=2
NS_ASYM_ROWS=4608
NS_ASYM_WARM=72
NS_BRANCH=2
NS_CALIB=0
NS_DENSE=0
NS_DRAFT_MARGINAL=100
NS_EARLY_RMS=1
NS_ENGRAM_AHEAD=2
NS_FOLD_BACK=1
NS_FOUR=1
NS_GRAIN=3
NS_GRID=2
NS_JOINT=4
NS_JOINT_MASK=1048575
NS_JOINT_PROBE=0
NS_JOINT_ROWS=3072
NS_JOINT_WIDTH=4
NS_JOIN_MODE=0
NS_L2HEAD=0
NS_LAYER_COUNTS=276 276 276 216 257 152 96 73 128 20 30 39 73 22 104 30 87 20 114 102 70 20 20 36 20 20 58 107 187
NS_MIRROR_PACK=1
NS_MK_MASK=2
NS_PEER_PIPE=3
NS_R10_PREP=0
NS_RETURN_DMA=0
NS_STAGE=2
NS_VECTOR=2
NS_WARM_NEXT=2
NS_WIDTH_PLAN=2
NS_LAZY_VALUE=1
NS_DONOR_SIDE=3
```

## Per-run environment

R83 enables the expert admission experiment through `NS_ADMIT`. R84 uses `NS_TILE_FEED` to schedule input transfers and projection work on GPU 1. R85 uses `NS_HEAD_FOLD` to fuse the recurrent path. R87 uses `NS_QUARTER_FOLD=1` for the four-block version. The R86 confirmation build uses `NS_ADMIT`, `NS_TILE_FEED`, `NS_SINGLE_MASK` and `NS_QUARTER_MASK`. The two masks must be disjoint. Bit 0 selects width 1 and bit 3 selects width 4. Zero selects the control path in each build. Use a fresh process for each configuration. Do not set `NS_BORROW_DRAFT`.

The timing runs use the native Basalt stdin interface, with diagnostic destinations for `--ppl-out` and `--draft-log` supplied separately. No production prompt history, weights or cache data are included. Each short run scores the same two public Basalt prompts in three seeded draws each with temperature 0.6, top-p 0.95 and top-k 20. The output cap is 1,200 tokens including reasoning. The first order is conversation then prose for each seed in 1, 211, 3. The second order is prose then conversation for 3, 211, 1. The files record the order actually used.

## Recreate an experimental source set

Build from [the R67 reference](https://github.com/2jztricks/basalt-nemosand/blob/36cd415fae158e022a218ba720a8973958a82e74/tools/nemosand/experiments/deferred-m4/README.md). Place its rows.cu and session_forward.cpp plus [experts.cpp at 36cd415](https://github.com/2jztricks/basalt-nemosand/blob/36cd415fae158e022a218ba720a8973958a82e74/src/models/mistral5/experts.cpp) together in an empty scratch directory outside the checkout. Define D as the absolute directory holding this report. For example, to reproduce the combined experiment run

```sh
shasum -a 256 -c "$D/R67.sha256"
git apply --check "$D/R86.patch"
git apply "$D/R86.patch"
shasum -a 256 -c "$D/R86.sha256"
```

Use the resulting files in their respective R67 build locations. Each patch in this report starts from R67. Apply one patch per scratch tree. The builds used CUDA 13.0 for SM 120a on Linux x86-64.

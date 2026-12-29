# Controlled run parameters

The test used the native stdin interface with one newly loaded engine process per arm. The engine arguments are below.

```text
--max-context 262144 --kv fp8 --spec 4 --vram-reserve-mib 512 --ram-reserve-mib 8192 --pool-workers 11 --peer-reserve-mib 1280 --max-running 1 --gpu 0,1 --gpu-mode peer --prompt-cache 0 --conversation-cache-min-tokens 8192 --conversation-cache-mib 0
```

Both builds use the following environment. Asset paths come from the verified helper setup.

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

For the experimental build, set `NS_BORROW_DRAFT=1`. The control uses the unmodified R67 binary. Both builds keep the same target, M4 donor, weights, quantization and cache settings. Use a fresh process for each load.

The baseline and candidate were cross-compiled for Linux x86-64, SM 120a with the same CUDA 13.0 toolchain. Each run used the native engine via stdin. The flags above are per-process benchmarking options. Treat the space-separated NS_LAYER_COUNTS value as one environment string. No server listens on a port. CPU and CUDA inputs for this incremental patch are identified in base.sha256 and new.sha256.

| Native Linux engine | SHA-256 |
|---|---|
| R67 |  |
| R81 |  |

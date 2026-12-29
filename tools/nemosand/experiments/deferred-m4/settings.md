# Controlled run parameters

These are research options in the R67 build. They require the earlier custom CUDA kernels and the M4 loader. They are not standard Basalt options. Paths to the pack, tokenizer, helper library, logs and donor files are omitted.

The test used the native stdin interface with one newly loaded engine process per arm. The engine arguments are below.

```text
--max-context 262144 --kv fp8 --spec 4 --vram-reserve-mib 512 --ram-reserve-mib 8192 --pool-workers 11 --peer-reserve-mib 1280 --max-running 1 --gpu 0,1 --gpu-mode peer --prompt-cache 0 --conversation-cache-min-tokens 8192 --conversation-cache-mib 0
```

The same experimental environment values were set across the four final loads. The load table in modes67.csv records the values of NS_LAZY_VALUE and NS_DONOR_SIDE. The two switches use 0 and 0 in the reference, 1 and 3 together in the candidate.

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
```

All loads used the same Unbound MXFP4 weights and DeepSeek M4 scale 0.8. Each sampled request used temperature 0.6, top-p 0.95 and top-k 20. Greedy requests used temperature zero and seed 9126.

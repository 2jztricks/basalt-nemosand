# Controlled run parameters

These are research options in the R67 build. They require the earlier custom CUDA kernels and the M4 loader. They are not standard Basalt options. Paths to the pack, tokenizer, helper library, logs and donor files are omitted.

The test used the native stdin interface with one newly loaded engine process per arm. The engine arguments are below.

```text
--max-context 262144 --kv fp8 --spec 4 --vram-reserve-mib 512 --ram-reserve-mib 8192 --pool-workers 11 --peer-reserve-mib 1280 --max-running 1 --gpu 0,1 --gpu-mode peer --prompt-cache 0 --conversation-cache-min-tokens 8192 --conversation-cache-mib 0
```

The baseline uses the R67 modes below.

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

All timed runs use the same Nano Unbound MXFP4 weights with DeepSeek M4 scale 0.8. Sampling uses temperature 0.6, top-p 0.95 and top-k 20. The draft and score output files are local diagnostics.

## Source and variants

Use the R67 source set documented in the [Basalt experiment directory](../deferred-m4/README.md). The patch paths in this directory assume a scratch directory with the seven flat files in R67.sha256. Apply R67-R75.patch first. R76 and R77 are independent patches against R75. Each delta was reapplied to a clean copy and all seven files were verified against the corresponding SHA-256 manifest. The patches assume the existing Studio build environment and the same prior engine modifications. They are experimental, with no change to the live service.

| Test | Control | Candidate | Additional checks outside timing |
|---|---|---|---|
| R75 | NS_BAND8=0 | NS_BAND8=2 | NS_BAND_CHECK=1 with direct wide launches |
| R76 | NS_DONOR_EXTEND=4 | NS_DONOR_EXTEND=32 | NS_DONOR_RECHECK=1 |
| R77 | NS_REDUCE_WARP=0 | NS_REDUCE_WARP=4 or 8 | NS_BAND_CHECK=1 for widths one to four |

Set NS_BAND8=0 for R76 and R77. Leave diagnostic variables unset for timing. The R77 audit uses the original full 5080 calculation on each primary input and checks every output word of the combined split. Its audit log still uses the earlier NS_BAND8 label.

For R75 and R76, each process ran native Basalt conversation and prose at 1,200 generated tokens per prompt, then 200-object JSON at an 8,192 cap. Seed 1 ran conversation first, seed 3 ran prose first. For R77 each process ran conversation and prose with seeds 1, 211 and 3. The second order reversed both seeds and prompt order. Each timed request used a fresh prompt, with zero reused tokens. Capped rates count all generated tokens, including reasoning. No timing includes manually supplied tokens in generation rates.

The saved-score check uses the native score path with score_top=256. Three prefix-boundary cases of four rows each and two 127-row continuations forced at widths 1 and 4 produce the original 520 rows. Two 84-row continuations forced at each of widths 5 through 8 add 672 rows. Each 1,192-row file is compared byte for byte with the matching seed's reference. These are top-score comparisons for a finite set of prompts. They cannot establish identity to an unquantized checkpoint.

CPU validation in cpu_check.py uses NumPy to test the output lane mapping, each set of 32 shared-memory banks and FP32 addition order. It reproduces 327,680 final values in total. Non-finite inputs are outside this test. The on-device checks are separate.

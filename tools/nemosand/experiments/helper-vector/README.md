# Vectorized helper projection on Nano M4

The 256-thread variant improved pooled throughput by 0.38% over the previous short-attention path in this test. Both orders were positive. Two passes are too few to distinguish a durable gain this small from timing noise. This experiment leaves the live service and default engine unchanged.

| Helper schedule | Conversation tok/s | Prose tok/s | Pooled tok/s | First / reverse pooled change |
|---|---:|---:|---:|---:|
| Original, 512 threads | 265.02 | 265.90 | 265.46 | reference |
| Vector, 512 threads | 265.05 | 266.38 | 265.71 | +0.38% / −0.18% |
| Vector, 256 threads | 265.82 | 267.13 | 266.47 | +0.52% / +0.25% |

The 256-thread conversation change was +0.52% and +0.08% in the two orders. Prose gained +0.51% and +0.42%. The pooled time per pass moved from 7.100 to 7.073 ms, including 6.276 to 6.266 ms in verification. The host wait counter for the second card averaged 5,337 and 5,309 ms per load respectively. That counter includes overlapping work. It cannot be added to the measured gain.

## Layout

Each of the 32 recurrent input projections can give the 5060 Ti a different suffix of the weight matrix. The experiment keeps 16-row boundaries and reorganizes bytes inside each tile at load time. Each CUDA lane reads the original four fragments in one aligned 16-byte load with a 128-byte L2 prefetch hint. Scale bytes are stored separately within the tile. The helper uses a cooperative grid with 72 blocks. The 256-thread schedule uses 109 registers per thread, the 512-thread schedule 64. Neither reported spills. This grid handles activation staging and projection. The full model still uses multiple kernels.

The rejected prototype transposed the lane and vector indices. A round trip through its own layout could pass while the GPU read the wrong weights. The corrected test reconstructs each original read from physical lane ID and rejects that prototype. Run `python3 layout.py` with NumPy to check all 14,598,144 bytes of a random 4,608-row projection.

## Reproduction and limits

Apply R60.patch to the R58 experiment after checking R58.sha256. Check R60.sha256 afterward. This is a source delta for the experimental engine. Use R58 mode 2 with NS_STAGE=2, NS_GRID=2 and NS_ASYM_PATH=2. NS_VECTOR selects the control (0), 512-thread variant (1), or 256-thread variant (2). The build uses one slot, Unbound MXFP4 with M4 at 0.8, FP8 KV, 262,144-token capacity, 11 CPU workers, peer expert placement, asynchronous asymmetric projection splitting and a four-row neural window. All six loads used 4,263 helper slots and an identical primary copy plan. Slots differed from the historical 267.41 conversation run. Compare matched loads here.

Order was 1, 0, 2, 2, 0, 1. Each load ran the two short Basalt conversation and prose prompts at temperature 0.6, top-p 0.95 and top-k 20. Seeds 1, 211 and 3 ran in opposite order on the second pass. Zero prompt reuse. Each generation reached its 1,200-token cap including reasoning. Rates divide total emitted tokens by total decode time. All 43,200 emitted IDs including repeats and 72 forced top-256 score rows matched reference byte for byte. Six unique replies and twelve distinct score rows cannot certify distributional equivalence. Run `python3 verify.py` to compare input, output and score digests with R51 and recalculate rates.

The [short-attention experiment](../short-attention/README.md) provides the R58 source delta and earlier timing comparisons.

[Separate diagnostic](diagnostic.md) includes JSON, near-full context and a measurement of verification throughput on known continuations.

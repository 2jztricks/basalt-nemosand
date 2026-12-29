# Compact reductions in Nano M4

R63 kept only the four usable columns of each eight-column tensor operation in the final reduction. The RTX 5080 version was the best of three options in both orders. Conversation moved from 267.43 to 269.06 t/s. Prose moved from 267.07 to 268.61 t/s. Using the same layout on the RTX 5060 Ti as well gave a smaller improvement. This is a research patch. The default engine is unchanged.

## Measurements

Each mode ran two loads with six requests per load. The first three numeric columns are generated tokens/s, including reasoning. Each pooled rate divides total emitted tokens by total decode time. Changes compare each mode with mode zero of that binary. Timings are milliseconds per pass across both workloads.

| Build | Mode | Conversation | Prose | Pooled | Pooled change by order | Verify | Whole pass |
|---|---|---:|---:|---:|---:|---:|---:|
| R63 | 0 · R60 control | 267.43 | 267.07 | 267.25 | +0.00% / +0.00% | 6.231 | 7.053 |
| R63 | 1 · Compact on primary | 269.06 | 268.61 | 268.84 | +0.51% / +0.67% | 6.213 | 7.011 |
| R63 | 2 · Compact on both | 268.65 | 268.13 | 268.39 | +0.44% / +0.41% | 6.219 | 7.023 |
| R64 | 0 · R63 primary | 267.73 | 267.45 | 267.59 | +0.00% / +0.00% | 6.222 | 7.044 |
| R64 | 1 · More projections | 268.05 | 267.61 | 267.83 | +0.36% / -0.18% | 6.216 | 7.037 |
| R64 | 2 · More projections with staged loads | 267.99 | 267.52 | 267.76 | +0.18% / -0.06% | 6.214 | 7.039 |

R63 saved 0.042 ms per pass across the two prompts. About 0.019 ms of that appeared in verification. Draft and commit timings also varied. Only two load orders were tested. A difference this small could include timing drift. These figures do not support adding up small gains from earlier builds as if they were independent.

R64 gave up its small gains when the load order reversed. The R63 configuration retested as R64 mode zero measured 267.73 conversation and 267.45 prose. Treat 269.06 as the faster paired trial. No consistent additional gain was established in R64.

## What ran

- R63 changes shared memory for the recurrent input projection. The original implementation stores one partial sum per output and warp at a padded stride. The candidate writes four columns per warp into 64 contiguous float locations, reads across warps at stride 64 and keeps the original addition order. The helper kernel's shared allocation shrinks from 4,608 to 2,048 bytes. The new primary kernel uses 4,096 bytes. Both compiled without spills. The unchanged helper still uses vectorized loads and a cooperative grid.
- R64 keeps the R63 primary variant and extends the change to regular unpaired projections with input widths 1,536, 3,072 or 4,096, up to 8,192 output features, and one to four positions during decoding. Mode 2 stages the first immutable weight fragments before the producer finishes, leaving activation reads after the dependency wait. Both alternatives compiled with zero spill stores and loads. Larger windows retain their original code path.
- Nano Unbound MXFP4 used the M4 donor at 0.8, FP8 KV, 262,144-token capacity, 11 CPU workers, one stream, a four-row neural window and asymmetric projection splitting alongside peer expert placement. The two short Basalt conversation and prose fixtures used temperature 0.6, top-p 0.95 and top-k 20. Both orders generated 1,200 tokens per request. The seed order was 1, 211, 3 and then reversed. There was zero prompt reuse. Counts exclude prefill, rejected tokens, speculative overrun and supplied score rows.
- R63 mode order was 1, 0, 2, 2, 0, 1. R64 order was 2, 0, 1, 1, 0, 2. Compare within each build. Each test matched six reference responses and 12 distinct forced top-256 score rows at prefixes of 319, 321 and 2,048 tokens. Including repeats the two builds checked 86,400 emitted IDs and 144 score rows. This checks a sample of output behavior on short prompts. It does not establish full distribution parity, accuracy relative to unquantized weights or speed with a filled cache.
- Neither change makes the entire model a single persistent kernel. At 1.972 committed tokens per conversation pass, 800 t/s requires 2.465 ms including verification, draft and commit. R63 mode 1 took 7.329 ms.

## Reproduction

The experimental deltas apply in order to the six files in the R60 helper-vector source set. Check the SHA-256 manifest at each step. R63 uses R60 mode 2 with NS_FOUR set to 0, 1 or 2. R64 fixes NS_FOUR at 1 and selects NS_NARROW 0, 1 or 2. The switches are confined to the experiment. The binaries are identified in [the request table](requests.csv). Run layout.py with NumPy to check both warp layouts, all four widths and a bad-stride control. Run verify.py to recalculate rates and compare digests with R51. Raw model files and private inputs are excluded.

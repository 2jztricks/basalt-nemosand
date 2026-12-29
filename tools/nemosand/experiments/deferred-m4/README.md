# Exact zero gates and concurrent Engram lookup

**Both optimizations together raised conversation from 267.80 to 272.23 tokens/s and prose from 267.54 to 271.88.** The same binary ran all four loads. The candidate matched the reference on every generated token and all logged score rows in this test. Serving defaults are unchanged.

## Both changes together

The decisive comparison turned both changes on, off, off and on. Each load ran the two short Basalt prompts at three seeds before any other measurements. The seed order was reversed for the last two loads. All four loads used the same placement and binary. The first pair then ran the long-context tests. The last pair instead ran eight previously unused prompts, including two in Greek, at temperature zero and a 384-token cap. The eight tokenized inputs were fixed before testing either setting on them. No settings changed in response to their outputs.

| Workload | Both off, t/s | Both on, t/s | Change | Replies per arm |
|---|---:|---:|---:|---:|
| Conversation | 267.80 | 272.23 | +1.65% | 6 |
| Prose | 267.54 | 271.88 | +1.62% | 6 |
| Conversation and prose pooled | 267.67 | 272.06 | +1.64% | 12 |
| Eight new prompts | 257.50 | 263.69 | +2.40% | 8 |
| Conversation after 260,888 input tokens | 229.79 | 231.35 | +0.68% | 1 |

The short tests gained 1.87% pooled in the first order and 1.41% in reverse. Measured verification time in conversation fell from 6.512 to 6.416 ms per pass. The two sides used exactly 3,651 conversation passes each. All eight new prompts got faster, with one timing per prompt and setting. Their total decode time fell from 11.930 to 11.650 seconds. The 22 matched reply pairs, including the ledger, each contain the same token IDs, 18,948 per arm. All four loads produced the same 520-row score digest. This establishes sample identity. It cannot certify identical scores for every input or equivalence to the full-precision model.

[Combined measurements](combined.csv) · [Test settings](settings.md) · [Eight new prompts](tasks.csv) · [Recalculate the comparisons](verify.py)

## Individual changes

In the trial comparing overlap variants on Mistral 5 Nano Unbound MXFP4 with M4, mode 3 reached **271.66 conversation and 271.06 prose tokens/s**. Outputs matched the R63 reference on this sample. These are isolated research builds. Neither patch changes the serving path.

| Build and modification | Conversation | Prose | Both | Both by load order | Verify ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| R66 full projection | 268.32 | 267.84 | 268.08 | 268.31 / 267.86 | 6.217 | 7.031 |
| R66 defer values | 269.88 | 269.88 | 269.88 | 269.66 / 270.09 | 6.175 | 6.984 |
| R67 defer values, serial lookup | 269.90 | 269.80 | 269.85 | 269.76 / 269.94 | 6.180 | 6.985 |
| R67 overlap lookup and upload | 271.31 | 270.94 | 271.12 | 271.04 / 271.21 | 6.136 | 6.952 |
| R67 also overlap key projection | 271.66 | 271.06 | 271.36 | 271.45 / 271.27 | 6.133 | 6.946 |

Rates divide generated tokens by decode time. Both columns of timings cover all conversation and prose passes. R66 saved 0.047 ms per pass. R67 saved a further 0.039 ms compared with its own serial control. The last two R67 options were separated by just 0.24 t/s pooled. That difference is too small to call the projection a reliable independent win. The sampled output and scores agree. This is neither a full BF16 quality evaluation nor a claim of universal identity.

## What the kernels do

1. **R66** computes the first 3,072 rows of the donor's 6,144 by 6,144 matrix. These are the keys needed for the original gate. If all rows in a one-to-four-token window have exactly zero gate, the value half contributes zero. Avoiding that read saves 36 MiB of logical weight traffic per qualifying pass. Otherwise the value kernel uses the same FP32 reduction order and applies the result to the third stream. The guard checks finite FP16 weights at load, rejects potentially overflowing inputs, nonfinite states and negative zeros. Wide windows retain the original path. No expert is skipped.
2. **R67** starts the remaining donor lookup on a separate CUDA stream after the ordinary inputs are staged. It reuses up to two validated early rows. A host function fills pinned memory and a copy uploads it. Mode 3 also computes the keys there. A recorded event is waited on before the first consumer, including captured graphs. A host fence protects the request history. The host function makes no CUDA calls. The main GPU can do the independent work preceding the second mixer during this interval.

## Checks

- R66 computed the old and new residuals on the same inputs. Through the last recorded checkpoint, 689 of 723 narrow windows qualified for the shortcut. There were 36 rows requiring values out of 1,816. All 16,736,256 checked float words across three residual streams matched. The comparison ran with the full projection available, independent of the timings. See [checkpoints](checks.csv).
- The R67 audit compared the asynchronously supplied donor codes against a second lookup over the same token IDs. Through 832 windows and 1,925 rows all 11,827,200 values matched. This check covers the data at the first consumer, before projection in audit mode. See [checkpoints](side-checks.csv).
- In all ten timed loads, six generated replies per load matched the R63 output token IDs. All ten loads' 520-row score files also matched the expanded asymmetric reference byte for byte. These logs cover three groups of four scores and 254 fixed positions at each of widths one and four, with 256 choices per position. Repeated positions are not independent. The tests used the same six prompt and seed pairs throughout.
- [verify.py](verify.py) checks the request digests, placement, order, and rates. [guard.py](guard.py) checks the numerical guards in NumPy. Both are separate from the hardware tests. The CUDA compiler reported zero spill loads and stores in the new gate and value kernels. There is no stand-alone GPU microbenchmark or full precision quality-suite result. These are research deltas for a single text session.

## What 800 would require

In the overlap comparison on conversation, R67 mode 3 generated 1.972 tokens per 7.259 ms pass. At the same yield the entire pass would need to fit in 2.465 ms. Eliminating all time outside the existing 6.418 ms verification would only give about 307 t/s.

Looking only at ordinary width-four conversation windows, the mean verification time was 7.098 ms over 954 observations. A hypothetical perfect four-token pass at that price with free drafting gives **564 t/s**. Reaching 800 on four tokens requires 5 ms including all work. A different drafter that can sustain wider windows or substantially faster verification is needed. The estimate holds the measured price fixed and is not a hardware limit. [Per-width observations](verification-summary.csv) omit lookup windows and the first 16 windows per reply. [Raw timing rows](verification.csv) contain no text.

## Test conditions and reproduction

An RTX 5080 and RTX 5060 Ti at power limits of 360 and 180 W ran the asymmetric projection split with peer expert placement. There were 2,929 primary slots, 4,263 helper slots and 11 CPU workers. M4 multiplier 0.8, FP8 KV, 262,144-token capacity, one text session, spec 4, no prompt reuse. The native Basalt conversation and prose fixtures contain 39 and 22 tokens. Each reply generated 1,200 tokens including reasoning, with temperature 0.6, top-p 0.95 and top-k 20. These are native engine measurements using the Basalt prompts through the stdin protocol. They are separate from community score submissions.

For R66 the load order was 1, 0, 0, 1. Set NS_LAZY_VALUE to 0 for control, 1 for deferred values, or 2 for the diagnostic. For R67 the order was 1, 0, 3, 3, 0, 1. Hold NS_LAZY_VALUE at 1 and set NS_DONOR_SIDE to 0 for serial, 1 for overlap, 2 for audit, or 3 for overlap with projection. The first round used seeds 1, 211 and 3, the second the reverse. Each seed runs conversation before prose. The new binaries also change the order of ordinary input staging, which is why each change has its own control. The R67 audit does not combine with the R66 audit. The experiments assume one fresh engine process per load.

Use the [R63](../compact-reduction/README.md) six-file source set and its primary compact reduction, plus the early donor code. In a separate scratch directory use the branch's streams.cu at 7572d2b91 and check branch.sha256. Apply prior.patch there to recover the tested bridge and early_donor.hpp. Check base.sha256. Apply R66.patch with git apply and check R66.sha256. R67.patch then changes streams.cu and the R63 session_forward.cpp. Check R67.sha256. These deltas are for the experimental build. They do not form a self-contained replacement for the model source tree.

[R66 requests](requests.csv) · [R66 rates](rates.csv) · [R66 loads](modes66.csv) · [R67 requests](side-requests.csv) · [R67 rates](side-rates.csv) · [R67 loads](modes67.csv)


## Near the context limit

A separate paired trial used the same R67 executable. Both changes ran first and the full projection with serial lookup second. Six sampled replies and the score checks preceded each pair of long prompts. Neither long input reused prompt tokens.

| Test | Prompt tokens | Read, both off | Read, both on | Output tokens | Off t/s | On t/s |
|---|---:|---:|---:|---:|---:|---:|
| Five-code ledger | 261,888 | 28.36 s | 28.45 s | 76 | 122.03 | 122.46 |
| Conversation after shipping records | 260,888 | 28.36 s | 28.26 s | 1,200 | 229.79 | 231.35 |

All output IDs matched within each pair and matched the two archived long responses. The ledger returned the expected answer with all five codes. These are single trials. The 0.1-second swings on reading are too small to treat as an improvement. The ledger used greedy decoding with seed 9126. The conversation used the same sampling settings as the short trial with seed 1. [Per-request measurements](direct.csv)

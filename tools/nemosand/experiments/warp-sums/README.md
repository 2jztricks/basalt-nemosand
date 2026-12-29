# Nano M4 on asymmetric GPUs

The eight-row CUDA reduction led the short conversation run. Keep the existing default while a mixed-request stall remains unresolved. Conversation measured **272.73 t/s** against 272.06 (+0.25%). Prose measured **270.96 t/s** against 271.05 (-0.03%). The difference is small. The 800 t/s conversation target remains open.

## Short replies on the same binary

| Final sum | Conversation t/s | Prose t/s | Pooled t/s | Pooled change by order | Faster pairs |
|---|---:|---:|---:|---:|---:|
| Reference | 272.06 | 271.05 | 271.55 | Baseline | — |
| 4 rows per warp | 271.81 | 271.06 | 271.44 | +0.36% / -0.44% | 6/12 |
| 8 rows per warp | 272.73 | 270.96 | 271.84 | +0.13% / +0.08% | 8/12 |

The control uses R67 settings within the same executable. Each variant generated 14,400 tokens, including reasoning. These were two loads with opposite execution orders, each with three seeds for both native Basalt prompts. Each reply stopped at 1,200 tokens. The order changed some draft windows even for the same seed. The control and both variants had identical decisions within each order. This is a paired kernel experiment using Basalt's native input protocol. It does not award a community benchmark score.

The original 5080 kernel assigned all 16 partial sums of an output to one thread. The new CUDA kernel divides that work within a warp. A gap of four or eight floats between tiles lets all 32 lanes read different shared memory banks. Shuffle instructions complete the same FP32 addition tree. The 5060 Ti still computes its original suffix while CPU experts run concurrently. All three kernel versions use 64 registers, one barrier and zero spill loads or stores. Shared memory per block is 4,096, 4,352 or 4,608 bytes.

## Complete replies and long context

| Request | Generated per variant | Control t/s | 8 rows t/s | Change |
|---|---:|---:|---:|---:|
| Complete conversations | 3,745 | 282.86 | 284.20 | +0.47% |
| Complete prose | 2,816 | 273.74 | 274.60 | +0.31% |
| Eight other prompts | 3,072 | 258.30 | 262.05 | +1.45% |
| 260,888 input, 1,200 generated | 1,200 | 230.10 | 228.92 | -0.51% |
| 261,888 input, 76 generated | 76 | 123.20 | 123.44 | +0.19% |

The five-code ledger read in 28.31 s against 28.44 s for the control. Both returned the exact 76-token expected reply. The long chat used a separate 260,888-token input, leaving room for 1,200 generated tokens. Both arms matched all output IDs on all 14 requests. Against older saved responses, 28 of 28 matched exactly. The four complete replies per arm stopped naturally under a 16,384-token cap. Throughput includes reasoning. The eight other prompts were greedy and capped at 384 generated tokens each.

**Reliability issue.** A first attempt ran the four complete replies and then the extra prompts consecutively. After five of those extra prompts, the next request stalled. The primary GPU reported high utilization at approximately 63 W while the helper was idle. The process was stopped, and the nine completed replies matched their previous output IDs. That incomplete sequence is excluded from paired rates. The succeeding tests put complete replies and the two long prompts in one process per variant and the eight other prompts in a separate process per variant. The eight-row variant ran first on complete and long replies, second on the eight other prompts. This is one pair per workload. The cause of the stall remains open. Splitting the trials does not establish a fix.

[Extended comparison](extended-summary.csv) · [Per-request results](extended.csv)

## Accuracy checks

The two new kernels each matched the original full 5080 calculation on 675,348,480 FP32 values. Every sampled output ID, verification width, accepted length and logged confidence matched within each ordered comparison. Each score file matched the corresponding 1,192-row reference byte for byte. Before the extended checks there were 60 timed generations (121,524 output tokens). These comparisons test equivalence to the starting Unbound MXFP4 pack with FP8 KV and M4 at 0.8. No new comparison with full-precision weights or full-vocabulary KL measurement was made.

## Where time goes

Across the six short conversation replies for the R77 control, 3,592 of 3,652 verification passes used two to four rows. Checking them took 86.552% of all decode time. Widths five through 32 accounted for 0.699%. On this trace, making the entire latter group free while keeping decisions unchanged would reach only 273.98 t/s.

The control measured 1.972 outputs per pass, 6.407 ms of verification and 0.840 ms elsewhere. A hypothetical 2× verification speedup would yield 487.61 t/s with the same acceptance. Reaching 800 at that reduced cost needs 3.23 outputs per pass. Larger proposals usually increase verification cost. These figures are estimates.

## Two earlier tests

* **R75** split recurrent input projections at widths five through eight. The conversation result was 271.15 versus 271.10 t/s. Throughput on supplied continuations fell 0.26%. In those two conversation replies only one pass out of 1,212 used these widths. R74 had stalled on repeated score requests. R75 drains earlier work before first capture of a new wide shape and keeps the extra comparison outside those graphs. All four widths captured and replayed in the timed runs. The exact cause of the earlier stall remains unresolved. This path stays disabled.
* **R76** extended concurrent Engram lookup and projection to windows through 32. Supplied passages improved 0.74% at widths five through eight and 0.61% at 16, 24 and 32. Live conversation measured 270.61 versus 270.80 t/s. Structured JSON measured 936.35 versus 934.92 t/s. Both workloads changed direction between orders. Keep the four-row limit. The hardware check logged at least 12,146,688 identical projection values.

The 5080 held 2,929 expert copies. Paired timings used 4,292 helper slots on the 5060 Ti. Earlier research sometimes used 4,263. Compare each change with its own control. The engine reported host-mediated peer exchange. The 262,144-token setting is capacity. The native short prompts had 39 and 22 tokens. Each throughput rate divides total generated tokens by total native decode seconds. Supplied continuations are always separate.

## Evidence

[Settings and source patches](settings.md) · [Paired summary](summary.csv) · [Requests](generated.csv) · [Performance by order](orders.csv) · [Check values](accuracy.csv) · [Binary and score digests](checksums.csv) · [Windows](windows.csv) · [Supplied passages](supplied.csv) · [Speed budgets](compound.csv)

Use Python 3 to run verify.py to recompute the rates and budgets and check recorded digests for agreement. The separate cpu_check.py test uses NumPy. The archive excludes weights, prompts, completions, live configuration files and raw performance logs.

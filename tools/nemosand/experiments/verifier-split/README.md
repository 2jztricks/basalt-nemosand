# Mistral 5 Nano on an RTX 5080 and RTX 5060 Ti

**R86 won all 12 short pairs against the R67 executable.** Conversation increased from 271.12 to 272.49 tokens/s (+0.51%) and prose from 270.35 to 271.54 (+0.44%). The pooled gain was 0.27% in the first order and 0.68% in reverse. The eight other prompts were effectively tied. This is a small workload-dependent improvement. The change remains experimental.

The useful combination was to prioritize expert promotions on layers with several CPU jobs and to fuse the recurrent calculation on single-row passes only. Assigning four GPU blocks to each head slowed verification. Replacing the helper's cooperative input transfer also failed to improve both test orders. The changes leave the default engine and serving configuration untouched.


The direct R86 comparison covered 26 replies and 25,309 generated token IDs per build. Every ID matched, including the 1,200-token reply after 260,888 input tokens. It ran at 231.73 tokens/s against 230.98 on R67. Both builds retrieved all five ledger codes.

## Short Basalt runs

The native engine used Unbound MXFP4 with NemoSand M4 at 0.8, a 262,144-token capacity, FP8 KV, 11 CPU workers and one user. Basalt runs in peer mode. The experiment splits recurrent projections asymmetrically between the two GPUs. The expert tier has 2,929 primary slots and 4,234 or 4,263 helper slots. The GPU power limits were 360 W and 180 W. The short prompts have 39 and 22 tokens. Each answer has a 1,200-token cap including reasoning.

| Build | Change | Conversation t/s | Prose t/s | Pooled t/s | Verify ms/pass | Pooled change | Faster pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| R83 | R67 logic | 271.54 | 270.78 | 271.16 | 6.1400 | reference | — |
| R83 | Retry every miss | 271.99 | 271.23 | 271.61 | 6.1326 | +0.17% | 9/12 |
| R83 | Busy layer and kept row | 270.99 | 270.40 | 270.70 | 6.1441 | -0.17% | 6/12 |
| R83 | Busy layers first | 272.03 | 271.32 | 271.67 | 6.1326 | +0.19% | 10/12 |
| R84 | R67 logic | 270.92 | 270.74 | 270.83 | 6.1424 | reference | — |
| R84 | Staged input | 270.84 | 270.70 | 270.77 | 6.1503 | -0.01% | 6/12 |
| R84 | Asynchronous copy | 264.35 | 265.87 | 265.11 | 6.2839 | -2.05% | 0/12 |
| R84 | Spread input across blocks | 270.33 | 270.62 | 270.48 | 6.1492 | -0.07% | 6/12 |
| R85 | R67 logic | 270.71 | 270.83 | 270.77 | 6.1372 | reference | — |
| R85 | One block per head | 271.08 | 271.02 | 271.05 | 6.1471 | +0.10% | 8/12 |
| R87 | R67 logic | 270.48 | 270.74 | 270.61 | 6.1520 | reference | — |
| R87 | Four blocks per head | 268.76 | 268.43 | 268.60 | 6.1917 | -0.74% | 0/12 |
| R86 | R67 executable | 271.12 | 270.35 | 270.73 | 6.1402 | reference | — |
| R86 | Combined candidate | 272.49 | 271.54 | 272.01 | 6.1206 | +0.47% | 12/12 |

Each percentage compares with the control in its own build and test order. R83 through R85 and R87 keep the executable identical within each experiment. R86 uses the original R67 executable as its control. The calculation divides total emitted tokens by total native decode time. It excludes loading and prompt reading. The pooled column contains only conversation and prose. The standard Basalt composite includes structured JSON and has different weights.

**Quality checks.** All 174 short replies reproduced the stored R67 token IDs, covering 208,800 emitted IDs across repeated trials. Each of the 29 short loads also reproduced 1,192 forced top-256 score rows byte for byte against its matching order. These are repeated measurements on two prompts and three seeds. They support exact agreement on those cases. They cannot establish equivalence on every possible input, or fidelity to the original unquantized model. No previous prompt was reused.

**Capacity control.** The helper's available memory varied across loads. All comparisons require identical helper slot counts, prompts and seeds within a pair. The [separate records](different-capacity.csv) retain 18 replies whose control had a different number of slots. Those replies and six control replies with no matched candidate contribute no speed ratios. Each percentage uses only the baseline runs matched to that variant, so the overall baseline row can cover a different mix of loads.

## Longer and independent tests

| Task | Pairs | Tokens per build | R67 t/s | Combined t/s | Change |
|---|---:|---:|---:|---:|---:|
| Other prompts | 8 | 3,072 | 261.55 | 261.31 | -0.09% |
| Conversation to end | 2 | 3,745 | 283.71 | 285.10 | +0.49% |
| Prose to end | 2 | 2,816 | 273.46 | 274.27 | +0.30% |
| Padded conversation | 1 | 1,200 | 230.98 | 231.73 | +0.32% |
| Five-code ledger | 1 | 76 | 122.25 | 123.74 | +1.22% |

The 14 paired replies matched on all 10,909 output IDs per build.

The 261,888-token ledger took 28.43 s to read on R67 and 28.35 s on the candidate. Both returned the five codes in the expected answer. The padded conversation started after 260,888 input tokens. It is a different test from short conversation at 262K capacity.

## What changed

### R83 expert placement

The cache admission experiment changes eligibility for a later GPU promotion after the router has selected the experts. It keeps victim selection and the hotness margin. Mode 1 gives every missed expert a chance. Mode 2 also considers committed misses if at least four distinct experts in the layer require CPU work. Mode 3 gives all misses in such layers an immediate chance and suppresses rejected-only promotions when the layer has at most two misses. A promotion changes future placement, never which experts the router requests.

The first 3,584 eligible passes in each run give equal observation windows. Excess jobs count the jobs beyond three in each layer and pass. Promotion counts cover the complete process, including score tests.

| Policy | Host jobs | Excess jobs | Promotions |
|---|---:|---:|---:|
| R67 logic | 227,779 | 33,659 | 50,929 |
| Retry every miss | 217,555 | 30,782 | 56,737 |
| Busy layer and kept row | 225,872 | 32,257 | 51,885 |
| Busy layers first | 231,108 | 31,590 | 49,866 |

Retrying every miss cut CPU jobs but increased promotions. Mode 3 traded more total CPU jobs for fewer bursts and fewer promotions. The speed difference was small in both orders.

### R84 input transfer on the 5060 Ti

The reference uses a cooperative CUDA grid to stage the compact activation and wait for every block before computing its projection. Mode 1 puts a short copy kernel and independent output tiles on the same stream. Mode 2 uses an asynchronous copy before the same output tiles. Mode 3 distributes 512-byte chunks across more blocks while retaining the cooperative grid. All paths use the same dot product and reduction order.

### R85 recurrent megakernel

The [m5x description](https://github.com/lxe/m5x) suggested keeping the recurrent calculation on chip. This independent CUDA implementation assigns each of 24 heads a 1,024-thread block. A warp holds two state rows. The block convolves, normalizes, updates the recurrence, applies gates and writes Q8_1 codes. It still saves the inputs, normalized vectors and coefficients for an accepted-prefix replay. The downstream matrix projection stays separate. The compiler reported 64 registers per thread, 13,440 bytes of shared memory and zero spill loads or stores. The [layout check](check-layout.py) covers four draft widths and 25 split points.

### R87 four independent blocks per head

With 24 heads, the one-block design can occupy only 24 multiprocessors at once. The second version divides the 64 state rows into four slices per head. The four blocks each prepare the query and keys, and only the first writes those records for replay. A smaller second kernel normalizes the gated output and saves coefficients. No block polls another block.

### Choosing widths for the combined run

The one-block path reduced mean and median verification time at width one in both orders. Widths two through four were slower in both orders. Width one occurred on 99 of 7,647 passes. The width table covers the one- to four-row windows. Ten wider windows also contributed to total elapsed time. The width-one savings totaled 3.726 ms across those replies. The mean is sensitive to slow passes. This result is small enough that the direction can change between runs.

| Width | First order mean change, µs | Reversed order mean change, µs | First order median, µs | Reversed order median, µs |
|---|---:|---:|---:|---:|
| 1 | -28.83 | -47.78 | -10.00 | -16.00 |
| 2 | +7.16 | +4.16 | +8.00 | +7.00 |
| 3 | +14.75 | +14.08 | +13.00 | +11.00 |
| 4 | +5.04 | +16.57 | +7.00 | +16.00 |

### R86 combined test

The candidate combines the R83 cache policy with single-row fusion. The full R85 path increased pooled decode speed by 0.10% in its own run despite higher mean verification time. R87 ran more GPU blocks and lost all 12 short pairs. The run numbers describe development branches. The final confirmation was measured last.

The candidate used `NS_ADMIT=3`, `NS_TILE_FEED=0`, `NS_SINGLE_MASK=1` and `NS_QUARTER_MASK=0`. The first two switches select expert admission and activation delivery. Each of the last two masks selects the draft widths that use one or four blocks per head. Unselected widths run the original kernels.

## Distance to 800 t/s

The candidate committed 1.969 conversation tokens per pass at 7.227 ms per pass. Verification accounted for 6.394 ms. At unchanged acceptance, 800 t/s needs 2.462 ms per pass, leaving 1.629 ms for verification if other costs hold. At the current pass time it would need 5.78 outputs per pass, beyond a four-row neural window. A longer draft can also cost more to verify. These are conditional calculations, not a hardware limit.

## Reproduce the comparisons

See the [build and runtime settings](settings.md) and [rate checker](verify.py). Run `python3 verify.py` from this folder to recalculate throughputs, counts and paired checks from the exported counters and digests. The original validation compared raw arrays and score files locally. The package omits generated text, raw scores, machine identifiers, local paths and weights.

- [All completed loads in measurement order](audit.csv)
- R83 [source patch](R83.patch) · [load checks](heads83-loads.csv) · [individual requests](heads83-pairs.csv) · [rates by order](heads83-summary.csv)
- R84 [source patch](R84.patch) · [load checks](heads84-loads.csv) · [individual requests](heads84-pairs.csv) · [rates by order](heads84-summary.csv)
- R85 [source patch](R85.patch) · [load checks](heads85-loads.csv) · [individual requests](heads85-pairs.csv) · [rates by order](heads85-summary.csv)
- R87 [source patch](R87.patch) · [load checks](heads87-loads.csv) · [individual requests](heads87-pairs.csv) · [rates by order](heads87-summary.csv)
- R86 [source patch](R86.patch) · [load checks](heads86-loads.csv) · [individual requests](heads86-pairs.csv) · [rates by order](heads86-summary.csv)
- [Verification time differences at each width](widths.csv). Negative values mean the candidate took less time.
- [Long and held-out comparisons](extended.csv)

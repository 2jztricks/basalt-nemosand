# Ranked draft experts on two unequal GPUs

**Keep R67 as the default.** R81 puts up to 96 more draft experts on the primary GPU. It improved the number of tokens committed per pass, but longer passes left total throughput almost unchanged on the two short text prompts. The patch is opt-in and experimental.

| Text tests | Replies per build | R67 t/s | R81 t/s | Change |
|---|---:|---:|---:|---:|
| First pair, conversation | 3 | 272.04 | 266.22 | -2.14% |
| First pair, prose | 3 | 271.79 | 269.06 | -1.01% |
| Two further pairs, conversation | 6 | 271.65 | 273.45 | +0.66% |
| Two further pairs, prose | 6 | 271.28 | 273.92 | +0.97% |
| All three pairs, conversation | 9 | 271.78 | 271.00 | -0.29% |
| All three pairs, prose | 9 | 271.45 | 272.28 | +0.31% |
| All three pairs, both | 18 | 271.61 | 271.64 | +0.01% |
| Eight other prompts twice | 16 | 260.24 | 262.74 | +0.96% |

The first pair used 148 experts per layer on the helper. A separate control process then saw 146 instead of 148. It stopped at the placement check, before it had a paired candidate. The two repeat pairs both ran with 146 and used opposite orders. All three complete pairs are included. Engram lookup pauses reached 8–10 ms in multiple intervals of the first candidate. The measured times include those pauses. The measurements do not identify their underlying cause.

At 148 helper experts per layer, the extra copies brought the draft layer from 187 + 148 to 283 + 148. All 2,929 existing primary slots kept their allocation. The average conversation pass rose from 1.969 to 2.011 outputs and from 7.245 to 7.421 ms across the three pairs. At the latter pass duration, 800 t/s would require 5.94 committed tokens per pass. The ordinary four-row path cannot do that. Longer suffix matches can pass four, particularly in structured data.

## Context and quality

| Extended checks | Replies per build | R67 t/s | R81 t/s | Change |
|---|---:|---:|---:|---:|
| Complete conversation | 2 | 284.80 | 281.40 | -1.19% |
| Complete prose | 2 | 274.92 | 277.44 | +0.92% |
| Conversation after 260,888 input tokens | 1 | 232.15 | 227.67 | -1.93% |

The ledger read 261,888 tokens in 28.46 and 28.34 seconds for R67 and R81 respectively. Both returned the reference 76 tokens with all five codes. The padded conversation read took 28.35 and 28.35 seconds, followed by 1,200 output tokens. R81 published one batch of extra copies early in this engine load. There was no second publication during the two near-capacity tests. Only those two requests exercised a nearly full context.

Across 46 matched requests, all 55,265 output IDs per build agreed. Each compared process also reproduced the corresponding 1,192 rows of teacher-forced top-256 score output byte for byte. Prefix checks, repeats at several graph widths and repeated loads do not count as independent samples. This establishes agreement on tested inputs with the original quantized M4 engine. There is no full-precision quality comparison here.

## How the pooled rate is calculated

| Three decode fixtures | Replies per build | R67 t/s | R81 t/s | Change |
|---|---:|---:|---:|---:|
| Conversation | 2 | 270.90 | 269.90 | -0.37% |
| Structured JSON | 2 | 949.88 | 944.04 | -0.61% |
| Prose | 2 | 263.83 | 268.74 | +1.86% |
| Pooled | 6 | 585.39 | 586.03 | +0.11% |

The three requests use the [0.12 fixture order, caps and temperatures](https://github.com/jesdga95/basalt/blob/v0.12.0/src/program/bench_common.hpp#L115-L119). JSON supplied 75.6% of the output. The pooled rate divides total generated tokens by total native decode seconds, following [bench_report.cpp](https://github.com/jesdga95/basalt/blob/v0.12.0/src/program/bench_report.cpp#L179-L202). These are controlled native stdin comparisons with fixed seeds, M4 and a draft log. They are ineligible for a community submission. The runs do not include the separate 16K and 64K prefill stages.

## Reproduction

Use the [R67 instructions](../deferred-m4/README.md) and [settings](settings.md) with Mistral 5 Nano 95B A7B Unbound MXFP4 and M4 at 0.8. The RTX 5080 handles dense weights, attention state and primary expert copies. The RTX 5060 Ti handles its peer experts and asymmetric projection work. Both run at stock clocks. This is a one-slot test with 11 CPU workers, 262,144-token capacity, FP8 KV, spec 4 and zero prompt reuse.

R67 is the reference for the [earlier 0.12 port comparison](../release-012/README.md). Apply the [experimental patch](R81.patch) to the R67 source set, outside the live checkout. In the following commands, D is the absolute path of this experiment directory. Build the two engines separately with the same CUDA toolchain and M4 enabled.

```sh
shasum -c "$D/base.sha256"
git apply --check "$D/R81.patch"
git apply "$D/R81.patch"
shasum -c "$D/new.sha256"
c++ -std=c++20 -Wall -Wextra -Isrc "$D/peer_test.cpp" -o peer_test
./peer_test
```

The feature waits for the existing eight-window warmup, chooses ranked pinned host experts missing from both GPUs, and stages up to 96 in batches of 48. A single publication follows the final transfer. It reserves the larger of the primary's configured floor and 512 MiB, plus an additional 160 MiB. It uses the engine's existing copy reclamation for prompt and KV growth. No GPU clock, target router, sampling, output policy or precision change is required. VRAM headroom on other configurations needs independent validation.

Each pair used a fresh process per build. Short text tests used seeds 1, 211 and 3 with conversation first or the reverse of both orders, temperature 0.6, top-p 0.95 and top-k 20. The eight other prompts used greedy sampling with a 384-token cap. Complete text replies used seeds 1 and 3 with a 16,384-token cap. The three-fixture comparisons used the same two seeds in separate pairs and greedy JSON. The generated totals include reasoning and exclude prompt reads, proposed but rejected drafts and forced scoring.

[Per-request counters](requests.csv) · [Load order and score checks](loads.csv) · [Summary](summary.csv) · [Recalculate rates](verify.py)

Run `python3 verify.py` in this directory to recompute the rates and validate the exported counters. The equality checks were performed on raw token IDs and score files before export. The sanitized counters alone cannot repeat those comparisons.

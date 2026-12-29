# Nano M4 verification and routing

Two GPUs ran one stream with 11 CPU expert workers. The engine used peer expert placement with asymmetric projection splitting, host-staged transfers, FP8 KV, Unbound MXFP4 with M4 at 0.8, a speculative window of four and 262,144 tokens of capacity. The Basalt conversation and prose prompts are short. There was no filled 262K benchmark in this series.

## Measurements

| Build | Mode | Helper slots | Conversation tok/s | Prose tok/s | Pooled tok/s | Chat ms/pass | Chat verify ms | Chat tail ms | Chat accepted/offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R57 | 1 · Early draft merge | 4292 | 268.20 | 268.24 | 268.22 | 7.359 | 6.507 | 0.844 | 49.12% |
| R57 | 2 · Short attention | 4292 | 269.26 | 269.28 | 269.27 | 7.330 | 6.507 | 0.815 | 49.12% |
| R58 | 0 · R43 control | 4234 | 266.56 | 265.71 | 266.13 | 7.368 | 6.521 | 0.839 | 49.79% |
| R58 | 3 · 267 baseline | 4234 | 265.97 | 265.49 | 265.73 | 7.384 | 6.536 | 0.840 | 49.79% |
| R58 | 1 · Fused routing | 4234 | 265.12 | 265.87 | 265.50 | 7.408 | 6.596 | 0.803 | 49.79% |
| R58 | 2 · Short attention | 4234 | 267.24 | 267.33 | 267.28 | 7.349 | 6.515 | 0.826 | 49.79% |

Each load generated six 1,200-token answers including reasoning, with zero prompt reuse. Seeds 1, 211 and 3 ran in forward order for r and reverse order for t at temperature 0.6, top-p 0.95 and top-k 20. Rates divide total emitted tokens by total decode time. The tail includes drafting and commit. Acceptance counts neural proposals only.

R57 lost its control to the helper memory guard when desktop VRAM use changed. That load exited before inference. Its two completed variants each ran once. Treat them as observations only. The earlier 267.41 conversation result used R51 mode 2 with 4,292 helper slots. R58 mode 0 uses the original R43 path. R58 mode 3 reproduces the 267 baseline schedule within the new binary. Modes 1, 2 and 3 all use the R51 helper grid and multilayer replay. Compare modes 1 and 2 against mode 3 to isolate the new changes. Mode 2 and mode 3 ran in separate batches, with two load orders apiece. Small differences can reflect warmup and timing variation.

## What changed

Both candidates maintain the keys needed later but bypass indexer queries and selection when the entire key bucket fits inside the attention limit of 2,048. This applies to the target and speculative block. Larger buckets use the original indexer. Mode 1 also moves the speculative expert merge onto the side stream. R58 mode 1 additionally partitions a grid of 256 blocks between router logits and QKV projection. The compiler reported zero spill loads and stores at all four widths. Selection and expert dispatch still wait for the grid to finish.

The forward pass still has separate layer launches, attention evaluation, expert selection and inter-device events. Neither patch is an end-to-end persistent kernel. The independent R57 and R58 patches each apply to the R51 experimental source directory. Use NS_STAGE=0 for modes 0 and 3, 1 for mode 1 and 2 for mode 2. Use NS_GRID=2 except in mode 0, where NS_GRID=0. Run python3 verify.py to check the exported digests and recalculate rates.

## Quality and limits

All 72,000 generated IDs including repeat runs matched the saved reference. All 120 forced-score rows matched byte for byte, using prefixes of 319, 321 and 2,048 tokens. This covers six distinct sampled responses and twelve distinct score rows. It does not establish full-distribution equivalence or quality at long context.


## Direct comparison with the 267 baseline schedule

Change in tokens per second relative to mode 3, using the same engine, expert placement and prompt sets.

| Mode | Conversation | Prose | Pooled | Chat forward order | Chat reverse order |
|---|---:|---:|---:|---:|---:|
| 1 | -0.32% | +0.14% | -0.09% | +0.08% | -0.72% |
| 2 | +0.48% | +0.69% | +0.58% | +0.59% | +0.36% |

The baseline emits 1.964 conversation tokens per pass, leaving 2.455 ms per pass for 800 tokens/s. Verification alone took 6.536 ms. Even eliminating every other expense would yield 300.5 tokens/s with the same accepted tokens and verification work. At 7.384 ms per pass, 800 would require 5.91 tokens per pass, beyond a normal four-row window. Wider proposals must also remain cheap enough to verify. This calculation describes these traces only.

The [R51 experiment](../cooperative-grid/README.md) provides the prior source and digest reference. These are experimental deltas for a matching checkout. The launcher stays unchanged.

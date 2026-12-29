# Basalt 0.12.0 and Nano M4

This test isolates [the earlier launch of the output projection](https://github.com/jesdga95/basalt/commit/32c94d56be4bd9985bb927a4db0a818f217e2e9c) on the custom R67 baseline. A full stock 0.12.0 comparison would require the M4 loader and asymmetric kernels on the release branch. The results below measure one backport.

| Native Basalt prompt | Control t/s | Earlier launch t/s | Pooled change | Change in each order |
|---|---:|---:|---:|---:|
| Conversation | 272.86 | 271.55 | -0.480% | -0.512% / -0.447% |
| Prose | 271.31 | 271.17 | -0.054% | +0.020% / -0.128% |
| Pooled | 272.08 | 271.36 | -0.267% | -0.247% / -0.287% |

The execution order was control, candidate, candidate, control. Each process generated six replies with 1,200 tokens each, including reasoning. Prompt order and the three seeds were reversed for the final two processes. The measured workload was one active request with 262,144 tokens of capacity, 39 or 22 input tokens, FP8 KV, 11 CPU workers, RTX 5080 primary and RTX 5060 Ti helper. There were 2,929 primary expert copies and 4,292 helper slots throughout. R77 warp sums were off. Unbound MXFP4 and DeepSeek M4 scale 0.8 were unchanged.

All 28,800 generated token IDs matched the earlier saved references for their prompt and seed. Within each order the verification widths, accepted lengths and reported confidence values matched. Each process reproduced 1,192 forced top-score rows byte for byte against its seed's reference. These are sample checks against the existing quantized model. They do not measure KL to the full-precision weights.

## Which release changes apply

The [v0.12.0 release](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) points to 09a63c28966a905ba28752d74fd99a7ce970c961. Its common ancestor with the experiment branch was 468552bf6a082ac527a7133d749c5702ff7da019. Comparing this baseline with a vanilla v0.11.0 install would conflate several changes.

| Upstream change | Fit on this workload |
|---|---|
| [Wider peer verification](https://github.com/jesdga95/basalt/pull/4554) | Already in the branch. Permits 32-row lookup on a single slot. The reported gain concerns structured output. |
| [Spare VRAM expert copies](https://github.com/jesdga95/basalt/pull/4112) and [sampled top-k fix](https://github.com/jesdga95/basalt/pull/4180) | Both commits are ancestors of the branch. The top-k fix alone cannot explain a new gain here. |
| [Short reads](https://github.com/jesdga95/basalt/pull/4028) | The [eligibility check](https://github.com/jesdga95/basalt/blob/v0.12.0/src/models/mistral5/prompt_routed.cpp#L146) rejects the case where a second GPU holds experts. The high-throughput result measures prompt ingestion. |
| [Weighted placement](https://github.com/jesdga95/basalt/pull/4203) | The default elastic placement policy targets a single GPU. Some component kernels have wider applicability. |
| [Deferred peer refills](https://github.com/jesdga95/basalt/commit/81cc863d55113b1f14fefb39aca5b18bb61a99f3) | Worth testing after a prompt borrows the expert cache. Measure time to first token, restoration traffic and subsequent generation separately. |
| [Expert write fencing](https://github.com/jesdga95/basalt/pull/5015) | Missing from the experiment branch. Its handling of failed launches and staged writes warrants investigation. No causal link to the observed mixed-request stall has been established. |

## Reproduce the isolated change

Use the R67 source manifests and [test settings](../warp-sums/settings.md) from the asymmetric Nano experiments. Apply [gate-overlap.patch](gate-overlap.patch) at the repository root in an isolated copy. The patch also applies to the custom operations source used by the build. Its SHA-256 changes from 7a042bf1bb910378e16b679a437fa01fe2caa6c6f5e543dcc66b53a4665583ad to 51e98c342a98aebb0b3d24a996f5a5cf81955343f60d510208d2c8fa4ab24976. Set NS_GDP_RELEASE=0 for the original path and 1 for the candidate in separate fresh processes. Only Q8_1 decode sends the early launch signal. Both compiled kernels use 27 registers with zero spill stores or loads. The MXFP8 prompt path stays unchanged.

[Generated requests](generated.csv) · [Paired rates](summary.csv) · [Order effects](orders.csv) · [Checksums](checksums.csv) · [Timing by width](windows.csv) · [Verification script](verify.py)

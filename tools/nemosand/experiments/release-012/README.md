# Mistral 5 Nano Unbound M4 on Basalt 0.12.0

**Keep R67 for single-stream conversation.** The 0.12 port passed the short comparison after two changes to prompt arithmetic. Its measured throughput was within 0.4% of R67 in both orders for the pooled benchmark. These runs give no evidence of a large speedup for conversation on this machine.

| Native Basalt input | R67 tok/s | 0.12 port tok/s | Change |
|---|---:|---:|---:|
| Conversation | 272.74 | 271.85 | −0.32% |
| Prose | 271.36 | 270.56 | −0.30% |
| Both | 272.05 | 271.20 | −0.31% |

This is a release port of the experimental M4 path. The earlier baseline already included wider peer verification, asymmetric projections, fused expert work and concurrent Engram lookups. The [release notes](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) describe a large structured-output improvement on two cards and faster short prompt reads in another configuration. Here the log reported that routed reads were unavailable because the second card held experts.

## Test design

The custom Linux engine ran on one RTX 5080, one RTX 5060 Ti and 11 CPU expert workers at stock GPU clocks. The model was Mistral 5 Nano Unbound MXFP4 with DeepSeek M4 scale 0.8. The engine used peer expert placement, host-staged card transfers, FP8 KV, one active slot and 262,144 tokens of capacity. Each of 32 GDP input projections split 13,824 output rows on the 5080 and 4,608 on the 5060 Ti. The main GPU had 2,929 expert copies. The helper had 4,292 expert homes.

The Studio client drove the native engine over stdin, using the original 39-token conversation and 22-token prose fixtures. The 0.12 input files match the earlier files byte for byte. Temperature was 0.6, top-p 0.95 and top-k 20. Each process generated six 1,200-token replies, including reasoning. No prompt tokens were reused. The order was R67, port, port, R67. The first pair used seeds 1, 211 and 3 with conversation first. The second pair reversed both orders for the pooled benchmark. Rates use total generated tokens divided by total native decode time. This is a controlled comparison, separate from a community benchmark card.

All 24 requests matched their corresponding saved output IDs. Each of four loads matched all 1,192 forced top-256 score rows. The forced rows include repeated positions at different verification widths and contribute no generated throughput. This tests agreement with the earlier quantized M4 engine. It does not measure divergence from the original full-precision weights.

## Where the scores changed

The initial port matched all 7,200 generated tokens. It reproduced 1,184 of 1,192 score rows and 1,189 first choices. All eight discrepancies appeared after 322- and 2,049-token reads. The 320-token check passed. A comparison of intermediate values on the 321-row prompt chunk showed matching first mixer output, followed by a mismatch at the first feed-forward output.

Disabling the tensor-core recurrence scan alone left eight differences. Turning off vectorized residuals left those eight unchanged. Reverting the expert kernel changed the values again but still failed all eight rows. [Upstream change #4203](https://github.com/jesdga95/basalt/pull/4203) introduced approximate hyperbolic tangent for the dense and expert prompt activations. Restoring both calls to tanhf and selecting the original recurrence path recovered all 12 boundary rows. The final build retains the vectorized residual and convolution kernels, BF16 router packing and coalesced expert output stores. The score mismatches establish a numerical change. They do not establish that one output was better.

The diagnostic sequence is in [quality.csv](quality.csv). Runs p01 and p02 screen the release path with the new and original scans respectively. Runs p03 through p06 compare the boundary cases and intermediate values. Run p07 checks the combined correction. Only p08 and p09 enter the short rates. Re-enabling the tensor-core scan on the final binary in p12 changed 8 of 12 rows and 5 first choices. Keep NS_R79_TC=0 to reproduce the scores.

## What 800 tokens per second would require

On conversation, R67 produced 1.972 tokens per pass in 7.229 ms. The port produced 1.974 in 7.262 ms with 6.411 ms spent verifying. Halving that time alone at unchanged acceptance and overhead projects to 487 tok/s. At the observed acceptance, 800 requires a 2.47 ms pass. Four outputs in 5 ms would also reach 800. Neither scenario was measured. The task is to improve both acceptance and verification cost while keeping the target checks intact.

## Extended checks

All 14 paired outputs matched stored R67 token IDs. These comparisons used earlier timing records for R67 and a fresh port run, so small timing changes carry less weight than the four-load comparison above.

| Workload | R67 | 0.12 port |
|---|---:|---:|
| Complete conversation, two replies | 282.86 tok/s | 281.75 tok/s |
| Complete prose, two replies | 273.74 tok/s | 273.29 tok/s |
| Eight held-out greedy prompts, 384 tokens each | 258.30 tok/s | 262.30 tok/s |
| Ledger, 261,888 tokens read | 28.44 s | 28.16 s |
| Conversation, 260,888 tokens read | 28.26 s | 28.13 s |
| Next 1,200 tokens after that read | 230.10 tok/s | 228.30 tok/s |

Both ledger replies contained all five codes and matched the reference's 76 token IDs. All eight prompts were short. Only the ledger and the padded conversation exercised a nearly full context.

### Held-out rerun

The apparent +1.55% change against older timings prompted a second, independent timing comparison using the same eight greedy inputs. In [four fresh loads](held-repeat.csv), the earlier build averaged **262.81 tok/s** and the port averaged **262.43 tok/s**, a change of **-0.15%**. In the first pair (R67 then port) the change was -0.45%. In the second (port then R67) it was +0.16%. All 32 outputs and all 1,192 forced score rows per load matched the earlier engine. The rerun addresses timing drift. Reusing these prompts does not increase the number of unique inputs.

## Reproduction

The patches are research artifacts for a single Linux process, two Blackwell cards and one active slot. They leave the default engine on the pull request unchanged. The source patch includes the experimental M4 stack. The profile patch applies to the helper checkout and supplies its additional environment after the standard launcher clears inherited options. Do not mix the two target revisions.

1. Prepare the [pinned helper and assets](https://github.com/2jztricks/basalt-nemosand/blob/8f76152ba13f37b7f93b9825759a1943f888d6a5/docs/nemosand/README.md) using the separate helper checkout at 8f76152ba13f37b7f93b9825759a1943f888d6a5. Apply [profile.patch](profile.patch) there. The engine sources come from the next step.
2. In a separate clean checkout of [Basalt 0.12.0](https://github.com/jesdga95/basalt/tree/09a63c28966a905ba28752d74fd99a7ce970c961), set KIT to the absolute path of this directory and run the following. CUDA 13.0 and an sm_120 target were used. The patch enables M4 in this build. The source hashes cover the distributed files after removal of blank-line spaces and a machine label in a comment.

```bash
git apply --check "$KIT/R79.patch"
git apply "$KIT/R79.patch"
sha256sum -c "$KIT/source.sha256"
cmake -S . -B build-m4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_CUDA_RUNPATH=OFF -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
cmake --build build-m4 --target basalt -j 8
```

3. Use the helper checkout and its fixture driver with the new engine, verified assets and matching helper library. See [settings](settings.md) for all parameters. The paired test used the native request protocol with draft logging and forced scores, in the order above. Verify GPU placement and cache counters before interpreting results.
4. Run `python3 verify.py` in this directory to recompute the short rates and check the recorded hashes. The tables omit prompts, generated text, activation dumps and private paths. Hash comparisons verify the recorded pairs. New inference is needed to validate a new build.

[Short requests](requests.csv) · [Aggregate results](summary.csv) · [Long requests and held-out comparisons](extended.csv) · [Initial screening](screening.csv) · [Prompt read timings](prompt.csv) · [Score checks](quality.csv)

The first review port also needed a correctness adjustment for the short-attention path. A direct attention read still consumes the Q projection even when it bypasses the indexer query. Only a history update can safely restrict that projection to K and V. Both paths still populate the indexer keys. The patch distinguishes the two operations in sdsa_keys.

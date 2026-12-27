# Nano M4 precision checks

These results concern the optional Mistral 5 Nano Unbound MXFP4 build on the [two-card profile](../nemosand/README.md). Several changes affect numerics. The strongest evidence is exact agreement on a finite set of generated tokens with this quantized target. No test here establishes zero divergence from the original full-precision model.

## Where the arithmetic changes

The adapter adds input from a Q8_0 lookup file and half-precision projection. Disabling it changes the model. The switch from the earlier GGUF backend to Basalt also changes the implementation and FP16 KV becomes FP8. The earlier Basalt run passed [ten smoke checks](../nemosand/evidence/smoke.csv). In a [separate comparison](../nemosand/evidence/top-choice.csv), two of 32 first choices differed in the comparison to the earlier backend. The checks cover a few behaviors and give no statistically useful bound on task accuracy.

Within Basalt the research path aligns CPU quantization with GPU arithmetic. It uses division and half-away rounding in place of nearest-even for the affected Q8 blocks, shares packed latent codes and changes the grouping of CPU dot products. The capped activation uses a matched FMA sequence over part of its domain. Reduction order and compiler arithmetic can affect logits. Expert placement may change which backend computes a result.

| Frozen diagnostic | CPU output vectors equal to the primary GPU | Relative RMS difference | Top choices vs original frozen run |
| --- | ---: | ---: | ---: |
| Regrouped products | 21,972 / 22,069 | 0.0019606% | 188 / 192 |
| Also shared latent codes | 21,983 / 22,067 | 0.0010822% | 189 / 192 |
| Also aligned activation | 22,070 / 22,070 | 0 observed | 189 / 192 |

[Stage comparison](../nemosand/evidence/Nano-stage-comparison.csv). Two forced passages of 96 positions each, 768-component expert outputs, fixed placements. Counts vary with routing. The second GPU participated in inference but was outside this paired comparison. Matching one stage across devices can still change token choices against the old implementation.

## What was observed

- [Fresh original versus rebuilt test](../nemosand/performance.md) compared eight short replies on each build. The rebuild matched all tuned reference hashes and the near-capacity retrieval. The original matched none of those eight short hashes. This comparison measures a changed engine, including arithmetic and placement. Hash divergence cannot determine which reply is better.

- [Independent one-row replay](../nemosand/evidence/Nano-match-check.csv) scored each position before supplying its token. All 1,698 conversation, 1,177 prose and 7,442 structured choices agreed with auto verification. The JSON had the expected 200 objects. The two short prompts were used repeatedly during tuning.
- [Peer transfer](../nemosand/evidence/Nano-peer-transfer-check.csv) compares four further prompts at widths one and four. All 2,048 logged score records agreed at printed precision. This is weaker than a full-vocabulary logit comparison.
- [Output-head audit](../nemosand/evidence/Nano-headcheck.csv) found no argmax differences in 13,023 emitted positions on 34 inputs against the exhaustive loaded head. Small margins make other inputs worth testing.
- [Long-context check](../nemosand/evidence/Nano-dense-long.csv) recovered five markers in order. One retrieval prompt says little about broader long-context reasoning.
- [INT8 MMA check](../nemosand/evidence/Nano-mma-check.csv) agreed on the logged scores but gave no end-to-end speed improvement. This variant stays out of the selected build.

There is no full-precision teacher KL, perplexity ratio, exhaustive token-position coverage, independent FP64 kernel reference, or upstream release qualification for this branch. Before deployment, run the model quality suite, compare teacher distributions on unseen material, and test long conversations, tool calls and cache restoration. Evaluate stochastic decoding independently of greedy replay.

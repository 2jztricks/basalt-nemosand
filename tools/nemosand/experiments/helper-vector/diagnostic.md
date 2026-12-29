# Which Nano workload hits 800 t/s?

The first three fresh requests in R61 used Basalt's native Mistral fixtures in their usual order. The single-slot engine had 262,144 tokens of capacity, prompt reuse disabled and all R60 mode 2 optimizations. Temperature was 0.6 on chat and prose, greedy on JSON, seed 1. This was an engine pipe run with fixed settings. A leaderboard submission uses other settings as well as dedicated prefill runs.

| Fresh request | Generated | Windows | Actual tokens per window | Accepted / offered | Decode t/s |
|---|---:|---:|---:|---:|---:|
| Conversation | 1,200 | 585 | 2.05 | 616 / 1,276 | 269.48 |
| Structured JSON | 7,442 | 443 | 16.80 | 7,000 / 7,217 | 927.20 |
| Prose | 1,200 | 694 | 1.73 | 506 / 1,127 | 251.66 |

## What the window log shows

JSON used 204 windows of width 32. The lookup and series path accounted for 6,624 of 7,000 accepted proposals. Conversation used only one window that wide. Lookup and series accounted for 21 of 616 accepted proposals. The output checks independently parsed all 200 JSON objects, verifying field order, types and values. Accepted proposal counts include the last window. Throughput only counts emitted tokens.

## How wide does verification have to be?

After genuine generation, the benchmark supplied 960 known continuation tokens from the first conversation at each width in both orders. Basalt's native score path used ppl_score=0, committing every supplied token. The engine's window log confirms the requested widths. No supplied rows count toward generation speed. This diagnostic omits the cost of predicting the tokens, handling rejections and the sampled target decision. Wider verification also uses a different dispatch path.

| Width | Supplied rows/s | Mean ms/pass | Output tokens needed per pass at 800 | Illustrative conditional success needed |
|---:|---:|---:|---:|---:|
| 4 | 546.5 | 7.319 | 5.86 | unreachable |
| 8 | 735.7 | 10.875 | 8.70 | unreachable |
| 16 | 946.7 | 16.900 | 13.52 | 97.70% |
| 24 | 1046.4 | 22.935 | 18.35 | 97.57% |
| 32 | 1166.0 | 27.443 | 21.95 | 97.42% |

The last column assumes one guaranteed token followed by independent predictions that each succeed with the same conditional probability. Under that simplifying assumption the expected emitted count is the sum of q raised to powers 0 through width minus one. Actual acceptance is correlated. The measured accepted/offered ratio is a different quantity because it includes untested guesses after a rejection.

## Long context

In the same load, 261,888 ledger tokens took 28.327 seconds to read. The 76-token answer matched the five-code reference exactly. A second request read 260,888 input tokens in 28.442 seconds and generated 1,200 tokens at 218.91 t/s. Its output matched the archived R45 answer. Zero prompt tokens were reused. This was one run, so there is no matched claim of long-context improvement.

The generation records are in [fresh.csv](fresh.csv). The supplied-token diagnostic is in [supplied.csv](supplied.csv).

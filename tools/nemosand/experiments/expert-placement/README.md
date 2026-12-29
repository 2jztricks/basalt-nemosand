# Expert placement on unequal GPUs

**R101 mode 1 won all twelve short comparisons against R86.** Conversation rose from 271.34 to 273.88 tokens/s and prose from 270.26 to 272.10. The pooled gain was 0.81% over the two tasks. Both run orders favored the change. These measurements cover two prompts and three seeds, so the twelve comparisons include repeats.

**Keep R86 as the 262K reference.** R101 lost 4.35% on a long conversation. R104 restored the draft slot allocation, gained about 0.46% on full conversation and finished within 0.59% of R86 on the long reply. Full prose was effectively tied. An NVIDIA reset request on the helper GPU prevented a further short trial before its first engine became ready. The cause is undetermined. Only the completed, matched runs appear below. These are experimental patches. No service defaults changed.

[Short results](summary.csv) · [Request timings](requests.csv) · [Paired results](pairs.csv) · [Engine loads](loads.csv) · [Placement by layer](placements.csv) · [Build settings](settings.md) · [Verify the tables](audit.py)

## Short sampled generation

The native Basalt engine ran one fresh request at a time with the Mistral 5 Nano 95B A7B Unbound MXFP4 pack, NemoSand DeepSeek M4 scale 0.8, FP8 KV, 262,144 tokens of capacity and eleven CPU expert workers. The engine used peer mode with asymmetric recurrent projections. The RTX 5080 was primary. The RTX 5060 Ti helped with projections and expert work. Neither card changed power limits. Input lengths were 39 and 22 tokens. Each reply included reasoning and ended at a cap of 1,200 tokens. Throughput divides total output by total decode time. It excludes loading and prompt reading.

| Build and mode | Conversation t/s | Prose t/s | Pooled R86 → trial t/s | Change | Forward / reverse | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| R100 · 1 | 273.28 | 271.90 | 272.31 → 272.59 | +0.10% | -0.57% / +0.79% | 7/12 |
| R100 · 2 | 273.74 | 271.67 | 272.31 → 272.70 | +0.14% | -0.36% / +0.65% | 7/12 |
| R100 · 3 | 273.56 | 271.17 | 272.31 → 272.36 | +0.02% | -0.43% / +0.47% | 6/12 |
| R101 · 1 | 273.88 | 272.10 | 270.80 → 272.99 | +0.81% | +0.85% / +0.76% | 12/12 |
| R101 · 2 | 273.84 | 271.92 | 270.80 → 272.88 | +0.77% | +0.82% / +0.71% | 12/12 |

The control ran first in the forward order and last in reverse. Each build has its own control. The reverse order reverses tasks and seeds too. Each pair used the same helper capacity. The experiment compared token arrays, prompt digests, snapshot counts and forced score files before exporting. All 138,292 output IDs across 124 replies matched the R86 reference on their inputs, and the score files matched across 23,840 rows including repeated checks. This covers the measured paths. It does not prove equivalence for every possible input.

## Additional prompts and long context

[Extended measurements](extended.csv) use separate processes. The eight other prompts ran once each on R86 and R101 with greedy decoding. Each complete Basalt workload ran at seeds 1 and 3. Both long tests ran once per build. The candidate ran first in the full and long comparisons. Rates on short outputs such as ledger retrieval have high timing variance.

| Test | R86 t/s | R101 t/s | Change | R86 read | R101 read |
|---|---:|---:|---:|---:|---:|
| Eight other prompts | 263.45 | 264.88 | +0.54% | 0.77 s | 0.78 s |
| Full conversation | 285.45 | 286.37 | +0.32% | 0.47 s | 0.47 s |
| Full prose | 274.63 | 274.50 | -0.05% | 0.12 s | 0.12 s |
| 261,888-token ledger | 120.94 | 115.26 | -4.70% | 28.63 s | 28.54 s |
| 260,888 input + 1,200 output | 231.82 | 221.75 | -4.35% | 28.38 s | 28.50 s |

Prompt times sum across all requests in a row. All ledger results matched the complete reference answer containing all five codes.

## Keeping the draft layer stable at long context

The first new placement lost 4.35% on the 1,200-token long reply. Its total expert allocation at startup matched R86. After prompt processing, the allocator restored 2,449 primary slots. In the original ordering, that leaves 168 for drafting. Changing the per-layer counts also changed the order of the physical slots. At the same limit R101 would have 144 draft positions. R104 retains R101 mode 1's target-layer plan and restores the original position of each draft slot. The [cutoff test](R104-cuts.cpp) checks all 2,930 possible cut points. The [logged counts](draft-ranks.csv) show what the new allocator actually did.

| Workload | Paired R86 t/s | R104 t/s | Change | R86 passes | R104 passes |
|---|---:|---:|---:|---:|---:|
| Full conversation | 285.91 | 287.21 | +0.46% | 1809 | 1809 |
| Full prose | 275.00 | 274.98 | -0.01% | 1569 | 1569 |
| Ledger | 123.24 | 120.42 | -2.28% | 34 | 34 |
| Long conversation | 232.94 | 231.57 | -0.59% | 624 | 624 |

The [long conversation trace](long-windows.csv) shows 57 single-row passes on R101 against 11 on its control. R104 had 11 against 11 on its separate control. Both comparisons ran the experimental build first. One long generation per engine cannot establish a typical gain. The 76-token ledger generation is particularly sensitive to one extra pass.

## What changed in the first two builds

R100 exchanged 96, 192 or 288 expert positions in each direction between groups of layers. Mode 3 cut the host wait counter by 4.41% and CPU work time by 4.13% but moved overall throughput only 0.02%. These counters include the score probes and may overlap GPU work.

R101 mode 1 transferred 48 positions each from layers 1, 2, 4 and 5 to the helper. It returned 48 at layer 26, 32 each at layers 7, 11 and 23 and 24 each at layers 15 and 19 to the 5080. Layer numbers start at zero. Each layer kept the same total GPU capacity. The draft layer and expert arithmetic stayed unchanged. Verification across the two short tasks fell from 6.1138 to 6.0842 ms per pass. Mode 2 also biased placement of commonly used experts. Mode 3 tested that bias alone. Its reverse run twice showed one temporarily missing primary entry at layer 4, snapshot 100. Both attempts recovered by snapshot 500. The comparison excludes that entire mode.

The earlier [kernel trace](merge-overlap.csv) and [expert timings](expert-timing.csv) informed this choice. In the R86 trace, 16,296 merge invocations covered 582 verification windows. Merges occupied 1.316 ms per window. For 0.154 ms on average, no other primary kernel was active and the helper had yet to finish its projection. The overlap is a timing estimate. It does not identify a causal stall. The trace tags p05b0 and p05b2 refer to R86 and a helper cache experiment respectively. Width 0 pools widths 2 through 4.

## Distance to 800 tokens/s

The short conversation committed 1.972 tokens per pass at 7.198 ms per pass on R101. Verification alone took 6.345 ms. At today's acceptance, 800 tokens/s would require 2.464 ms per pass. At today's time it would require 5.76 committed tokens per pass. A four-row neural window cannot supply that many. Wider windows also cost more to verify.

Run `python3 audit.py` in this directory to check the file hashes and recompute the comparisons. The export contains counters and digests. It omits model files, prompt and answer text, token sequences, per-token scores and machine-specific logs.

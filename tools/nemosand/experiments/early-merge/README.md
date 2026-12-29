# Nano M4 · Starting the expert merge earlier

RTX 5080 + 5060 Ti, stock LACT profile, 7950X3D, Unbound MXFP4 with M4 at 0.8, FP8 KV, 262,144-token capacity. Single fresh sampled replies, including reasoning. No prompt reuse. The measurement uses repeated fixtures in separate engine loads, reversing variant and seed order. Power limits were 360 W and 180 W respectively (checked after testing).

## Uninstrumented comparison

| Workload | Fused control | Earlier merge | Change | Verification ms per pass, before → after |
|---|---:|---:|---:|---:|
| Conversation | 263.65 | 266.76 | +1.18% | 6.619 → 6.537 |
| Prose | 262.24 | 266.08 | +1.46% | 6.083 → 5.983 |

Each rate is the total emitted tokens divided by total decode time. Each cell covers 7,200 tokens, three fixed seeds twice on one short prompt. Conversation improved 264.47 → 266.89 then 262.82 → 266.62. Prose improved 263.07 → 266.64 then 261.42 → 265.52. All four loads held 4,292 helper slots and the same per-layer main allocation. Candidate and control used 3,648 conversation and 3,992 prose windows each. Faster verification explains most of the improvement.

## Mechanism

The control waits for the local expert branch after the recurrent mixer and shared work. It then merges expert results, normalizes and runs the BF16 projection. The candidate runs the existing fused merge and normalization on the expert branch as soon as the local experts finish. The main stream waits on the existing event before projecting. The code only applies to eligible 1–4 row routed recurrent blocks with separate scratch buffers, no additional model adapters and the measured dimensions. The M4 donor stays active. No experts are dropped, no precision changes and no target decisions bypassed.

## Rechecking the experiment

Run `python3 verify.py` here to recompute rates from the request fixture and check the recorded hashes. Each trial runs control, candidate, candidate, control. R43 also has two timing probes outside that sequence, excluded from speed. R44 uses a second binary with tracing. The fixture records output digests and a digest of the 12 forced rows for each load. It cannot establish independent numerical accuracy.

Both arms of R43 and R45 use binary SHA-256 `545834da96d788b55e5f3ed1987411efcb99e68266427b3dd7b8424e0423ce72`. R44 uses `d8c35a0a7277e86fc56c02b5d40bb241990d2e2c7eaa76f26fbce31225aa0c52`. The control sets NS_EARLY_RMS=0 and the candidate sets it to 1. Both use NS_MK_MASK=2, NS_WARM_NEXT=2, NS_FOLD_BACK=1, NS_WIDTH_PLAN=2 and NS_JOINT_PROBE=0 for timed comparisons. The engine uses peer expert placement with asymmetric projection work, spec 4, one request, 11 pool workers and no prompt cache.

Reconstruct the two edited compiler inputs from the repository root in a temporary directory.

```sh
d="$PWD/tools/nemosand/experiments/early-merge"
work=$(mktemp -d)
git show 75b21abd9e58f4a93f7ac986c61a6698ab55c473:src/models/mistral5/session_forward.cpp > "$work/session_forward.cpp"
(
    set -e
    cd "$work"
    git apply "$d/prerequisite.patch"
    git apply --whitespace=nowarn "$d/Nano-R43.patch"
    shasum -a 256 -c "$d/inputs.sha256"
)
```

The prerequisite reconstructs the earlier experimental versions of those two files. The second patch preserves two whitespace-only lines for exact hashes. These are isolated source deltas. Rebuilding the measured binaries requires additional experimental engine changes outside this snapshot. The normal launcher stays unchanged.

## What the profiling clocks mean

Across 3,463 steady conversation windows, the 20 routed recurrent blocks took about 54 µs per window waiting at the stream event, 433 µs in merge and normalization including any off-card waits, and 111 µs in final projection. Comparing the selected two-row and four-row groups, the merge interval rose from 256 to 644 µs. Only 10 µs per average window reflected the local side completion timestamp trailing shared work. Width is selected dynamically, so this is not a causal comparison of widths.

In a separate device trace, the control accumulated 307 µs of GPU polling per conversation pass across the 20 routed layers. About 52 µs was associated with the helper still busy on the first query after CPU work. For about 255 µs the CPU had jobs and the helper was ready when queried. The latter is a proxy, not a pure CPU measurement. It includes scheduling and transfer effects. Moving the merge earlier increased accumulated polling to 617 µs while reducing elapsed time, because that work overlapped. Do not sum those waits with execution time. Both trace orders confirmed the speed direction. The trace binary recorded 266.77 vs 264.01 conversation and 265.77 vs 261.87 prose.

## Distance to 800

At 1.974 emitted tokens per cycle the candidate needs 2.467 ms total per cycle to reach 800. It measured 7.399 ms, including 6.537 ms for verification. If everything else were free at unchanged acceptance, the same verifier would give 301.92 tok/s. Actual four-row nonsuffix windows averaged 7.325 ms for verification and 2.717 emitted tokens. Even assigning four useful tokens to each such window and zero other cost would model 546 tok/s at that timing. These are conditional calculations, not a universal hardware limit.

## Independent prompts and long context

Same binary as the short trial, with the settings fixed before eight new prompts were tokenized. We ran control, candidate, candidate, control. Each load included the new prompts, the two benchmark prompts at three seeds, a 261,888-token retrieval prompt, and a sampled conversation after 260,888 input tokens. Sampling temperature 0.6, top-p 0.95 and top-k 20 except for greedy retrieval. Each request reused zero prompt tokens. No prefill, supplied answers, rejected guesses or cached tokens counted toward decode speed. The input and output limits were unchanged.

| Test | Control tok/s | Earlier merge tok/s | Change | First pair | Reverse pair |
|---|---:|---:|---:|---:|---:|
| Eight new prompts | 247.49 | 252.35 | +1.96% | +2.46% | +1.46% |
| Conversation | 262.18 | 267.02 | +1.85% | +3.33% | +0.38% |
| Prose | 256.35 | 262.30 | +2.32% | +4.12% | +0.53% |
| Long chat | 222.85 | 226.42 | +1.60% | +2.85% | +0.36% |
| Five-code ledger | 118.31 | 122.64 | +3.66% | +7.07% | +0.33% |

The candidate was faster in both orders on all eight new prompts. Those tests stopped at 768 tokens including reasoning. They check parity through the cap and do not grade completed answers. All four ledger answers matched the same 76-token reference. Its decode rate is sensitive to small timing differences.

Long chat averaged 33.826 s for the control and 33.702 s for the candidate including prompt processing. Reading alone averaged 28.441 and 28.402 s.

Across R43, R44 and R45 there were 14 engine loads, 130,480 emitted tokens including repeated controls, and 168 forced score rows. The R45 test contributed 58,480 tokens. The equality checks compared the same input IDs and sampling settings against the corresponding control. The runs do not establish equivalence to higher-precision weights, universal losslessness, or general task quality. No new 96-task score was measured.

# Measurement archive

[Main comparisons](../performance.md) · [Settings tests](../settings.md) · [Precision](../../precision/nemosand.md)

## Read these first

- [Three chats](three-chats.csv) separates generated tokens, engine decode, client wall time and prompt reuse. Run names are archive identifiers.
- [Timing summary](timing-summary.csv) pools complete replies by experiment, setting and stream. Each trial table retains per-request rates. Never average rates across cases of very different lengths.
- [80 engine records](engine-records.jsonl) contain the original DONE lines, case, run, study and input/output hashes from the fusion, scheduling, paired projection and MMA studies. Output tokens and host logs are excluded. Position 1 after DONE is the generated count, 2 prompt tokens, 3 prompt ms, 4 decode ms, 5 finish, 6/7 accepted/offered, 8 reused, 14 read, 16 windows and 17 net prompt read ms.
- [Controlled fresh runs](review/) contain the full timing records for the review. The case and fixture manifest identify prompt IDs. Hashes refer to JSON-serialized token sequences, using Python default separators. The sampler includes the stop token in the count when present. Durations exclude launch. First-token and wall intervals include client transport.
- [Cache diagnostics](cache/) are intentionally separate. The same prefix can be restored. An immediate repeat, a return from another conversation and a cold read answer different questions.
- [Arithmetic comparison](Nano-stage-comparison.csv), [target replay](Nano-match-check.csv), [head audit](Nano-headcheck.csv) and [retrieval](Nano-dense-long.csv) have different references. No row substitutes for teacher KL.
- [Recompute timings](../../../tools/nemosand/verify_evidence.py) validates raw records when present, the fixture hashes and the grouped aggregates. Timing-only archives cannot reconstruct every historical build or its output.

## Measured versus estimated

The CSV collection preserves diagnostic studies as well as end-to-end trials. Columns containing oracle, predicted, projected, modeled, bound, budget, sensitivity or required describe calculations. A supplied row is a verification input. It can only count as generated text if a separate decode accepted it. Kernel latency, measured bandwidth, offline target coverage, stage timers, candidate rankings, forced continuation scores and accepted output rates measure different quantities. Some studies use the same underlying traces. Do not pool all rows.

The draft-ranks tables give best and worst tie ranks for each of 15 future positions. The [simulation code](../../../tools/nemosand/experiments/README.md) consumes these ranks, the extended-width costs and the original narrow-window timings. Cases on which the draft does well do not constitute an independent test set. Synthetic tasks have anonymized labels. Third-party leaderboard claims, output text, raw output tokens and machine-specific logs are excluded. The deterministic long input is available separately as a synthetic test fixture.

## CSV inventory

The final column gives the first four fields as a quick guide. Open each table to see all fields and units.

| Dataset | Rows | First fields |
| --- | ---: | --- |
| [draft-ranks-conv](draft-ranks-conv.csv) | 1,697 | 1_best, 1_worst, 2_best, 2_worst |
| [draft-ranks-prose](draft-ranks-prose.csv) | 1,176 | 1_best, 1_worst, 2_best, 2_worst |
| [Nano-800](Nano-800.csv) | 16 | Run, Seed, Workload, Cached prompt tokens |
| [Nano-answer-phases](Nano-answer-phases.csv) | 12 | Run, Seed, Phase, Whole windows |
| [Nano-arithmetic](Nano-arithmetic.csv) | 40 | Test build, Stream, Width, Pass |
| [Nano-async-budget](Nano-async-budget.csv) | 3 | Seed, Generated, Windows, Attempted rows |
| [Nano-async-schedule](Nano-async-schedule.csv) | 6 | Workload, Mode, Tokens, t/s |
| [Nano-async](Nano-async.csv) | 6 | Task, Mode, Tokens, t/s |
| [Nano-asyncs-live-check](Nano-asyncs-live-check.csv) | 3 | Mode, Case, Tokens, Decode ms |
| [Nano-asyncs-live-windows](Nano-asyncs-live-windows.csv) | 22 | Mode, Case, Region, Steps |
| [Nano-blend-check](Nano-blend-check.csv) | 3 | Mode, Case, Tokens, Decode ms |
| [Nano-blend-comparison](Nano-blend-comparison.csv) | 9 | Workload, Mode, Tokens, t/s |
| [Nano-blend-windows](Nano-blend-windows.csv) | 19 | Mode, Case, Region, Steps |
| [Nano-branch-budget](Nano-branch-budget.csv) | 8 | Input, Tokens, Native windows per run, Native time per run (ms) |
| [Nano-branch-oracle](Nano-branch-oracle.csv) | 8 | Passage, Relaxation, Positions, Steps |
| [Nano-branch-overlap](Nano-branch-overlap.csv) | 30 | Passage, Depth, Eligible prefixes, Actual first rank chosen at depth |
| [Nano-branch](Nano-branch.csv) | 12 | Sample, Method, Rows, Mean emissions averaged over roots |
| [Nano-branches](Nano-branches.csv) | 54 | Passage, Proposal, Temperature, Rows |
| [Nano-bulk](Nano-bulk.csv) | 20 | Sample, Rows, Window prompt ms, Bulk prompt ms |
| [Nano-bursts](Nano-bursts.csv) | 25 | Trial, Seed, Minimum tokens, Tokens |
| [Nano-cache-oracle](Nano-cache-oracle.csv) | 12 | Sample, Work, Distinct accesses, Measured CPU % |
| [Nano-commit-matched](Nano-commit-matched.csv) | 44 | Placement, Width, Accepted drafts, Next width |
| [Nano-commit](Nano-commit.csv) | 14 | Schedule, Placement, Test, Tokens |
| [Nano-complete](Nano-complete.csv) | 15 | Candidate, Workload, Max output, Seed |
| [Nano-correction](Nano-correction.csv) | 64 | Task, MTP weights, Settings, First correct |
| [Nano-coupled-drafts](Nano-coupled-drafts.csv) | 36 | Trace, Split, Draft temperature, Ordinary greedy |
| [Nano-coupling](Nano-coupling.csv) | 16 | Sample, Proxy draft, Mean overlap, Width |
| [Nano-dense-check](Nano-dense-check.csv) | 25 | Prefix, Width, Positions, Same IDs |
| [Nano-dense-cost](Nano-dense-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-dense-latency](Nano-dense-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-dense-long](Nano-dense-long.csv) | 2 | Run, Tokens read, Seconds, Prefill t/s |
| [Nano-dense-supplied](Nano-dense-supplied.csv) | 26 | Run, Prefix, Forced width, Full windows |
| [Nano-dense](Nano-dense.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-DFlash2-complement](Nano-DFlash2-complement.csv) | 6 | Trace, Draft depth, Both correct, Only MTP |
| [Nano-DFlash2-depth](Nano-DFlash2-depth.csv) | 96 | Sample, Method, Depth, Consecutive matches |
| [Nano-DFlash2](Nano-DFlash2.csv) | 26 | Sample, Method, Verify rows, Anchors |
| [Nano-draft-coverage](Nano-draft-coverage.csv) | 2,048 | Sample, Position, Target token missing, Most likely token missing |
| [Nano-draft-rank](Nano-draft-rank.csv) | 6 | Sample, Depth, Eligible prefixes, Screen pick |
| [Nano-draft-sparse](Nano-draft-sparse.csv) | 20 | Experiment, Prompt, Seed, Generated tokens |
| [Nano-DualAnchor](Nano-DualAnchor.csv) | 50 | Stream, Proposal, Width, Full anchors |
| [Nano-Eagle-ensemble](Nano-Eagle-ensemble.csv) | 8 | Prompt, Methods, Width, Mean outputs |
| [Nano-Eagle](Nano-Eagle.csv) | 16 | Passage, Model, Width, First matching |
| [Nano-epoch-cost](Nano-epoch-cost.csv) | 3 | Prompt, Reference, Tokens, First change from blended fixed |
| [Nano-epoch-peer-fixed](Nano-epoch-peer-fixed.csv) | 39 | Seed, Period, Promotion cap per token, RAM share of committed selections % |
| [Nano-epoch-schedule](Nano-epoch-schedule.csv) | 6 | Workload, Mode, Tokens, t/s |
| [Nano-epoch](Nano-epoch.csv) | 93 | Seed, Period, Promotion cap per token, RAM share of committed selections % |
| [Nano-epochs-live-check](Nano-epochs-live-check.csv) | 3 | Mode, Case, Tokens, Decode ms |
| [Nano-epochs-live-windows](Nano-epochs-live-windows.csv) | 19 | Mode, Case, Region, Steps |
| [Nano-extend-windows](Nano-extend-windows.csv) | 56 | Run, Task, Width, Full windows |
| [Nano-extend](Nano-extend.csv) | 14 | Task, Width, Original ms, Original supplied rows/s |
| [Nano-fixtures](Nano-fixtures.csv) | 8 | Seed, Label, Path, Input tokens |
| [Nano-fork](Nano-fork.csv) | 36 | Task, Method, Allocation, Passes |
| [Nano-fresh-stream](Nano-fresh-stream.csv) | 4 | Task, Generated tokens, Reasoning tokens, Answer tokens estimate |
| [Nano-gdp-check](Nano-gdp-check.csv) | 16 | Run, Task, Scoring width, Positions |
| [Nano-gdp-cost](Nano-gdp-cost.csv) | 2 | Mode, Run, Tier lookups, Main % |
| [Nano-gdp-latency](Nano-gdp-latency.csv) | 16 | Mode, Stream, Width, Windows |
| [Nano-gdp](Nano-gdp.csv) | 8 | Setting, Sequence, Stream, Generated |
| [Nano-GreedyDraft](Nano-GreedyDraft.csv) | 36 | Stream, Proposal, Width, Full anchors |
| [Nano-handoff](Nano-handoff.csv) | 2 | Mode, Prefill ms, Reply ms, Generated t/s |
| [Nano-head-robust](Nano-head-robust.csv) | 12 | Sample, Allowance, Rows, Draws |
| [Nano-head-screen](Nano-head-screen.csv) | 40 | Sample, Proxy bits, Rows, Start candidate mean % |
| [Nano-head](Nano-head.csv) | 8 | Drafter, Sample, Seed, Generated tokens |
| [Nano-headcheck](Nano-headcheck.csv) | 34 | Input, Audit IDs, Disagreements with full head, Same as prior reply |
| [Nano-horizon](Nano-horizon.csv) | 384 | Seed, Assumption, Perfect non-copy proposals, Positions |
| [Nano-input-routes](Nano-input-routes.csv) | 25 | Matching input tokens, Positions, Start layer, End layer inclusive |
| [Nano-jacobi](Nano-jacobi.csv) | 4 | Trial, Prompt, Tokens, Decode ms |
| [Nano-layout-checks](Nano-layout-checks.csv) | 64 | Candidate, Index, Reference top token, Candidate top token |
| [Nano-match-check](Nano-match-check.csv) | 3 | Mode, Case, Tokens, Decode ms |
| [Nano-match-speed](Nano-match-speed.csv) | 6 | Build, Seed, Tokens, Decode ms |
| [Nano-match-windows](Nano-match-windows.csv) | 21 | Mode, Case, Region, Steps |
| [Nano-match](Nano-match.csv) | 50 | Test build, Stream, Width, Pass |
| [Nano-mixed-tree](Nano-mixed-tree.csv) | 8 | Task, Method, Output IDs, Width 4 calls |
| [Nano-MK-tree](Nano-MK-tree.csv) | 48 | Stream, Tree, Proposal temp, Width |
| [Nano-MK](Nano-MK.csv) | 32 | Setting, Sequence, Stream, Generated |
| [Nano-mma-check](Nano-mma-check.csv) | 24 | Run, Task, Scoring width, Positions |
| [Nano-mma-cost](Nano-mma-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-mma-latency](Nano-mma-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-mma-summary](Nano-mma-summary.csv) | 4 | Task, Mode, Tokens, Windows |
| [Nano-mma](Nano-mma.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-mx800](Nano-mx800.csv) | 8 | Build, Prompt, Seed, Output tokens |
| [Nano-oracle](Nano-oracle.csv) | 9 | Prompt, Retokenized length, Ideal copy windows, Perfect three drafts + ideal copy windows |
| [Nano-pair-check](Nano-pair-check.csv) | 16 | Run, Task, Scoring width, Positions |
| [Nano-pair-cost](Nano-pair-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-pair-latency](Nano-pair-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-pair](Nano-pair.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-paired-scores](Nano-paired-scores.csv) | 12 | Build, Sample, Width, Pass |
| [Nano-peer-transfer-check](Nano-peer-transfer-check.csv) | 16 | Run, Task, Scoring width, Positions |
| [Nano-peer-transfer-cost](Nano-peer-transfer-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-peer-transfer-latency](Nano-peer-transfer-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-peer-transfer](Nano-peer-transfer.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-phases](Nano-phases.csv) | 4 | Width, Window count, Route us, GDP us |
| [Nano-place-held](Nano-place-held.csv) | 12 | Setup, Prompt, IDs equal, Window ms |
| [Nano-place](Nano-place.csv) | 12 | Setup, Process, Order, Prompt |
| [Nano-placement](Nano-placement.csv) | 40 | Placement, Sample, Width, Visit |
| [Nano-pool-check](Nano-pool-check.csv) | 16 | Run, Task, Scoring width, Positions |
| [Nano-pool-cost](Nano-pool-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-pool-latency](Nano-pool-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-pool-work](Nano-pool-work.csv) | 1,280 | RAM jobs, Mode, Parts, Min 32-row blocks |
| [Nano-pool](Nano-pool.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-predictability](Nano-predictability.csv) | 20 | Sample, Rows, Mean max prob T=.6 top256, Estimated tokens per step |
| [Nano-prefetch-match](Nano-prefetch-match.csv) | 2 | Prompt, Baseline repeat matches, Prefetch repeat matches, Cross first matches |
| [Nano-prefetch](Nano-prefetch.csv) | 8 | Bytes each, Work, Windows, Emission or forced count |
| [Nano-ranker-causal](Nano-ranker-causal.csv) | 80 | Prompt, Anchor, Shared top-32 candidates of 96, Same first |
| [Nano-ranker-isolated](Nano-ranker-isolated.csv) | 24 | Prompt, Partition, Selector, Output IDs |
| [Nano-ranker-tree](Nano-ranker-tree.csv) | 8 | Prompt, Output IDs, Native adaptive actual windows, Stock 4-row tree replay |
| [Nano-ranker](Nano-ranker.csv) | 96 | Prompt, Partition, Selector, Output IDs |
| [Nano-ranking-checks](Nano-ranking-checks.csv) | 20 | Placement, Sample, Width, Visit |
| [Nano-ranking](Nano-ranking.csv) | 16 | Placement, Sample, Seed, Generated tokens |
| [Nano-repeat-speed](Nano-repeat-speed.csv) | 18 | Workload, Windows, Mean width, Mean emitted |
| [Nano-repeat-windows](Nano-repeat-windows.csv) | 4,865 | seed, window, start, width |
| [Nano-reuse-oracle](Nano-reuse-oracle.csv) | 4 | Prompt, Widths, Optimistic ms, Optimistic t/s |
| [Nano-reuse-policy](Nano-reuse-policy.csv) | 130 | Prompt, Policy, Cut, Max offset |
| [Nano-route-reuse](Nano-route-reuse.csv) | 8 | Sample, Seed, Source, CPU distinct |
| [Nano-sampling-abba](Nano-sampling-abba.csv) | 12 | Order, Setting, Test, Cached prompt |
| [Nano-sibling-alignment](Nano-sibling-alignment.csv) | 6 | Task, Output IDs, Windows, Neural windows with proposals |
| [Nano-sibling-cost](Nano-sibling-cost.csv) | 16 | Task, Method, Width, Selected |
| [Nano-sibling](Nano-sibling.csv) | 36 | Task, Window width, Fork depth, Eligible |
| [Nano-single-row-check](Nano-single-row-check.csv) | 6 | Mode, Case, Tokens, Decode ms |
| [Nano-single-row-windows](Nano-single-row-windows.csv) | 37 | Mode, Case, Region, Steps |
| [Nano-skip-check](Nano-skip-check.csv) | 22 | Prefix, Width, Positions, Same IDs |
| [Nano-skip-cost](Nano-skip-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-skip-latency](Nano-skip-latency.csv) | 32 | Mode, Stream, Width, Windows |
| [Nano-skip](Nano-skip.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-slice-freeze-c](Nano-slice-freeze-c.csv) | 29 | Layer, Pairs, Both zero, Bit identical |
| [Nano-slot-cost](Nano-slot-cost.csv) | 4 | Mode, Run, Tier lookups, Main % |
| [Nano-slot-layout](Nano-slot-layout.csv) | 29 | Routed layer, 5080 original, 5080 balanced, 5060 Ti both |
| [Nano-slot](Nano-slot.csv) | 16 | Setting, Sequence, Stream, Generated |
| [Nano-SpecMK](Nano-SpecMK.csv) | 4 | Stream, Drafter, Nonfinal passes, Rejects |
| [Nano-spruce-required](Nano-spruce-required.csv) | 12 | Task, Tie policy, Width, Tokens |
| [Nano-spruce-sensitivity](Nano-spruce-sensitivity.csv) | 24 | Task, Verification cost multiplier, Draft overhead ms/pass, Oracle top 32 t/s |
| [Nano-spruce](Nano-spruce.csv) | 96 | Task, Tie policy, Width, Tokens |
| [Nano-stage-comparison](Nano-stage-comparison.csv) | 3 | Method, Vectors, Bit exact, Exact % |
| [Nano-stage-freeze-a](Nano-stage-freeze-a.csv) | 97 | Passage, Position, Layer, Expert |
| [Nano-stage-freeze-b](Nano-stage-freeze-b.csv) | 84 | Passage, Position, Layer, Expert |
| [Nano-stage-freeze-c](Nano-stage-freeze-c.csv) | 0 | Passage, Position, Layer, Expert |
| [Nano-stage](Nano-stage.csv) | 97 | Passage, Position, Layer, Expert |
| [Nano-stamp](Nano-stamp.csv) | 8 | Schedule, Sample, Seed, Generated tokens |
| [Nano-tails](Nano-tails.csv) | 12 | Stream, MTP, Condition, Valid anchors with first three correct |
| [Nano-text-match](Nano-text-match.csv) | 12 | Source, Speed, Tokens, Same length |
| [Nano-tree-adaptive](Nano-tree-adaptive.csv) | 32 | Sample, Method, Draft temperature, Draft ms |
| [Nano-twin-freeze-a](Nano-twin-freeze-a.csv) | 29 | Layer, Pairs, Both zero, Bit identical |
| [Nano-twin-freeze-b](Nano-twin-freeze-b.csv) | 29 | Layer, Pairs, Both zero, Bit identical |
| [Nano-twin](Nano-twin.csv) | 4 | Arithmetic, Passage, Pairs, Absolute error energy |
| [Nano-verify-comparison](Nano-verify-comparison.csv) | 20 | Placement, Sample, Width, Visit |
| [Nano-verify-sweep-c](Nano-verify-sweep-c.csv) | 18 | Sample, Width, Windows, Matched picks vs width one |
| [Nano-vocabulary-bound](Nano-vocabulary-bound.csv) | 24 | Sample, Vocabulary, Max width, Windows |
| [Nano-wait](Nano-wait.csv) | 28 | Layer zero-based, Samples, Peer pairs, CPU jobs |
| [Nano-weight-codec](Nano-weight-codec.csv) | 153 | Tensor, Raw bytes, 6 bit plus exceptions bytes, 7 bit plus exceptions bytes |
| [Nano-weight-traffic](Nano-weight-traffic.csv) | 10 | Sample, Work, N, Avg width |
| [Nano-window-cost](Nano-window-cost.csv) | 34 | Trial, Window width, Observations, Median verify ms |
| [Nano-window-simulation](Nano-window-simulation.csv) | 6 | Retokenized sample, Tokens, Perfect 0 neural guesses followed by optimal copy, modeled t/s, Perfect 3 neural… |
| [NemoSand-engine-trials](NemoSand-engine-trials.csv) | 13 | Run, Library, Early routing enabled, Dual projection enabled |
| [smoke](smoke.csv) | 30 | Run, Task, Passed |
| [three-chats](three-chats.csv) | 21 | Run, Question, Fresh prompt, Reused |
| [timing-summary](timing-summary.csv) | 36 | Source, Setting, Task, Repeats |
| [top-choice](top-choice.csv) | 6 | First, Second, N, Same top one |
| [Unbound-Engram-speed](Unbound-Engram-speed.csv) | 8 | Run, GPU split 5080/5060 Ti, Microbatch, Expert cache MiB |

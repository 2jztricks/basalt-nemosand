# Nano M4 performance report

## Rebuilt branch against the original native M4 service binary

The freshly rebuilt code delivered **263.07 conversation tokens/s (+16.8%)** and **250.68 prose tokens/s (+15.3%)**. These measurements compare an earlier native M4 engine with this branch. Stock Basalt without M4 cannot provide the same adapter baseline.

| Task | Engine | Output tokens | Decode ms | Passes | ms/pass | Passes/s | Tokens/pass | Tokens/s | Mean wall seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | Original | 7,182 | 31,875.8 | 3,625 | 8.793 | 113.72 | 1.981 | 225.31 | 8.106 |
| Conversation | Rebuilt | 6,792 | 25,818.6 | 3,197 | 8.076 | 123.83 | 2.124 | 263.07 | 6.556 |
| Prose | Original | 4,544 | 20,892.4 | 2,581 | 8.095 | 123.54 | 1.761 | 217.50 | 5.294 |
| Prose | Rebuilt | 4,708 | 18,780.6 | 2,615 | 7.182 | 139.24 | 1.800 | 250.68 | 4.762 |

Each process ran a one-token warm-up then two complete replies per task in conversation, prose, prose, conversation order. The original, rebuilt, rebuilt, original order is shown below. Both builds had 2,929 primary copy slots and 4,292 peer homes. The per-layer distribution and adaptive placement differed by design. Model, donor, context capacity, reserve sizes, workers, cache settings and sampling matched. All 16 short replies stopped naturally with zero reused prompt tokens. No clock changes were made for this comparison.

| Per-process tokens/s | [Original 1](evidence/review/P1.json) | [Rebuilt 1](evidence/review/R1.json) | [Rebuilt 2](evidence/review/R2.json) | [Original 2](evidence/review/P2.json) |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 224.11 | 263.88 | 262.26 | 226.39 |
| Prose | 218.97 | 251.12 | 250.25 | 215.98 |

The rebuilt branch matched all eight tuned reference continuations. **The original engine differed on all eight** and generated different lengths. The reference is the experimental target, so a mismatch does not mean a wrong answer. Average end-to-end time fell 19.1% for conversation and 10.0% for prose. These figures reflect both speed and answer length. No full-precision quality equivalence follows from these results.

After the short cases in R2, the [synthetic ledger](../../tools/nemosand/fixtures/ledger.ids) took 28.0426 seconds to read 261,888 tokens (9,339 tokens/s). Its 76-token answer took 656.6 ms (115.75 tokens/s) and exactly matched the earlier five-code answer. This extra long request is excluded from all short-prompt rates and may have affected subsequent system warmth. The ledger suite replays this sequence.

The clean Linux x86-64 build from the guarded sources produced engine SHA-256 `ba5a308befa2b3c08a7da9ee6fb26e82be430463c042782a958dceb7d71d69a8` and helper `ec5841385249b9a1f04ce60b9b4165cfef6649efc9ed2b86311398411bec7c22`. The unmodified original native M4 executables are identified below. The private branch remains opt-in.

## Historical high point

**264.41 conversation and 250.97 prose tokens/s** on the selected experimental build. An independent return to the same settings during the [worker and cache comparison](settings.md) measured **263.87 and 250.41**. These are pooled greedy decode rates for short, fresh inputs. A nearly full context gave **110.93 tokens/s** on a different, 76-token answer.

[Raw evidence and field guide](evidence/README.md) · [Quality and limitations](../precision/nemosand.md) · [Build and run](README.md)

## Backend migration

Three short, uncached tasks in English, Python and Greek. Each run finished naturally. Total decode throughput divides generated tokens by the sum of generation times. Client wall time also includes prompt handling and transport. Output lengths differ.

| Engine and capture | Generated | Decode seconds | Pooled tokens/s | Wall seconds |
| --- | ---: | ---: | ---: | ---: |
| GGUF M4, FP16 KV, 000102-ns-ub-ahead | 3,622 | 57.397 | 63.11 | 59.16 |
| First native Basalt M4, FP8 KV, 4-diag-v2 | 2,229 | 9.931 | 224.45 | 10.72 |

[All seven three-task captures](evidence/three-chats.csv). Throughput increased **3.56×**. Wall time fell **81.9%**, partly because the new replies contained 38.5% fewer tokens. These totals combine backend, weight format, KV, speculation, placement and different completions. They cannot isolate the effect of a kernel. The later donor-enabled, zero-adapter and plain runs measured 234.64, 238.74 and 230.17 tokens/s respectively. These three short samples do not establish an accuracy benefit from M4. [First choices](evidence/top-choice.csv) changed on two of 32 inputs between GGUF and the donor-enabled native run.

## Tuning within Basalt

All short controlled runs used the Mistral-specific token files, one slot, temperature zero, 8,192 output cap, seed 9126, no prompt or conversation reuse, spec 4, two-card peer placement and FP8 KV. Prompt sizes were 39 conversation and 22 prose. Generation includes reasoning and the final token. The same 1,698 and 1,177 generated IDs recur. Repetition checks speed under controlled conditions and gives little new information about quality. The measurement harness uses Basalt's pipe protocol. The standard sampled community suite has different conditions.

| Experiment | Conversation before → after, tokens/s | Change | Prose before → after, tokens/s | Change |
| --- | ---: | ---: | ---: | ---: |
| [Merge and RMS fusion, confirmation only](evidence/Nano-MK.csv) | 247.77 → 253.52 | +2.32% | 240.24 → 244.23 | +1.66% |
| [Layer capacity distribution](evidence/Nano-slot.csv) | 255.17 → 256.63 | +0.57% | 244.21 → 248.23 | +1.64% |
| [Packed peer input and direct host output](evidence/Nano-peer-transfer.csv) | 258.58 → 260.28 | +0.66% | 248.04 → 248.34 | +0.12% |
| [CPU down-projection scheduling](evidence/Nano-pool.csv) | 259.40 → 263.20 | +1.47% | 248.42 → 249.03 | +0.25% |
| [Recurrent paired layout, rejected](evidence/Nano-dense.csv) | 264.41 → 263.25 | −0.44% | 250.97 → 250.22 | −0.30% |
| [INT8 MMA replacement, rejected](evidence/Nano-mma.csv) | 263.48 → 262.60 | −0.33% | 250.56 → 250.28 | −0.11% |

Each row uses its own control. The changes do not add up to a single controlled estimate. The [earlier greedy reference](evidence/Nano-match-check.csv) reached 240.54 and 220.29, so the historical difference to the selected configuration is **+9.92% and +13.93%**. That is a comparison across runs with different placement and warm-up history. Small differences can be noise. The [pooled file](evidence/timing-summary.csv) includes screening runs as well as confirmation.

### Order and timing

Each process ran conversation, prose, prose, conversation after a one-token warm-up. Expert copies could remain warm. Conversation checkpoints were disabled. The fusion confirmation alternated fused, control, control, fused in processes 2-b, 0-b, 0-c, 2-c. The dense test alternated paired, original, original, paired. Each entry below pools two answers in one process. The raw [DONE lines and output hashes](evidence/engine-records.jsonl) cover 80 timed replies from four studies.

| Four processes in order | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Merge fusion, conversation | 252.45 | 247.17 | 248.37 | 254.61 |
| Merge fusion, prose | 243.21 | 240.27 | 240.22 | 245.25 |
| Paired layout, conversation | 263.17 | 264.94 | 263.88 | 263.32 |
| Paired layout, prose | 249.98 | 251.29 | 250.65 | 250.46 |

For the selected original layout, four complete conversations total 6,792 tokens in 25,687.6 ms over 3,181 passes. That gives 8.075 ms/pass, 123.83 passes/s and 2.135 tokens/pass. The best single reply was 268.95. Four prose runs total 4,708 tokens in 18,759.2 ms over 2,612 passes, or 7.182 ms/pass, 139.24 passes/s and 1.802 tokens/pass. One [261,888-token read](evidence/Nano-dense-long.csv) took 28.063 seconds, 9,332 input tokens/s. All five codes were found in order. The remaining 256 positions include the output budget.

## Which numbers can exceed 800?

The [structured JSON fixture](evidence/Nano-match-check.csv) achieved 884.61 tokens/s with 200 validated objects. The repeated structure permits long accepted spans. The [verification study](evidence/Nano-extend.csv) reached 819.48 supplied rows/s at width eight on conversation, with the right tokens already provided. The [shortlist model](evidence/Nano-spruce-sensitivity.csv) assumes free drafting and an oracle selector. None measures 800 tokens/s of fresh conversation.

A separate [fixture diagnostic](evidence/Nano-fixtures.csv) used temperature 0.6, top-p 0.95, top-k 20 and a 1,200-token cap. Supplying the generic conversation IDs produced 1,319.41 and 1,118.15 tokens/s, but only two and seven distinct token IDs. The Mistral-specific IDs yielded 246.38 and 239.67 with 368 and 373 distinct IDs. An explicit fixture directory can bypass model selection in [the benchmark code](../../src/program/bench_main.cpp). Always confirm the family and inspect repetition. This local observation cannot explain another person's run without their exact inputs and outputs.

## Environment and audit

Ryzen 9 7950X3D, 128 GB host memory, RTX 5080 16 GB primary and RTX 5060 Ti 16 GB peer. Driver API 13.5, CUDA runtime 13.0. Configured power limits checked during review were 360 W and 180 W. Historical runs lack per-run clock, temperature and power traces. PCIe traffic used host staging. All inference was on Linux. No client network time is included in the decode denominator.

| Historical binary | SHA-256 |
| --- | --- |
| First native M4 engine | 859e75180508d317554b193d5778440619a07ab6b0e664418059b8be118678f9 |
| First helper | 64c681a4517465447208ac269b1c96cd99eb004bff7d3f8dfb5a015efccfd314 |
| Selected B0 engine | 2da3c2c5f35e75537498196c2fc2b61b46da5479f65c5f03c920f7be4add0b20 |
| Selected B0 helper | 88f3cb3937f5929725d7e03b5d5cc4837f1809eb0d6eeeb877383901ef7c1e64 |

The branch isolates 19 engine source changes behind a compile switch and excludes the old supplied-token diagnostic hooks. Source snapshots are verified in both modes. Rebuilt binaries have their own hashes. Run the [verification script](../../tools/nemosand/verify_evidence.py) to recompute the pooled numbers from the captures.

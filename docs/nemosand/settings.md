# Does a 5090 configuration double speed on two 16 GB cards?

**No gain on fresh generation in this test.** Retain 11 workers, 512 MiB main reserve, 8,192 MiB host reserve and the 262,144-token context. Prompt reuse is extremely valuable for unchanged inputs. On this engine the existing default behavior already captured most of the benefit tested here.

## What was compared

The example uses a single 5090, a Heretic MXFP4-MTP pack, FP8 KV, spec 4, automatic expert caching, a 1,048,576-token limit and 15 CPU workers. Its original speed, power limits, CPU, prompts, sampling and cache hits were unspecified. We preserved both GPUs, Unbound MXFP4 + M4, one text slot, peer mode and the [B0 build](performance.md). Changing GPU count, checkpoint and adapter together would lose the comparison. Image streaming and the HTTP bind address do not apply to the text-only pipe. Fit-max-tokens clamps oversized requests. These requests fit within each configured limit.

## Fresh generation at 262,144 capacity

Six new processes ran in A1, B1, C1, C2, B2, A2 order. A process made one single-token warm-up followed by conversation, prose, prose, conversation. The cache was off. The complete answers had the same token hashes on all 24 trials, covering 34,500 generated positions on two prompts. Values are pooled over four replies per cell.

| Profile | CPU workers | Main / host reserve, MiB | Primary copies | Conversation tokens/s | Prose tokens/s | Conversation ms/pass | Prose ms/pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · control | 11 | 512 / 8,192 | 2,929 | 263.87 | 250.41 | 8.064 | 7.206 |
| B · workers | 15 | 512 / 8,192 | 2,929 | 256.74 | 247.23 | 8.277 | 7.224 |
| C · reserves | 15 | 712 / 4,096 | 2,871 | 256.53 | 246.16 | 8.269 | 7.286 |

The worker change alone cost 2.70% in conversation and 1.27% in prose. The combined settings cost 2.78% and 1.70%. The 11-worker configuration has 12 participants including its coordinator. That selects the [12 × 64 row path](../../src/kernels/cpu/pool.cpp). With 15 workers this specific branch is ineligible. A and B therefore measure the practical effect of changing workers on our build, including the schedule it selects. The higher GPU reserve also frees space at the cost of 58 primary expert copies. The second card held 4,292 experts throughout. All remaining homes fit in RAM. We did not isolate the two reserves independently.

[Fresh captures](evidence/review/) include all flags, prompt times, generated counts, draft acceptance, passes, client timing and token hashes. Use the greedy suite with the control, workers and reserves profiles.

## Caches and capacity

We then set prompt-cache to 9, prompt-cache-root to 256, checkpoint-pool-mib to 304, conversation-cache-mib to 2,560, conversation-cache-slots to 10 and conversation-cache-min-free-mib to 6,144. The engine reported nine 30.2 MiB checkpoints plus a save block. Its separate parking buffer could not be fully page-locked in the test service. Parking and restoration still succeeded. No disk-backed chat cache was enabled for these tests.

After the short replies, the cache suite sends a 14,852-token input twice with identical token IDs, then generates 64 tokens per request. All six 64-token outputs matched across the three profiles. First-token and elapsed time include the client pipe. This single repeat is a favorable cache case.

| Capture | Context limit | First token, first → repeat | Prompt tokens reused on repeat | Total repeat time | First fresh conversation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [F2 · control, reuse off](evidence/cache/F2.json) | 262,144 | 2,572 → 2,203 ms | 0 | 2,455 ms | 260.01 t/s |
| [D2 · cache](evidence/cache/D2.json) | 262,144 | 2,417 → 12 ms | 14,851 | 266 ms | 251.73 t/s |
| [S1 · large-cache](evidence/cache/S1.json) | 1,048,576 | 2,427 → 10 ms | 14,851 | 248 ms | 247.84 t/s |

The large-cache profile changes capacity. Its prompt still had 14,852 tokens. The KV pool grew from 1,923 to 6,831 MiB and the primary tier held 2,842 copies. No 1M-token prompt was tested.

### Does the extra cache help over defaults?

We restored 11 workers and the original reserves, then compared omitted cache flags against the explicit cache options. On the same tuned build the sequence was a long input, an immediate repeat, one unrelated full conversation and the long input again. Both configurations restored 14,851 tokens even after switching away. Output hashes matched.

| Capture | First token on initial read | Immediate repeat | After switching back | Total time after switch |
| --- | ---: | ---: | ---: | ---: |
| [H1 · defaults](evidence/cache/H1.json) | 2,419 ms | 20.9 ms | 24.9 ms | 329 ms |
| [K1 · cache-only](evidence/cache/K1.json) | 2,427 ms | 10.6 ms | 24.3 ms | 321 ms |

These are single observations. Millisecond differences can include transport jitter. The default run logged the same nine checkpoint blocks and a successful RAM restore. There is no evidence here of a 2× gain over existing cache behavior for this use case. Workloads with many parked chats or shared prefixes can differ.

## Reproduce

After [building and verifying assets](README.md), choose the matching pair of suite and profile. Use fresh output names. Each invocation launches a new process. The cache and reopen suites allow partial prompt reads explicitly. The normal greedy suite fails on any reuse.

```bash
python3 tools/nemosand/bench.py --suite reopen --output reopen-defaults.json -- \
  python3 tools/nemosand/profile.py --profile defaults --assets "$ASSETS" \
  --engine "$BASALT_ROOT/bin/basalt" --helper "$DEPS/ns.so"
```

Use cache with control, cache or large-cache, and reopen with defaults or cache-only. The captures use the historical B0 executable. The portable branch deliberately omits previously used supplied-token measurement hooks.

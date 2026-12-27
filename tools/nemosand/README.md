# NemoSand offline fixture checks

Use Python 3.9 or later and an existing Basalt executable with a local Mistral 5 Nano Unbound MXFP4 pack and the DeepSeek M4 donor. The driver uses only the standard library. It starts one local child and exchanges lines over its standard streams. No network service is required.

Follow the [build instructions](../../docs/nemosand/README.md) to prepare the libraries and assets. From the repository root, put the entire local engine command after `--`.

```sh
python3 tools/nemosand/bench.py --output run.json -- python3 tools/nemosand/profile.py --assets "$ASSETS" --engine bin/basalt --helper "$DEPS/ns.so"
python3 -B tools/nemosand/test_bench.py -v
```

The profile selects the two-card peer and cache settings. Record the exact revisions, model and donor checksums, engine options, expert placement and power limits separately for comparisons. The driver neither sets nor verifies those conditions. Use `basalt-bench` for the standard benchmark.

## What runs

Every suite waits for `READY`, makes one untimed greedy request for one token and then measures each request in order. The driver checks the fixture SHA-256 digests before launch, normalizing CRLF to LF. Use `--fixtures data/bench` to select another checkout. The default comes from the repository containing the script.

| Suite | Request order | Sampling and output cap |
| --- | --- | --- |
| `greedy` (default) | Mistral 5 conversation, prose, prose, conversation | Temperature 0, seed 9126, 8192 tokens |
| `ledger` | Greedy order and a 261,888-token synthetic ledger with five keys | Temperature 0 and seed 9126. The final request is capped at 248 tokens. |
| `match` | Mistral 5 conversation, prose, structured JSON | Same greedy settings |
| `fixture-debug` | For each seed, conversation then prose. Seed 1 uses root then Mistral 5 for each case. Seed 2 reverses those pairs. | Temperature 0.6, top-p 0.95, top-k 20, 1200 tokens |
| `cache` | Greedy order followed by two identical 14,852-token prefill prompts | Same greedy settings. The two longer requests are capped at 64 generated tokens. |
| `reopen` | Two long requests, a full conversation, then the long request again | Same limits as the cache suite. |

Only the cache and reopen suites accept partial prompt reads. Each joins the three lines of the pinned prefill fixture once, with a fixed body and no nonce. Check the reuse count for every row and exclude the suite from fresh-rate summaries. See [settings](../../docs/nemosand/settings.md) for the launcher profiles.

The debug suite deliberately feeds incompatible root fixtures to the model. Historical root samples emitted only 2 to 7 distinct IDs in 1200 tokens. Repetition can inflate throughput. Keep all eight diagnostic rows separate from normal results. The debug output includes distinct token counts and the fraction of overlapping four-token groups seen before.

## Reading the JSON

The driver writes a single document to stdout or a new file specified by `--output`. It omits command lines, environment, machine details, engine logs, prompt IDs and generated IDs. Engine flags that write their own files act independently. The default `--timeout 900` covers startup through shutdown in seconds.

Each row records the case, fixture digest, sampling parameters, token counts, finish reason, draft counts, windows and raw engine times. `prompt_ms` includes restore time and `read_ms` measures the net prompt read. `decode_ms` covers generation including reasoning and the stop token when present. The driver measures `first_token_ms` and `wall_ms` from the request write to the first token and completion respectively. Both include pipe overhead.

Decode tokens/s equals 1000 times generated tokens divided by decode milliseconds. For a pooled rate, sum tokens and times separately within the same case and configuration. Window rates and mean milliseconds per window use the same decode interval.

A greedy match requires natural stop, the reference count and the SHA-256 of the entire ordered token list serialized with Python's default `json.dumps(ids)` and ASCII encoding. Equality applies only to these captured sequences. The driver checks generation only. The older three-case experiment also interleaved separate scoring requests. The [synthetic ledger](fixtures/ledger.ids) contains only generated input IDs, with 256 IDs per line. The five seeded records start at offsets 3,928, 65,472, 128,325, 191,178 and 255,340. The reference continuation recovered all five codes in the requested order. The expected digest includes all 76 tokens. A digest difference requires independent scoring of the recovered codes.

Exit 0 means the selected checks completed successfully. Exit 3 preserves the JSON when any greedy reply differs. Exit 1 signals a run or file error, including prompt reuse, incomplete reads, malformed completion records or timeout. Exit 2 indicates incorrect usage. The tests use a mock child and the checked-in fixtures.

## Captured greedy references

These are historical observations. The captures lack verified power limits and do not support a performance comparison. Each cell below gives prompt milliseconds / decode milliseconds / decode windows, in request order. Each row used a fresh process. Original and paired refer to recurrent input weight layouts.

| Process | Conversation | Prose | Prose | Conversation |
| --- | --- | --- | --- | --- |
| Paired 1 | 108.7 / 6530.3 / 796 | 78.3 / 4853.2 / 661 | 47.8 / 4563.4 / 646 | 85.2 / 6373.8 / 802 |
| Original 1 | 109.2 / 6504.6 / 793 | 80.5 / 4833.4 / 662 | 48.0 / 4534.1 / 641 | 85.4 / 6313.5 / 791 |
| Original 2 | 108.9 / 6507.3 / 793 | 78.8 / 4845.1 / 664 | 48.7 / 4546.6 / 645 | 86.0 / 6362.2 / 804 |
| Paired 2 | 108.9 / 6545.5 / 799 | 80.0 / 4832.3 / 661 | 48.3 / 4566.6 / 646 | 85.8 / 6351.1 / 800 |

The separate three-case capture supplied the reference hashes. All 16 replies above matched the corresponding conversation or prose digest.

| Case | Input | Generated | Prompt ms | Decode ms | Windows | Generated token SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| Conversation | 39 | 1698 | 112.8 | 7059.2 | 812 | `3eb47cbbb819ff9e2465db5d9817f0e0f8565799f3bc1a0786351206e44325da` |
| Prose | 22 | 1177 | 72.7 | 5342.9 | 687 | `863ad90cabcad40e73ec43ffe73e14c0f512586c3e960799a5155c5b08a9c9c2` |
| Structured JSON | 97 | 7442 | 290.6 | 8412.7 | 455 | `7b340ad37d62aa8afd976fb3c4e55daa6dd132f7b6ae5556e5ff43ff73dc0fec` |

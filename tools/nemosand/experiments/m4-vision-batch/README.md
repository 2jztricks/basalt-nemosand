# Four sessions, dynamic vision and a shared 1M context

R112 runs Mistral 5 Nano Unbound MXFP4 with NemoSand M4 on a 16 GiB RTX 5080 and a 16 GiB RTX 5060 Ti. **One request can use the full 1,048,576-token window.** Up to four active requests share that token budget. Input, image tokens, the chat template, tool definitions, reasoning and generated text all count. Near capacity, fewer requests can fit.

The [model configuration](model.example.json) uses the engine's peer mode. The helper GPU serves experts and takes a share of selected projections. Exchanges between these cards go through the host. This setup requires no direct device-to-device peer access. The GPUs ran at stock clocks with power limits of 360 W and 180 W. The Linux driver was 620.70.06.

## What changed

- Each verification segment gathers its own Engram rows from committed token history and the current proposed tokens. Gather happens before graph launch, including replay. A shared stream orders the copies. Each session registers with the shared projection resources.
- The paired feed-forward layout supports up to 32 rows. Four slots and four draft tokens require at most 20 verification rows. The single-session fast paths stay separate from concatenated inputs.
- On the tested two-card configuration, the pool keeps the full admission budget. With lazy device memory mapping and automatic expert placement, each slot initially reserves room for 32,768 positions. Until more cells are needed the rest can hold replaceable expert copies. The primary GPU's expert tier grew from 2.62 to 8.21 GiB in the short test.
- The image encoder stays staged in 3.11 GiB of pinned system RAM. Dynamic vision borrows about 0.85 GiB of VRAM during an encode. The image pass consumes embeddings directly. Engram lookup resumes on text.
- The conversation cache saves matching prefixes of at least 512 tokens. Up to 12 parked conversations share 4 GiB of RAM. Disk retention is capped at 32 GiB with an 8 GiB write queue limit. The checkpoint pool has a separate 2 GiB ceiling. None of these budgets extends model context.

## Single-request speed with four slots enabled

| Basalt prompt | Four slots with full memory reservation | Four slots with elastic placement | Change |
|---|---:|---:|---:|
| Conversation | 218.41 tok/s | 270.98 tok/s | +24.07% |
| Prose | 225.30 tok/s | 260.76 tok/s | +15.74% |

The [eight HTTP measurements](decode.csv) used the Basalt conversation and prose prompts at low reasoning effort, temperature 0.6, top-p 0.95 and top-k 20. The order was conversation and prose at seed 1, then prose and conversation at seed 3. The server tokenized the prompts to 39 and 22 tokens. Each rate divides all generated tokens, including reasoning, by total engine decode time for that row. The CSV separates prompt reuse, decode milliseconds and client elapsed time. Some warm prompts reused 38 or 21 input tokens. These are service measurements, separate from a fresh native benchmark card.

Each of the four paired replies had the same completion length and the same visible answer digest prefix. This sample does not establish logit equality or general quality parity. The runs used one load per configuration in a fixed order, with some prompt reuse and different disk queue limits. The earlier [one-slot 262K measurements](../history-prefetch/README.md) remain the speed reference for that workload.

## Validation

[check.py](check.py) recomputes the rates and checks the four paired answer fingerprints and the profile settings. The following are separate hardware observations.

Four simultaneous streams returned four distinct requested identifiers. The interval shared by all four streams lasted 1.44 seconds from the last first delta to the first stream ending. The first delta can contain reasoning. Inline blue and red image probes, streamed arithmetic and a forced function call passed. In a second run with five clients, the first four streams overlapped, and the fifth started producing output 109 ms after the earliest stream ended. Each returned its own identifier.

### Disk restore on the elastic build

The context test placed an identifier before repeated filler and asked for it at the end. After a graceful unload, reload and a warm-up, the client sent the original history with a short follow-up. Both identifiers came back correctly. The timings below exclude model loading.

| Follow-up prompt | Reused positions | New positions | Disk read | Restore including read | End-to-end reply |
|---:|---:|---:|---:|---:|---:|
| 1,047,593 | 1,047,543 | 50 | 1.550 s | 1.860 s | 2.515 s |
| 280,141 | 280,102 | 39 | 0.641 s | 0.729 s | 1.755 s |

**A fresh million-token input is expensive.** The first prompt contained 1,047,544 tokens. At that depth the 5080 had insufficient staging space for the fast prefill path. Basalt switched to smaller decode windows. Reading took 992.09 s at 1,055.9 input tokens/s. The request completed in 992.61 s including its 36 generated tokens. The model then saved 6.42 GiB to disk on unload. This tests capacity and exact retrieval on a synthetic input. It cannot establish comprehension over a million tokens of natural text.

## Reproduce the engine

Use [the pinned review branch revision](https://github.com/2jztricks/basalt-nemosand/tree/4a4ca94ea160bcc70a5ceb2f2050a840c0d93af9) in a separate clean checkout. Set D to the absolute path of this report in a checkout containing these patches. Apply both patches from the pinned checkout root. The support patch collects the R86 files needed by this build, including the shared CUDA kernels, matching CPU and GPU sector layout, and rows.cu build rule. Do not combine it with the older experimental patches.

```bash
git apply --check --whitespace=nowarn "$D/R86-support.patch"
git apply --whitespace=nowarn "$D/R86-support.patch"
sha256sum -c "$D/R86-support.sha256"
git apply --check "$D/R112.patch"
git apply "$D/R112.patch"
sha256sum -c "$D/R112.sha256"
python3 "$D/check.py"
```

A clean reconstruction compiled successfully. The deployed and reconstructed executables had identical x86-64 text bytes. Their 2,809 CUDA text sections matched by code hash and size across 62 CUDA binary files after normalizing the path-dependent part of anonymous namespace names. The full executable hashes differ. Inference measurements here were made with the deployed build.

The support patch changes 19 source files and one CMake file. Both manifests cover all 23 relevant source files and CMake, including four source files that are unchanged until the second patch. The first patch preserves five whitespace-only lines for the archived R86 file checksums. The second patch changes seven Mistral 5 sources. Use a dedicated Linux x86-64 build with CUDA 13, SM 120, `BASALT_MODELS=mistral5` and `BASALT_NEMOSAND_M4=ON`. The patches include shared kernel changes for this build. Keep the unpatched tree for other uses.

To reconstruct the reserved-memory control, start with the verified R112 sources in a separate checkout. Apply [R112-reserved.patch](R112-reserved.patch) to disable the multi-slot expert loan. Set `conversation-cache-disk-queue-mib` to 4096 in a copy of the example configuration. All model flags, placement weights, cache budgets apart from that queue, and sampling settings stay the same. The control was measured first.

Follow the [engine, helper and asset instructions](../../../../docs/nemosand/README.md) through the asset check. Use that checkout's server dependencies, helper, vocabularies and [pinned model files](../../assets.json). Keep the original loader's library search path. For this profile replace the placeholders in private copies of both JSON files.

- `<ASSETS>` is the directory containing the verified assets. Keep both Unbound GGUF shards together.
- `<LIB>` contains the built helper ns.so.
- `<PRIVATE_CACHE>` is writable only by the service account. Use a separate directory for each pack or adapter revision. Saved context contains private conversation data.

Set the variables in [environment.example.json](environment.example.json) in the service environment before running Basalt. Each value is one string, including the space-separated layer weights. Only the model JSON is a Basalt configuration file. The older profile.py launcher resets the M4 environment and selects its own single-slot flags, so start this profile with the engine directly.

```bash
bin/basalt serve --python "$PYTHON" --config "$CONFIG"
```

The example binds to loopback. Check the health response for a loaded model, image support and the full context. Start four separate streaming requests with distinct test strings and check that all finish with the right identifiers. To restore, send the same message prefix and append the new turn. Check the response's cached-token count. Eviction, template changes, edits or an incompatible cache can require another read. Protect the cache directory as you would the original conversations.

# Nano M4 history and prefetch trials

**Keep R86 as the 262K reference.** R104 was slightly faster across the two short workloads. R86-C was faster on the long conversation. R108–R111 gave no clear reason to change the reference.

## Fresh decode

Mistral 5 Nano Unbound MXFP4 with M4 at 0.8, FP8 KV, 262,144 tokens of capacity, one stream and spec 4. An RTX 5080 ran the primary work and an RTX 5060 Ti helped with experts and projections. Rates divide generated tokens by decode seconds and exclude prefill. Each short workload pools two full replies with zero input reuse. The deep run generated 1,200 tokens after 260,888 input tokens.

| Run | Helper slots | Conversation t/s | Prose t/s | Short pooled t/s | Deep t/s |
|---|---:|---:|---:|---:|---:|
| R86-A | 4,263 | 285.10 | 274.27 | 280.35 | 231.73 |
| R86-C | 4,292 | 285.91 | 275.01 | 281.12 | 232.94 |
| R104 | 4,292 | 287.21 | 274.98 | 281.83 | 231.57 |

These are separate loads with one deep reply each. R86-C committed 2.0702 tokens per conversation pass in 7.241 ms. At that yield, 800 t/s would require 2.588 ms per pass.

[Decode totals](decode.csv) include the diagnostic loads and a separate retrieval check. R108 and R111 interleaved treatments within replies, so their whole-load rates cannot establish individual arm speeds. **R109 used the wrong guard.** Its timing is retained only as a control observation. The intended optimization remains unmeasured.

## Verification

Positive values mean extra time in microseconds. Arm 0 was control. R108 used early side work in arm 1 and last-arriver scan fusion in arm 2. R111 used primary prefetch in arm 1 and helper prefetch in arm 2. Arm 3 enabled both features in each trial.

| Trial | Workload | Quartets | Arm 1 effect | Arm 2 effect | Both vs control |
|---|---|---:|---:|---:|---:|
| R108 | Short | 792 | −4.26 | +13.76 | +12.41 |
| R108 | Deep | 143 | −4.37 | +7.14 | +15.09 |
| R111 | Short | 792 | +608.85 | +8.11 | +615.50 |
| R111 | Deep | 142 | +810.60 | −7.23 | +802.46 |

Primary prefetch increased verification time substantially. The helper effect changed sign across workloads. The short comparison of helper alone against control was +7.11 µs.

[Verification timings](verification.csv) retain complete four-arm groups within a request and width, after excluding the first 32 windows of each request and keeping widths 2–4. Each main effect averages the two differences obtained by switching one feature on while holding the other fixed. Each column trims 10% from each tail of its group differences before averaging. Windows within a reply are correlated.

## Draft history

R111 independently varied multi-token prediction history. Arm 0 used baseline history, arm 1 sliced KV history and arm 2 added reuse. Each [triplet](history.csv) groups three arms within a request at the same retained length. Timing runs from the draft call to the next verification start. After the same warmup exclusion, each duration was centered on the workload median for its draft step count. The table uses the same trimming rule.

| Workload | Triplets | Slice vs baseline µs | Reuse vs slice µs | Combined vs baseline µs |
|---|---:|---:|---:|---:|
| Short | 1,062 | +11.45 | −6.68 | +2.47 |
| Deep | 192 | +13.71 | −3.65 | +8.46 |

The combined change showed no overall saving. All 48 BF16 KV and index comparisons matched exactly across 138,720 bytes, with six checks per candidate at each width from 1 through 4. Each R108, R109 and R111 load matched the reference on 7,837 generated tokens and 1,192 forced score rows. These checks cover the tested cases only.

In the separate [R110 replay](replay.csv), stock, control and taps required 3,749, 3,757 and 3,791 passes for the same 7,267 tokens. Taps reduced yield from 1.9384 to 1.9169 tokens per pass. Replay measures yield only.

## Reproduce the calculations

Run `python3 check.py` with the Python standard library. The checker recomputes rates, pass budgets, trimmed effects and replay yields from the sanitized tables. It also prints each feature alone against control after the three verification columns. Output parity and cache comparisons were checked during the original trials. The timing tables omit request order and model outputs.

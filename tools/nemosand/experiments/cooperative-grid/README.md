# Cooperative grids for Nano M4

R51 tests two schedules against the [early merge](../early-merge/README.md) control. This is a separate experiment. It leaves the normal launcher and engine sources unchanged.

- Mode 0 keeps the existing split and earlier expert merge.
- Mode 1 combines the helper grid and state replay below with a primary cooperative kernel. After the input projection, it processes the remote columns, convolution, recurrent scan, gate, quantization and output projection in one launch. The primary used 84 blocks with 512 threads each.
- Mode 2 stages the activation and produces the helper's projection tiles in one cooperative launch of 72 blocks. A second grid on the primary replays accepted prefixes and updates convolution history across 32 recurrent layers on partial acceptance. Mode 2 uses the control's forward kernels on the primary.

Both devices still join through events. The persistent replay covers state updates after verification. The forward pass still uses separate launches between layers.

## Single-stream results

| NS_GRID | Conversation tok/s | Prose tok/s | Chat change forward / reverse | Prose change forward / reverse |
|---|---:|---:|---:|---:|
| 0 | 266.43 | 266.03 | reference | reference |
| 1 | 244.97 | 240.23 | −8.72% / −7.38% | −10.14% / −9.26% |
| 2 | 267.41 | 266.48 | +0.33% / +0.41% | +0.26% / +0.08% |

The mode 2 difference is small enough to warrant independent repeats. The experiment measures the helper and state replay together. It cannot attribute a gain to either change alone.

The binary SHA-256 for all six loads was `79159fc3b0fdf03dc25dafe2e2c4b02b2dd88eb23ae690b572d3f3ada7ec6fd4`. The two-card setup used an RTX 5080 and RTX 5060 Ti at 360 W and 180 W limits, 11 CPU workers, 4,292 helper slots and unchanged primary placement. The engine used Unbound MXFP4 with M4 at 0.8, FP8 KV, 262,144 capacity, spec 4 and the R43 early merge settings with probes off.

Modes ran in order 1, 2, 0, 0, 2, 1. Each load used two short Basalt prompts at temperature 0.6, top-p 0.95 and top-k 20. Seeds 1, 211 and 3 ran in reverse order in the second half. Each answer emitted 1,200 tokens including reasoning, with zero prompt reuse. The rates pool tokens over decode time. All 43,200 emitted IDs including repeats matched their references. Twelve forced score rows per load were byte-identical. These checks cover six prompt and seed pairs. Full model KL and filled-context performance were outside this test.

## Checking the evidence

Run `python3 verify.py` here to check the fixture and recompute paired results. To reconstruct the four modified files from the repository root, use the commands below. These are experimental translation units. Additional local dependencies are needed for the complete benchmark build.

```sh
set -e
d="$PWD/tools/nemosand/experiments/cooperative-grid"
work=$(mktemp -d)
for name in session.cpp session_forward.cpp
do
    git show d0f77931a15ca4aad42345a6dff198da89f0d4a1:src/models/mistral5/"$name" > "$work/$name"
done
(
    cd "$work"
    git apply --whitespace=nowarn "$d/../early-merge/prerequisite.patch"
    git apply --whitespace=nowarn "$d/../early-merge/Nano-R43.patch"
    git apply --whitespace=nowarn "$d/r43-support.patch"
    shasum -a 256 -c "$d/r43.sha256"
    git apply --whitespace=nowarn "$d/R51.patch"
    shasum -a 256 -c "$d/r51.sha256"
)
```

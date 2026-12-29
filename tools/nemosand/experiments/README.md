# Experiments outside the normal launch path

The source changes selected for the review build are already in the engine, gated by BASALT_NEMOSAND_M4. Keep these patches separate. Several change the same files or require intermediate builds. Applying the whole directory would invalidate the comparison.

## Reconstructing the earlier variants

- **original-m4.patch** applies to the clean Basalt source at 468552bf. It contains the earlier M4 session paths and GPU projection. Use **original-helper.patch** separately on the branch's engram.cpp to revert memoization and read staging in the helper. Apply each in the appropriate clean tree. The 19-file review guard is unnecessary in a reconstructed historical tree.
- **request-diagnostic.patch** records the original supplied-token and log instrumentation. It can change request semantics in scoring mode. Keep it out of serving and all normal performance runs. It is included to explain the historical comparison and forced-input timing tables.
- **ns-early.patch** and **ns-dual.patch** are alternatives for the older GGUF path. They each apply after the two NemoSand patches and tokenizer.patch in the [build instructions](../../../docs/nemosand/README.md). Neither is needed by the Basalt engine.

## Basalt source deltas

| Historical patch | Study or status |
| --- | --- |
| Nano-match | CPU and GPU arithmetic agreement. The selected engine already contains this work. |
| Nano-MK | Ordered expert merge and RMS normalization. The selected feature mask uses fusion alone. |
| Nano-peer-transfer | Packed input and direct host output. Requires prior layout changes. |
| Nano-pool | CPU grain size variants. The selected schedule requires 12 participating threads. |
| Nano-dense | Recurrent projection layout experiment. Compiled but disabled. |
| mma-exact | Exactness instrumentation and INT8 MMA comparison. Kept out of the selected build. |
| Nano-extend | Wider supplied windows. These tests do not generate their own correct next tokens. |
| Nano-gdp, Nano-pair, Nano-mx800 | Recurrent, paired and small-batch arithmetic experiments. |
| Nano-skip, Nano-sibling | Verification and vocabulary screening alternatives. |
| Nano-commit, Nano-handoff | State commit and prompt handoff experiments. |

These are snapshots from separate points during tuning. A patch applying cleanly does not imply the rest of that experiment has been enabled. Use the [source manifest](../engine-sources.json) and profile launcher to reproduce the reviewed path.

## Shortlist coverage simulation

The two draft-ranks tables record the best and worst tie rank of the correct token in each of 15 future positions per anchor. There are no token IDs in these tables. The calculation grants the selector perfect knowledge of future correctness, gives it free drafting, and charges measured verification times from the width tests. It computes a shortest path using valid prefixes. This optimistic model cannot measure a real drafter's throughput. The sensitivity script adds widths below four, checks the dynamic program against 90 small randomized cases and explores different costs.

Use Python with NumPy in an empty directory. Both scripts refuse to overwrite output files.

```bash
root="$(git rev-parse --show-toplevel)"
cd "$(mktemp -d)"
python3 -B "$root/tools/nemosand/experiments/budget.py"
python3 -B "$root/tools/nemosand/experiments/sensitivity.py"
for f in Nano-spruce*.csv
do
  cmp "$f" "$root/docs/nemosand/evidence/$f"
done
```

The measured-width model with tie wins, free drafting and a perfect top-129 selector reaches 723.60 conversation and 627.22 prose tokens/s at widths 4–16. Including the shorter widths gives 729.81 and 640.91. These figures apply only to the frozen draft ranks, stated costs and captured prompts.

## Earlier expert merge

[Schedule experiment and verification](early-merge/README.md) covers the two-stream merge, trial order, output checks and remaining verification cost.

## Cooperative grids

[Dual-GPU verification and state replay](cooperative-grid/README.md) compares primary and helper grids against the earlier merge control.

## Helper projection layout

[Vector loads in the cooperative helper grid](helper-vector/README.md) compares two CUDA schedules and checks the physical lane mapping.

## Short-window reduction

[Compact partial sums on the primary and helper](compact-reduction/README.md) compares four-column reductions and staggered weight reads under identical expert placement.

## Engram verification

[Deferred value projection and concurrent donor lookup](deferred-m4/README.md) measures exact zero gates, graph dependencies and verification time on two unequal GPUs.

## Verification by width

[Warp reductions and Engram overlap](warp-sums/README.md) compares two CUDA reductions and two changes for wider windows. Includes the mixed-request stall and separate long-context checks.

[Basalt 0.12 gate overlap](gate-overlap/README.md) isolates the output projection launch change and checks which release optimizations apply to two unequal GPUs.

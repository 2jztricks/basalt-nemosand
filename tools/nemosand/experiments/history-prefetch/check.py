"""Recompute the reported rates and timing contrasts with Python 3."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(name):
    with Path(__file__).with_name(name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(value, expected, tolerance=0.0051):
    if abs(value - expected) > tolerance:
        raise ValueError((value, expected))


def contrasts(label, rows, expected):
    close(len(rows), expected[0], 0)
    k = len(rows) // 10
    results = []
    for column, target in zip(zip(*rows), expected[1:]):
        middle = sorted(column)[k:-k]
        value = sum(middle) / len(middle)
        close(value, target)
        results.append(round(value, 2))
    print(label, len(rows), results)


decode = defaultdict(dict)
for row in read("decode.csv"):
    tokens = int(row["tokens"])
    ms = float(row["decode_ms"])
    close(1000 * tokens / ms, float(row["tokens_s"]), 0.00051)
    decode[row["trial"]][row["workload"]] = tokens, ms, int(row["passes"])

for trial, data in decode.items():
    close(sum(v[0] for v in data.values()), 7837, 0)
    short = [data[k] for k in ("conversation", "prose")]
    pooled = 1000 * sum(v[0] for v in short) / sum(v[1] for v in short)
    print(trial, "short pooled tokens/s", round(pooled, 2))

tokens, ms, passes = decode["R86-C"]["conversation"]
close(tokens / passes, 2.0702)
close(ms / passes, 7.24085)
close(1000 * tokens / passes / 800, 2.58776)

quartets = defaultdict(list)
for row in read("verification.csv"):
    a, b, c, d = (int(row[f"arm{i}_us"]) for i in range(4))
    quartets[row["trial"], row["workload"]].append(
        ((b + d - a - c) / 2, (c + d - a - b) / 2, d - a, b - a, c - a)
    )
for trial, workload, expected in [
    ("R108", "short", (792, -4.26, 13.76, 12.41, -0.07, 10.88)),
    ("R108", "deep", (143, -4.37, 7.14, 15.09, -21.43, 8.98)),
    ("R111", "short", (792, 608.85, 8.11, 615.50, 615.49, 7.11)),
    ("R111", "deep", (142, 810.60, -7.23, 802.46, 802.75, -23.11)),
]:
    contrasts(trial + " " + workload, quartets[trial, workload], expected)

history = read("history.csv")
for workload, expected in [
    ("short", (1062, 11.45, -6.68, 2.47)),
    ("deep", (192, 13.71, -3.65, 8.46)),
]:
    times = defaultdict(list)
    triples = []
    for row in history:
        if row["workload"] != workload:
            continue
        triple = [(row[f"steps{i}"], int(row[f"ns{i}"])) for i in range(3)]
        triples.append(triple)
        for step, ns in triple:
            times[step].append(ns)
    offsets = {step: median(values) for step, values in times.items()}
    effects = []
    for triple in triples:
        a, b, c = ((ns - offsets[step]) / 1000 for step, ns in triple)
        effects.append((b - a, c - b, c - a))
    contrasts("history " + workload, effects, expected)

replay = read("replay.csv")
for row in replay:
    close(int(row["tokens"]) / int(row["passes"]), float(row["tokens_per_pass"]), 0.00000051)
    if row["workload"] == "all":
        for key in ("tokens", "passes"):
            close(sum(int(r[key]) for r in replay if r["arm"] == row["arm"]
                      and r["workload"] != "all"), int(row[key]), 0)
        print(row["arm"], row["passes"], row["tokens_per_pass"])

"""Recompute rates from archived timings without a GPU, network or model files."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import bench
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("nano_profile", Path(__file__).with_name("profile.py"))
profile = module_from_spec(spec)
spec.loader.exec_module(profile)

ROOT = Path(__file__).resolve().parents[2] / "docs/nemosand/evidence"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch for {label}")


def rate(rows, n, ms):
    return sum(int(r[n]) for r in rows) * 1000 / sum(float(r[ms]) for r in rows)


def main():
    for key in bench.FIXTURES:
        bench.fixture(bench.BENCH, *key)
    for tag in dict.fromkeys(r["Run"] for r in read("three-chats")):
        subset = [r for r in read("three-chats") if r["Run"] == tag]
        require(len(subset) == 3 and all(int(r["Reused"]) == 0 for r in subset), tag)
        print(tag, round(rate(subset, "Generated", "Decode ms"), 3), "tokens/s",
              round(sum(float(r["Wall seconds"]) for r in subset), 3), "wall seconds")

    raw = {}
    for line in (ROOT / "engine-records.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["study"], r["run"], r["case"]
        case = r["case"].split("-")[-1]
        tokens = bench.fixture(bench.BENCH, "mistral5", case)
        require(hashlib.sha256(json.dumps(tokens).encode()).hexdigest() == r["input_sha256"], key)
        fields = r["done"].split()
        require(fields[0] == "DONE" and fields[5] == "stop" and int(fields[8]) == 0, key)
        require((int(fields[1]), r["output_sha256"]) == bench.GREEDY[case], key)
        require(int(fields[2]) == int(fields[14]) == len(tokens) and key not in raw, key)
        raw[key] = (int(fields[1]), float(fields[4]), int(fields[16]))
    sources = {"Nano-dense": "dense800", "Nano-mma": "mma800", "Nano-MK": "mk800",
               "Nano-pool": "pools800"}
    checked = set()
    for row in read("timing-summary"):
        source, setting, case = row["Source"], row["Setting"], row["Task"]
        data = [r for r in read(source) if r["Setting"] == setting and r["Stream"] == case]
        require(int(row["Repeats"]) == len(data), row)
        require(all(r["Matched reference"] == "True" and int(r["Reused count"]) == 0 for r in data), row)
        for r in data:
            if source in sources:
                key = sources[source], r["Run"], r["Sequence"] + "-" + case
                require(raw[key] == (int(r["Generated"]), float(r["Elapsed decode ms"]), int(r["Windows"])), key)
                checked.add(key)
        n = sum(int(r["Generated"]) for r in data)
        ms = sum(float(r["Elapsed decode ms"]) for r in data)
        passes = sum(int(r["Windows"]) for r in data)
        require(n == int(row["Generated"]) and abs(ms - float(row["Decode ms"])) < .001, row)
        require(passes == int(row["Passes"]), row)
        for col, value in (("Tokens per second", n * 1000 / ms), ("ms per pass", ms / passes),
                           ("Passes per second", passes * 1000 / ms), ("Tokens per pass", n / passes)):
            require(round(value, 4) == float(row[col]), row)
    require(checked == set(raw) and len(raw) == 80, "record coverage")
    print("Checked", len(raw), "raw records and all pooled timing rows")
    groups = defaultdict(list)
    for f in sorted(ROOT.glob("review/*.json")):
        data = json.loads(f.read_text())
        for row in data["runs"]:
            case = row["case"]
            if case == "near-capacity":
                ids = bench.fixture(bench.BENCH, "synthetic", "ledger")
                digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                require(row["input_sha256"] == digest and row["prompt_tokens"] == len(ids), f)
                require((row["generated"], row["token_sha256"]) == bench.GREEDY["ledger"], f)
            if case in bench.GREEDY:
                match = (row["generated"], row["token_sha256"]) == bench.GREEDY[case]
                require(match == row["matches_reference"], f)
            require(row["read_tokens"] == row["prompt_tokens"] and row["reused_tokens"] == 0, f)
            require(abs(row["decode_tokens_s"] - 1000 * row["generated"] / row["decode_ms"]) < .0001, f)
            groups[data["profile"][0], case].append(row)
    profiles = {"A": "control", "B": "workers", "C": "reserves", "R": "control", "P": "control"}
    expected = {"A1", "B1", "C1", "C2", "B2", "A2", "P1", "R1", "R2", "P2"}
    require({f.stem for f in (ROOT / "review").glob("*.json")} == expected, "run inventory")
    for f in (ROOT / "review").glob("*.json"):
        data = json.loads(f.read_text())
        cases = ["conv", "prose", "prose", "conv"] + (["near-capacity"] if f.stem == "R2" else [])
        require([r["case"] for r in data["runs"]] == cases and data["profile"] == f.stem, f)
        require(data["flags"] == profile.options(profiles[f.stem[0]]), f)
    cache_profiles = {"D2": "cache", "F2": "control", "S1": "large-cache",
                      "H1": "defaults", "K1": "cache-only"}
    seen = set()
    for tag, name in cache_profiles.items():
        data = json.loads((ROOT / "cache" / (tag + ".json")).read_text())
        require(data["flags"] == profile.options(name), tag)
        plan = list(bench.schedule("reopen" if tag in ("H1", "K1") else "cache"))
        require(len(plan) == len(data["runs"]), tag)
        for (_, case, cap, params), row in zip(plan, data["runs"]):
            require(case == row["case"] and row["cap"] == cap and row["sampling"] == params, tag)
            require(row["read_tokens"] + row["reused_tokens"] == row["prompt_tokens"], tag)
            if case == "prefill":
                require(row["generated"] == 64 and row["prompt_tokens"] == 14852, tag)
                seen.add(row["token_sha256"])
            else:
                require((row["generated"], row["token_sha256"]) == bench.GREEDY[case], tag)
    require(len(seen) == 1, "long prompt digests")
    print("Verified five cache diagnostics and all profile arguments")
    for key, rows in groups.items():
        print(*key, len(rows), round(rate(rows, "generated", "decode_ms"), 3), "tokens/s",
              sum(r["matches_reference"] for r in rows), "matches")


if __name__ == "__main__":
    main()

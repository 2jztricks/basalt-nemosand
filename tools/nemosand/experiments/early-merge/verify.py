"""Recompute paired decode results and check the recorded fixture hashes."""
import csv
from collections import defaultdict
from pathlib import Path


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    with Path(__file__).with_name("requests.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert sum(int(r["tokens"]) for r in rows) == 130480
    assert len({r["score_hash"] for r in rows}) == 1
    for trial in ("43", "44", "45"):
        loads = defaultdict(dict)
        for r in rows:
            if r["trial"] != trial:
                continue
            tag = r["load"]
            assert r["slots"] == "4292" and r["reused"] == "0"
            assert int(r["early"]) == (tag[1] == "1")
            assert int(r["probe"]) == (tag[1] == "4")
            key = r["case"], r["seed"]
            assert key not in loads[tag]
            loads[tag][key] = r
        order = ["r0", "r1", "t1", "t0"]
        assert list(loads) == (["r4", *order, "t4"] if trial == "43" else order)
        ref = loads["r0"]
        assert len(ref) == (16 if trial == "45" else 6)
        for run in loads.values():
            assert run.keys() == ref.keys()
            for key, row in run.items():
                for field in ("input_hash", "tokens", "token_hash"):
                    assert row[field] == ref[key][field]
        groups = defaultdict(list)
        for key in ref:
            case = key[0]
            groups[case.split("-")[0] if case.startswith("new-") else case].append(key)
        for name, keys in groups.items():
            rates = []
            for tags in (("r0", "t0"), ("r1", "t1")):
                batch = [loads[tag][k] for tag in tags for k in keys]
                rates.append(1000 * sum(int(r["tokens"]) for r in batch)
                             / sum(float(r["decode_ms"]) for r in batch))
            a, b = rates
            print(f"{trial} {name:15} {a:.2f} -> {b:.2f} tok/s  {b/a - 1:+.2%}")


if __name__ == "__main__":
    main()

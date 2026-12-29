"""Recompute the four-slot request rates and compare paired answer digests."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    model, = json.loads((HERE / "model.example.json").read_text())["models"]
    env = json.loads((HERE / "environment.example.json").read_text())
    assert model["max-context"] == 2**20 and model["kv-pool"] and model["fit-max-tokens"]
    assert model["max-running"] == model["spec"] == 4 and model["vision"] == "dynamic"
    assert model["conversation-cache-mib"] == 4096 and model["conversation-cache-disk-mib"] == 32768
    assert model["conversation-cache-min-tokens"] == model["conversation-cache-disk-min-tokens"] == 512
    assert model["conversation-cache-disk-queue-mib"] == 8192
    assert (model["gpu-mode"], model["gpu"], model["kv"]) == ("peer", "0,1", "fp8")
    weights = list(map(int, env["NS_LAYER_COUNTS"].split()))
    assert len(weights) == 29 and sum(weights) == 2929
    assert env["NEMOSAND_ALPHA0"] == "0.80" and env["NEMOSAND_SMASK"] == "0,0,1"
    with (HERE / "decode.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    data = {(r["pool"], r["case"], int(r["seed"])): r for r in samples}
    assert len(samples) == len(data) == 8
    for case in ("conv", "prose"):
        rates = []
        for pool in ("reserved", "elastic"):
            pair = [data[pool, case, seed] for seed in (1, 3)]
            for row in pair:
                other = data["reserved", case, int(row["seed"])]
                for field in ("input", "generated", "answer_sha256_prefix"):
                    assert row[field] == other[field]
                assert 0 <= int(row["reused"]) < int(row["input"])
                assert 0 < int(row["decode_ms"]) <= float(row["http_s"]) * 1000
            rates.append(1000 * sum(int(r["generated"]) for r in pair) / sum(int(r["decode_ms"]) for r in pair))
        print(f"{case} {rates[0]:.2f} -> {rates[1]:.2f} tok/s ({100 * (rates[1] / rates[0] - 1):+.2f}%)")


if __name__ == "__main__":
    check()

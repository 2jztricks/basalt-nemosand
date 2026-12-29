"""Recompute R51 speed and check matched input, output and forced score digests."""
import csv
from pathlib import Path


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with Path(__file__).with_name("requests.csv").open() as f:
        rows = list(csv.DictReader(f))
    tags = "p00r1 p00r2 p00r0 p00t0 p00t2 p00t1".split()
    assert [r["tag"] for r in rows] == [tag for tag in tags for _ in range(6)]
    assert len({r["scores_hash"] for r in rows}) == 1
    ref = {}
    for tag in tags:
        run = [r for r in rows if r["tag"] == tag]
        assert len({(r["case"], r["seed"]) for r in run}) == 6
        for r in run:
            assert r["tokens"] == "1200" and r["mode"] == tag[-1]
            assert r["slots"] == "4292" and r["tier"] == "35ebb3669b"
            key = r["case"], r["seed"]
            pair = r["input_hash"], r["token_hash"]
            assert ref.setdefault(key, pair) == pair
    assert len(ref) == 6
    for case in ("sample-conv", "sample-prose"):
        def rate(mode, order=""):
            group = [r for r in rows if r["tag"].startswith("p00" + order)
                     and r["case"] == case and r["mode"] == mode]
            assert len(group) == (3 if order else 6)
            return 1200000 * len(group) / sum(float(r["decode_ms"]) for r in group)

        for mode in "012":
            gains = [rate(mode, order) / rate("0", order) - 1 for order in "rt"]
            print(case, mode, f"{rate(mode):.2f} tok/s", *(f"{g:+.2%}" for g in gains))


if __name__ == "__main__":
    main()

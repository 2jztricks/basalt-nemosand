"""Run from the repository root with python3 -B tools/nemosand/test_bench.py."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest import mock

if __package__:
    from . import bench
else:
    import bench


HERE = Path(__file__).resolve().parent
DATA = bench.BENCH if bench.BENCH.is_dir() else Path("data/bench")


def mock_engine(mode):
    print("INFO private-marker", flush=True)
    print("private-marker", file=sys.stderr)
    print("READY 262144 stop", flush=True)
    for index, line in enumerate(sys.stdin):
        if line.strip() == "QUIT":
            return int(mode == "bad-exit")
        fields = line.split()
        assert fields[0] == "GEN"
        prompt = fields[-1].split(",")
        if index == 0:
            assert fields[1:4] == ["1", "temperature=0", "1,213,312"]
        elif mode == "hang":
            time.sleep(20)
        elif mode == "error":
            print("ERR private-marker", flush=True)
            return 1
        elif mode == "eof":
            return 0
        elif mode == "debug":
            assert fields[1:6] == ["1200", "temperature=0.6", "top_p=0.95", "top_k=20",
                                   "seed=1" if index <= 4 else "seed=2"]
        else:
            assert fields[1:4] == ["8192", "temperature=0", "seed=9126"]
        count = 1 if not index else 4
        print("REUSED 0")
        for _ in range(count):
            print("T 65432")
        size = len(prompt)
        reused = int(mode == "reuse" and index > 0)
        if mode == "count" and index:
            count += 1
        print(f"DONE {count} {size} 2.5 10.0 stop 0 1 {reused} 0 0 0 0 0.0 {size} 0 1 2.4", flush=True)
    return 1


def command(mode):
    return [sys.executable, "-B", str(HERE / "test_bench.py"), "--mock", mode, "--serve", "private-marker"]


class BenchTests(unittest.TestCase):
    def cli(self, mode, *options):
        return subprocess.run([sys.executable, "-B", str(HERE / "bench.py"), "--fixtures", str(DATA),
                               *options, "--", *command(mode)], capture_output=True, text=True, timeout=8)

    def test_greedy_timing_and_identity(self):
        digest = hashlib.sha256(b"[65432, 65432, 65432, 65432]").hexdigest()
        with mock.patch.dict(bench.GREEDY, dict(conv=(4, digest), prose=(4, digest))):
            rows = bench.run(command("ok"), "greedy", DATA, 5)["runs"]
        self.assertEqual([r["case"] for r in rows], ["conv", "prose", "prose", "conv"])
        self.assertEqual([r["prompt_tokens"] for r in rows], [39, 22, 22, 39])
        self.assertTrue(all(r["matches_reference"] for r in rows))
        self.assertEqual(rows[0]["decode_tokens_s"], 400)
        self.assertEqual(rows[0]["read_ms"], 2.4)
        self.assertEqual(rows[0]["windows_s"], 100)

    def test_cached_reads_require_explicit_mode_and_accounting(self):
        fields = "DONE 1 22 1.0 3.0 stop 0 0 21 0 0 0 0 0.0 1 0 1 0.9".split()
        with self.assertRaises(bench.BenchError):
            bench.parse_done(fields, 22, [19], 1)
        row = bench.parse_done(fields, 22, [19], 1, allow_reuse=True)
        self.assertEqual(row["reused_tokens"], 21)
        fields[14] = "22"
        with self.assertRaises(bench.BenchError):
            bench.parse_done(fields, 22, [19], 1, allow_reuse=True)

    def test_long_inputs(self):
        for family, case, size in (("synthetic", "ledger", 261888), ("mistral5", "prefill", 14852)):
            ids = bench.fixture(DATA, family, case)
            self.assertEqual(len(ids), size)
        self.assertEqual(list(bench.schedule("ledger"))[-1][2], 248)
        self.assertEqual([x[1] for x in bench.schedule("reopen")],
                         ["prefill", "prefill", "conv", "prefill"])

    def test_reference_mismatch_keeps_safe_json(self):
        result = self.cli("ok", "--suite", "match")
        self.assertEqual(result.returncode, 3, result.stderr)
        rows = json.loads(result.stdout)["runs"]
        self.assertEqual([r["prompt_tokens"] for r in rows], [39, 22, 97])
        self.assertFalse(any(r["matches_reference"] for r in rows))
        for value in ("private-marker", "T 65432", str(HERE), "1,213,312", '"ids"', '"prompt"'):
            self.assertNotIn(value, result.stdout + result.stderr)

    def test_fixture_debug_is_separate(self):
        result = self.cli("debug", "--suite", "fixture-debug")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertTrue(data["diagnostic_only"])
        rows = data["runs"]
        self.assertEqual([r["prompt_tokens"] for r in rows], [38, 39, 19, 22, 39, 38, 22, 19])
        self.assertTrue(all(r["distinct_tokens"] == 1 and "matches_reference" not in r for r in rows))

    def test_wrong_fixture_rejected_before_launch(self):
        with mock.patch.object(Path, "read_bytes", return_value=(DATA / "conv.ids").read_bytes()), \
                mock.patch.object(subprocess, "Popen") as launch:
            with self.assertRaisesRegex(bench.BenchError, "fixture mismatch"):
                bench.run(command("ok"), "greedy", DATA, 5)
            launch.assert_not_called()

    def test_invalid_engine_results(self):
        for mode in ("error", "eof", "count", "reuse", "bad-exit", "hang"):
            with self.subTest(mode=mode):
                result = self.cli(mode, "--timeout", "1" if mode == "hang" else "5")
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("private-marker", result.stderr)
                if mode == "hang":
                    self.assertIn("timeout", result.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mock"]:
        sys.exit(mock_engine(sys.argv[2]))
    unittest.main()

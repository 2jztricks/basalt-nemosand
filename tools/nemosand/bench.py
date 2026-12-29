"""Offline NemoSand fixture checks over Basalt's single-request pipe protocol."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time


BENCH = Path(__file__).resolve().parents[2] / "data" / "bench"
# Each fixture digest covers the file bytes with LF line endings.
FIXTURES = {
    ("synthetic", "ledger"): (261888, "7b9688286756cfe6a692c5c934635491d0dbce2ebda215fc467883e1fe098e3c"),
    ("mistral5", "conv"): (39, "caf39b5b4f96be6e8f42c55e97af6411da302e1fe06eea0ebf900adc2ffe1474"),
    ("mistral5", "prose"): (22, "c9926c398ea7a0f26a7ee12b992a5587060c4d619bdd81e7132df914fb6c572c"),
    ("mistral5", "struct"): (97, "99071eddbe985513d58f44bbd61b629fafcb44f51b4c004310375e8dd2701f42"),
    ("mistral5", "prefill"): (14852, "a72154b8f358b7f45c71622a89b0c4ffa40bbd3649c76f5bf461b00f0ed41988"),
    ("root", "conv"): (38, "d11820f93433545689cb29d964b924bb8dccae38ce3513ae07c8e33352705ca0"),
    ("root", "prose"): (19, "0677b11b48ba92d4aedcfa19fb1b4cb33c20fb560b8e72f0fcd4a7e8a410521f"),
}
# SHA-256 of json.dumps(ids) using the default separators.
GREEDY = {
    "ledger": (76, "00e0e38947dbede0196ca0718b9ae62fb194fb970b8335007d63261395f7d836"),
    "conv": (1698, "3eb47cbbb819ff9e2465db5d9817f0e0f8565799f3bc1a0786351206e44325da"),
    "prose": (1177, "863ad90cabcad40e73ec43ffe73e14c0f512586c3e960799a5155c5b08a9c9c2"),
    "struct": (7442, "7b340ad37d62aa8afd976fb3c4e55daa6dd132f7b6ae5556e5ff43ff73dc0fec"),
}


class BenchError(Exception):
    pass


def fixture(directory, family, case):
    count, expected = FIXTURES[family, case]
    folder = directory if family == "root" else directory / family
    if family == "synthetic":
        folder = Path(__file__).resolve().parent / "fixtures"
    data = (folder / (case + ".ids")).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise BenchError(f"fixture mismatch for {family} {case}")
    # The prefill fixture stores prefix, body, suffix on separate lines.
    # Keep one full body with no nonce for a controlled repeat.
    parts = data.strip().splitlines()
    if len(parts) != {"prefill": 3, "ledger": 1023}.get(case, 1):
        raise BenchError("unexpected fixture structure")
    ids = [int(value) for part in parts for value in part.split(b",")]
    if len(ids) != count or any(i < 0 or i >= 262144 for i in ids):
        raise BenchError("invalid fixture tokens")
    return ids


def schedule(suite):
    if suite == "ledger":
        yield from schedule("greedy")
        yield "synthetic", "ledger", 248, dict(temperature=0, seed=9126)
    elif suite == "reopen":
        for case in ("prefill", "prefill", "conv", "prefill"):
            yield "mistral5", case, 64 if case == "prefill" else 8192, dict(temperature=0, seed=9126)
    elif suite == "cache":
        for case in ("conv", "prose", "prose", "conv", "prefill", "prefill"):
            yield "mistral5", case, 64 if case == "prefill" else 8192, dict(temperature=0, seed=9126)
    elif suite == "fixture-debug":
        for seed, order in [(1, ("root", "mistral5")), (2, ("mistral5", "root"))]:
            for case in ("conv", "prose"):
                for family in order:
                    yield family, case, 1200, dict(temperature=0.6, top_p=0.95, top_k=20, seed=seed)
    else:
        cases = ("conv", "prose", "prose", "conv") if suite == "greedy" else ("conv", "prose", "struct")
        for case in cases:
            yield "mistral5", case, 8192, dict(temperature=0, seed=9126)


def messages(proc):
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "ERR":
            raise BenchError("engine reported an error")
        yield fields


def parse_done(fields, prompt_count, tokens, cap, allow_reuse=False):
    if len(fields) != 18:
        raise BenchError("expected the complete single-request DONE record")
    generated, prompt = map(int, fields[1:3])
    prompt_ms, decode_ms, read_ms = map(float, (fields[3], fields[4], fields[17]))
    finish = fields[5]
    accepted, offered, reused = map(int, fields[6:9])
    read, windows = int(fields[14]), int(fields[16])
    if not tokens or generated != len(tokens) or generated > cap:
        raise BenchError("generated token count mismatch")
    if prompt != prompt_count or not 0 <= reused <= prompt or read != prompt - reused:
        raise BenchError("prompt accounting mismatch")
    if reused and not allow_reuse:
        raise BenchError("expected a full prompt read without reuse")
    if finish != "stop" and not (finish == "length" and generated == cap):
        raise BenchError("unexpected finish reason or truncated reply")
    if not all(math.isfinite(x) and x >= 0 for x in (prompt_ms, decode_ms, read_ms)) or decode_ms == 0:
        raise BenchError("invalid timing")
    if not 0 <= accepted <= offered or windows <= 0:
        raise BenchError("invalid draft or window counts")
    return dict(prompt_tokens=prompt, read_tokens=read, reused_tokens=reused,
                prompt_ms=prompt_ms, read_ms=read_ms, decode_ms=decode_ms,
                generated=generated, finish=finish, accepted=accepted, offered=offered,
                windows=windows, decode_tokens_s=1000 * generated / decode_ms,
                ms_per_window=decode_ms / windows, windows_s=1000 * windows / decode_ms,
                token_sha256=hashlib.sha256(json.dumps(tokens).encode("ascii")).hexdigest())


def request(proc, ids, cap, params, allow_reuse=False):
    flags = " ".join(f"{key}={value}" for key, value in params.items())
    command = f"GEN {cap} {flags} " + ",".join(map(str, ids)) + "\n"
    tokens = []
    first_ms = None
    start = time.monotonic_ns()
    proc.stdin.write(command)
    proc.stdin.flush()
    for fields in messages(proc):
        if fields[0] == "T":
            if not tokens:
                first_ms = (time.monotonic_ns() - start) / 1e6
            if len(fields) != 2 or not 0 <= int(fields[1]) < 262144 or len(tokens) >= cap:
                raise BenchError("invalid token stream")
            tokens.append(int(fields[1]))
        elif fields[0] == "DONE":
            wall_ms = (time.monotonic_ns() - start) / 1e6
            row = parse_done(fields, len(ids), tokens, cap, allow_reuse)
            row.update(first_token_ms=first_ms, wall_ms=wall_ms)
            if params["temperature"]:
                row["distinct_tokens"] = len(set(tokens))
                if len(tokens) >= 4:
                    grams = set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
                    row["repeated_4gram_fraction"] = 1 - len(grams) / (len(tokens) - 3)
            return row
    raise BenchError("engine exited before DONE")


def session(proc, plan, prompts, allow_reuse=False):
    for fields in messages(proc):
        if fields[0] == "READY":
            break
    else:
        raise BenchError("engine exited before READY")
    request(proc, [1, 213, 312], 1, dict(temperature=0))
    rows = []
    for family, case, cap, params in plan:
        row = request(proc, prompts[family, case], cap, params, allow_reuse)
        row.update(family=family, case=case, cap=cap, sampling=params,
                   fixture_sha256=FIXTURES[family, case][1])
        if params["temperature"] == 0 and case in GREEDY:
            row["matches_reference"] = (row["finish"] == "stop" and
                                        (row["generated"], row["token_sha256"]) == GREEDY[case])
        rows.append(row)
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.stdin.close()
    for fields in messages(proc):
        if fields[0] in ("T", "DONE"):
            raise BenchError("unexpected trailing generation")
    if proc.wait() != 0:
        raise BenchError("engine exited unsuccessfully")
    return rows


def run(command, suite, directory, timeout):
    plan = list(schedule(suite))
    prompts = {key: fixture(directory, *key) for key in dict.fromkeys(p[:2] for p in plan)}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace") as proc:
        expired = threading.Event()

        def stop():
            expired.set()
            proc.kill()

        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            rows = session(proc, plan, prompts, allow_reuse=suite in ("cache", "reopen"))
        except (BenchError, OSError) as exc:
            if expired.is_set():
                raise BenchError("engine exceeded the session timeout") from exc
            raise
        finally:
            timer.cancel()
            timer.join()
            if proc.poll() is None:
                proc.kill()
    return dict(suite=suite, diagnostic_only=suite in ("fixture-debug", "cache", "reopen"), runs=rows)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s [options] -- ENGINE --serve [flags]")
    parser.add_argument("--suite", choices=["greedy", "ledger", "match", "fixture-debug", "cache", "reopen"], default="greedy")
    parser.add_argument("--fixtures", type=Path, default=BENCH, help="directory containing mistral5")
    parser.add_argument("--timeout", type=int, default=900, help="whole process timeout in seconds")
    parser.add_argument("--output", type=Path, help="write a new JSON file instead of stdout")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command or args.timeout <= 0:
        parser.error("supply a positive timeout and a local pipe engine command after --")
    try:
        if args.output and args.output.exists():
            raise BenchError("output file already exists")
        result = run(command, args.suite, args.fixtures, args.timeout)
        data = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                print(data, file=out)
        else:
            print(data)
    except BenchError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, ValueError, OverflowError):
        print("check fixture files, engine protocol, timeout and output destination", file=sys.stderr)
        return 1
    if any(row.get("matches_reference") is False for row in result["runs"]):
        print("greedy output differs from reference", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Run the controlled Nano + M4 profile with one local Basalt child and no network listener."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "assets.json").read_text())
SLOTS = (276, 276, 276, 216, 257, 152, 96, 73, 128, 20, 30, 39, 73, 22, 104,
         30, 87, 20, 114, 102, 70, 20, 20, 36, 20, 20, 58, 107, 187)
VARIABLES = {
    "NS_NANO": "unbound1", "NEMOSAND_DONOR_GGUF": "header",
    "NEMOSAND_ENGRAM_FILE": "donor", "NEMOSAND_TOKEN_MAP": "map",
    "NEMOSAND_GATE_BIN": "gate", "NEMOSAND_KV_BIN": "projection",
}
ARGS = ("--max-context", "262144", "--kv", "fp8", "--spec", "4",
        "--vram-reserve-mib", "512", "--ram-reserve-mib", "8192",
        "--pool-workers", "11", "--peer-reserve-mib", "1280",
        "--max-running", "1", "--gpu", "0,1", "--gpu-mode", "peer",
        "--prompt-cache", "0", "--conversation-cache-min-tokens", "8192",
        "--conversation-cache-mib", "0")


def options(profile):
    """Keep two GPUs and change only the requested resource or cache settings."""
    args = list(ARGS)

    def set_value(key, value):
        args[args.index("--" + key) + 1] = str(value)

    if profile == "defaults":
        return args[:args.index("--prompt-cache")]
    if profile in ("workers", "reserves", "cache", "large-cache"):
        set_value("pool-workers", 15)
    if profile in ("reserves", "cache", "large-cache"):
        set_value("vram-reserve-mib", 712)
        set_value("ram-reserve-mib", 4096)
    if profile == "large-cache":
        set_value("max-context", 1048576)
    if profile in ("cache", "large-cache", "cache-only"):
        set_value("prompt-cache", 9)
        set_value("conversation-cache-mib", 2560)
        set_value("conversation-cache-min-tokens", 0)
        args.extend(["--prompt-cache-root", "256", "--conversation-cache-slots", "10",
                     "--conversation-cache-min-free-mib", "6144", "--checkpoint-pool-mib", "304"])
    return args


def verify(root, full):
    files = {}
    for key, meta in FILES.items():
        path = root / meta["file"]
        if key == "adapter" and not path.exists():
            continue  # The extracted files are individually checked below.
        if path.stat().st_size != meta["size"]:
            raise ValueError(f"Unexpected size for {path.name}")
        if full or key in ("map", "gate", "projection", "metadata"):
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != meta["sha256"]:
                raise ValueError(f"Unexpected digest for {path.name}")
        files[key] = str(path)
    return files


def environment(files, helper):
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(("NS_", "NEMOSAND_")):
            del env[name]
    env.update({name: files[key] for name, key in VARIABLES.items()})
    env.update(NS_LIB=str(helper), NS_GRAIN="3", NS_PEER_PIPE="3", NS_MK_MASK="2",
               NS_DENSE="0", NS_LAYER_COUNTS=" ".join(map(str, SLOTS)),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="16")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="hash all model inputs and exit")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--helper", type=Path, help="trusted local ns.so")
    parser.add_argument("--profile", choices=["control", "workers", "reserves", "cache", "large-cache", "defaults", "cache-only"], default="control")
    parser.add_argument("--draft-log", type=Path)
    args = parser.parse_args()
    if not args.check and not (args.engine and args.helper):
        parser.error("--engine and --helper are required for inference")
    try:
        files = verify(args.assets.resolve(), args.check)
        if args.check:
            print("Verified", len(files), "assets")
            return
        engine = str(args.engine.resolve(strict=True))
        helper = args.helper.resolve(strict=True)
        cmd = [engine, "--serve", "--model", files["pack"], *options(args.profile)]
        if args.draft_log:
            if args.draft_log.exists():
                raise ValueError("use a new path for the draft log")
            cmd.extend(["--draft-log", str(args.draft_log.resolve())])
        os.execve(engine, cmd, environment(files, helper))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

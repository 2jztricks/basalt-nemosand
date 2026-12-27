"""Verify the opt-in and default source snapshots without evaluating existing #ifs."""
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def select(text, enabled):
    result = []
    region = False
    write = True
    level = 0
    for line in text.splitlines(keepends=True):
        if line == "#ifdef BASALT_NEMOSAND_M4\n":
            if region:
                raise ValueError("nested feature guard")
            write, region = enabled, True
            continue
        if line == "#endif  // BASALT_NEMOSAND_M4\n":
            if not region or level:
                raise ValueError("unbalanced conditional")
            write, region = True, False
            continue
        if region:
            if line.startswith("#if"):
                level += 1
            if line.startswith("#endif"):
                level -= 1
            if level == 0 and line == "#else\n":
                write = not write
                continue
        if write:
            result.append(line)
    if region:
        raise ValueError("unclosed feature guard")
    return "".join(result)


class Snapshots(unittest.TestCase):
    def test_sources(self):
        manifest = json.loads((HERE / "engine-sources.json").read_text())
        self.assertEqual(len(manifest), 19)
        for name, hashes in manifest.items():
            source = (HERE.parents[1] / name).read_text(encoding="utf-8")
            for mode in ("stock", "m4"):
                with self.subTest(path=name, mode=mode):
                    text = select(source, mode == "m4")
                    self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), hashes[mode])


if __name__ == "__main__":
    unittest.main()

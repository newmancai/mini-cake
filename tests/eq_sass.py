"""Compare full instruction encodings, including controls. Never use symbol names as keys."""

from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import os
import socket
from concurrent.futures import ThreadPoolExecutor

TOOLS = {
    "nvcc": "1b32c567e18698a94d78f18e571d7a213cfb461a7422505120e88748d5150136",
    "ptxas": "21fec077bceb3265135cf10aa98937000bd0d01141401c094a15c5916ca9d911",
    "cuobjdump": "903c5e1324669c1222b13ede0fc7226f48f7db355669f2912f0236031c56e1bf",
    "g++": "1353e9bdd29a7295c7226bf6c63abccce056d8cac31f112e5cdbecc3f28c2769",
}
WORD = r"/\* 0x([0-9a-fA-F]{16}) \*/"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def versions():
    result = {k: sha(Path(shutil.which(k)).read_bytes()) for k in TOOLS}
    if result != TOOLS:
        raise ValueError("equivalence requires a new toolchain audit")
    return result


def parse(sass):
    # Match the historical module-wide hash, then isolate each device function.
    total = re.findall(WORD, sass)
    sections = {}
    count = 0
    for section in re.split(r"Function\s*:\s*", sass)[1:]:
        name = section.splitlines()[0].strip()
        encoded = re.findall(WORD, section)
        offsets = [int(v, 16) for v in re.findall(r"/\*([0-9a-fA-F]{4,})\*/", section)]
        assert name not in sections and encoded and len(encoded) == len(offsets) * 2
        assert offsets == list(range(0, len(offsets) * 16, 16))
        count += len(encoded)
        sections[name] = dict(
            instructions=len(offsets), sha=sha(bytes.fromhex("".join(encoded)))
        )
    assert count == len(total) and count > 0
    return dict(module=sha("".join(total).encode()), functions=sections)


def dump(path):
    return parse(
        subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    )


def active(info, row):
    names = list(row["kernels"])
    assert len(names) == 1 and info["module"] == row["stats"]["sass_sha256"]
    return info["functions"][names[0]]["sha"]


def historical(root):
    node = os.environ.get("MC_RUN","runA")
    out = dict(node=node, tools=versions(), stages={})
    for stage in ("fit", "all"):
        data = json.loads((root / "results/p0" / (stage + ".json")).read_bytes())
        rows = data["rows"]

        def one(k):
            r = rows[k]
            path = root / ".cache/minicake" / ("p0-" + stage) / r["key"]
            assert (
                sha((path / "kernel.so").read_bytes())
                == json.loads((path / "metadata.json").read_bytes())["checksum"]
            )
            info = dump(path / "kernel.so")
            return k, dict(active=active(info, r), module=info["module"], key=r["key"])

        with ThreadPoolExecutor(4) as tp:
            out["stages"][stage] = dict(tp.map(one, rows))
    return out


if __name__ == "__main__":
    import sys

    node = os.environ.get("MC_RUN","runA")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../mc-p0-1221a-" + node)
    output = historical(root)
    stages = output["stages"]
    for tag in ("module", "active"):
        a, b = [{r[tag] for r in s.values()} for s in stages.values()]
        print(node, tag, len(a), len(b), len(a & b))
    d = Path("results/eq")
    d.mkdir(parents=True, exist_ok=True)
    with (d / "history.json").open("x") as f:
        json.dump(output, f, indent=1)

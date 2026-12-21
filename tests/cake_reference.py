"""Verify the public FlashLib comparison program before importing it."""
import hashlib
import importlib.util
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "fixtures/cake124.json").read_text())
NAME = "benchmarks/flash_kmeans_triton_h200.py"
REF = ROOT / ".cache/reference/flash_kmeans_triton_h200.py"


def check(raw):
    if hashlib.sha256(raw).hexdigest() != SPEC["upstream"][NAME]:
        raise RuntimeError("FlashLib baseline differs from pinned SHA-256")


def fetch():
    if not REF.exists():
        url = "https://raw.githubusercontent.com/FlashML-org/flashlib/" + SPEC["flashlib"] + "/cake_exports/kmeans/" + NAME
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        check(data)
        REF.parent.mkdir(parents=True, exist_ok=True)
        with REF.open("xb") as f:
            f.write(data)
    check(REF.read_bytes())


def baseline():
    check(REF.read_bytes())
    spec = importlib.util.spec_from_file_location("flash_kmeans_triton_h200", REF)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.euclid_assign_triton_h200


if __name__ == "__main__":
    fetch()
    print("reference ready", SPEC["upstream"][NAME])

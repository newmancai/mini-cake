"""Build the lock from calibration only. No access to the measured holdout."""

from pathlib import Path
import json
import argparse
from minicake_evolve import p0
from minicake_evolve.equivalence import scope_id
from minicake_evolve.eq_design import training
from minicake_evolve.eq_rank import freeze
from .eq_sass import sha

ROOT = Path("evidence/eq1")
NODES = ("runA", "runB")


def load(n, tag):
    return json.loads((ROOT / n / (tag + ".json")).read_bytes())


def reproduce():
    times = []
    hashes = {}
    for n in NODES:
        r = load(n, "fit")
        assert (
            r["node"].split(".")[0] == n and r["stage"] == "fit" and r["builds"] == 20
        )
        assert r["manifest"] == sha((ROOT / "eq-inputs.json").read_bytes())
        assert r["scope"] == scope_id() and (r["sm"], r["device"]) == p0.DEVICE
        assert list(r["rows"]) == list(training())
        assert len({v["active_sass"] for v in r["rows"].values()}) == 20
        hashes[n] = p0.digest(r)
        times.append({k: v["us"]["cold"] for k, v in r["rows"].items()})
    return dict(freeze(times), fit_runs=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    q = parser.parse_args()
    lock = reproduce()
    f = ROOT / "lock.json"
    if q.write:
        with f.open("x", encoding="utf8", newline="\n") as out:
            json.dump(lock, out, indent=1, allow_nan=False)
    assert json.loads(f.read_bytes()) == lock
    print("frozen", p0.digest(lock), sha(f.read_bytes()))
    print("top", lock["order"][:5], "plain", lock["raw"][:5])
    for group, fold in lock["folds"].items():
        print(group, fold["order"][:5])

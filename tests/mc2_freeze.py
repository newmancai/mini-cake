"""Freeze prices and all candidate lists using only EQ1 fit and MC1 probes."""

from pathlib import Path
import json
import argparse
from minicake_evolve import coverage as mc, p0
from .mc_freeze import read as prior
from .eq_sass import sha
from .eq_freeze import NODES, load as old

ROOT = Path("evidence/mc2")


def read(n, stage):
    return json.loads((ROOT / n / (stage + ".json")).read_bytes())


def reproduce():
    new = {n: read(n, "probe") for n in NODES}
    previous = {n: old(n, "fit") for n in NODES}
    for n, run in new.items():
        assert run["manifest"] == sha((ROOT / "mc2-inputs.json").read_bytes())
        assert (run["sm"], run["device"]) == p0.DEVICE
        assert (
            run["node"].split(".")[0] == n
            and run["stage"] == "probe"
            and run["builds"] == 12
        )
        assert len({r["active_sass"] for r in run["rows"].values()}) == 12
        assert run["scope"] == previous[n]["scope"]
    plans = {}
    for group in mc.MODES:
        available = list(mc.probes(group))
        for case, indices in mc.CASES.items():
            samples = []
            for n in NODES:
                times = {
                    k: previous[n]["rows"][k]["us"]["cold"]
                    for k in mc.mc.support(group)
                }
                src = prior(n, "probe") if case == "legacy" else new[n]
                times.update(
                    {available[i]: src["rows"][available[i]]["us"] for i in indices}
                )
                samples.append(times)
            plans[group + "-" + case] = mc.plan(group, case, samples, diagnostic=True)
    return dict(
        version="mc2",
        descriptor=mc.descriptor(),
        plans=plans,
        legacy={n: p0.digest(prior(n, "probe")) for n in NODES},
        historical={n: p0.digest(s) for n, s in previous.items()},
        probes={n: p0.digest(s) for n, s in new.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    lock = reproduce()
    path = ROOT / "lock.json"
    if p.parse_args().write:
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(lock, f, indent=1, allow_nan=False)
    assert lock == json.loads(path.read_bytes())
    print(p0.digest(lock), sha(path.read_bytes()))
    for tag, model in lock["plans"].items():
        print(tag, model["coverage"]["status"], model["order"][0])

"""Install-only test. Launch the deployed API and the previous default on identical data."""

import random
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import minicake
from minicake import Cache
from minicake.runtime import Session
from minicake_evolve import p0
from minicake_evolve.pricing import rank, choose
from minicake_evolve.runtime import CalibratedAssign
from minicake_host.kmeans import KMeansAssign
from .p0_run import (
    OUT,
    save,
    read,
    preflight,
    monitor,
    sample,
    oracle,
    Activity,
    check_one,
    launch,
)


class HitOnly(Cache):
    def build(self, m):
        art = super().build(m)
        assert art.hit
        return art


def smoke(state):
    checkpoint = read("all")
    saved = read("committed")
    cache = HitOnly(track="p0-all")
    session = Session(cache=cache, limit=p0.LIMIT)
    api = CalibratedAssign(session, max_workspace=p0.LIMIT)
    previous = KMeansAssign(session, max_workspace=p0.LIMIT)
    selected = saved["top"]
    old = previous.plan(p0.SHAPE, "live")
    assert old.code == "cp/1"
    routes = {}
    for mode in p0.MODES:
        plan = api.plan(p0.SHAPE, mode)
        order = rank(p0.SHAPE, *p0.DEVICE, mode=mode)
        predicted = choose(p0.SHAPE, *p0.DEVICE, mode=mode)
        assert predicted.code == order[0].code and len(order) == 40
        assert plan == choose(p0.SHAPE, *p0.DEVICE, mode=mode, measured=True)
        assert plan.code == selected and plan.reason == "p0-short-cold"
        routes[mode] = dict(
            predicted=predicted.code, deployed=plan.code, reason=plan.reason
        )
    linked = {}
    entries = {e.code: e.program for e in order}
    for k in dict.fromkeys(
        [selected, old.code, "group1/1", "group2/1", predicted.code]
    ):
        art = session.engine(entries[k]).artifact
        assert art.hit and art.key == checkpoint["rows"][k]["key"]
        linked[k] = art.key
    timer = Activity()
    rng = random.Random(70535)
    rows = {
        k: dict(kernels={}, calls={}, checks={}, wall_ns=[])
        for k in [
            "api",
            "default",
            "prepared",
            "graph",
            "group1/1",
            "group2/1",
            "predicted",
        ]
    }
    begin = perf_counter()
    orders = []
    for i, kind in enumerate(("integer", "gaussian")):
        inputs = sample(p0.SHAPE, 70535 + i, integer=i == 0)
        x, c, _, sq, y = inputs
        truth = oracle(x, c)
        fn = api.prepare(x, c, sq, y)
        g = torch.cuda.CUDAGraph()
        fns = {
            "api": lambda: api(x, c, c_sq=sq, out=y),
            "default": lambda: previous(x, c, c_sq=sq, out=y),
            "prepared": fn,
            "graph": g.replay,
            "predicted": session.prepare(predicted.program, x, c, sq, y),
        }
        for code in ("group1/1", "group2/1"):
            fns[code] = api.fixed_prepare(x, c, sq, y, code)
        with timer:
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                fn()
            for code in rows:
                check_one(timer, fns[code], inputs, truth, rows[code], kind)
            assert api.current(x.device, p0.SHAPE) == selected
            assert previous.current(x.device, p0.SHAPE) == old.code
            if i:
                for _ in range(4):
                    for k in ["api", "default"]:
                        launch(timer, fns[k], rows[k], "warm")
                for _ in range(32):
                    pair = rng.sample(["api", "default"], 2)
                    for seq in [pair, pair[::-1]]:
                        orders.append(seq)
                        for k in seq:
                            rows[k]["wall_ns"].append(
                                launch(timer, fns[k], rows[k], "live")
                            )
    for rec in rows.values():
        rec["launches"] = sum(rec["kernels"].values())
        if rec["wall_ns"]:
            rec["us"] = {"live": median(rec["wall_ns"]) / 1000}
    state.update(
        seconds=perf_counter() - begin,
        end=monitor(),
        stage="smoke",
        routes=routes,
        cache_hits=linked,
        builds=0,
        rows=rows,
        launches=sum(r["launches"] for r in rows.values()),
        order=orders,
        version=version("minicake-h200"),
        cupti=timer.version,
    )
    save("smoke", state)
    print(
        "PASS",
        state["version"],
        routes["live"],
        state["launches"],
        rows["api"]["us"],
        rows["default"]["us"],
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    assert __debug__ and not (OUT / "smoke.json").exists()
    assert Path(minicake.__file__).resolve().is_relative_to(Path("installed").resolve())
    state = preflight()
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        smoke(state)

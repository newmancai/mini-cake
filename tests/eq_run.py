"""Fresh-cache, staged H200 comparison. The frozen lock is the only input to search."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import torch
from minicake import Cache, verify
from minicake.compiler.cache import identity
from minicake.runtime import Session
from minicake.runtime.portfolio import FixedLaunch, inputs
from minicake_evolve import p0
from minicake_evolve.eq_design import training, test_pool
from minicake_evolve.equivalence import tool_scope, scope_id, independent
from minicake_evolve.eq_rank import rank, BUDGET
from .eq_sass import dump, active, sha
from .p0_run import (
    preflight,
    sample,
    oracle,
    monitor,
    Activity,
    check_one,
    cold,
    launch,
    NODE,
)

OUT = Path("results/eq")
SEARCH = ("top", "raw", "plain", "unique")
ANCHOR = "p0-deploy"


def read(key):
    return json.loads((OUT / (key + ".json")).read_bytes())


def save(key, obj):
    with (OUT / (key + ".json")).open("x") as f:
        json.dump(obj, f, indent=1, allow_nan=False)


def programs(stage, scope):
    if stage == "fit":
        return training(), None
    plan = read("lock")
    assert plan["scope"] == scope and plan["budget"] == BUDGET
    assert plan["fit_runs"][NODE] == p0.digest(read("fit"))
    pool = test_pool()
    assert independent(training(), pool, scope) == (5, 6, 20, 48)
    use = stage in ("unique", "top")
    keys, _, rep = rank(pool, plan["main"], scope if use else None)
    assert keys == plan["order" if use else "raw"]
    if use:
        assert rep == plan["reps"]
    if stage in ("top", "plain"):
        keys = keys[:BUDGET]
    result = {k: pool[k] for k in keys}
    if stage == "confirm":
        done = {s: read(s) for s in SEARCH}
        assert all(d["lock"] == p0.digest(plan) for d in done.values())
        choices = {s: d["winner"] for s, d in done.items()}
        save("picks", dict(choices=choices, lock=p0.digest(plan)))
        result[ANCHOR] = next(p for p in p0.pool() if p0.analyze(p).code == "cp-va/1")
    return result, p0.digest(plan)


def compile_all(pool, cache, replay):
    def compile_one(k):
        a = cache.compile(pool[k], limit=p0.LIMIT)
        assert a.hit == (replay and k != ANCHOR), (k, a.hit)
        return k, dict(
            source=a.module.digest,
            key=a.key,
            hit=a.hit,
            stats=a.stats,
            nvcc=a.build_s,
            sass=a.sass_s,
            build=a.seconds,
            calls={},
            kernels={},
            checks={},
            evictions=0,
        )

    identity()
    with ThreadPoolExecutor(4) as tp:
        return dict(tp.map(compile_one, pool))


def bind_all(xdata, pool, session, rows):
    x, c, _, sq, out = xdata
    key, ptr = inputs(x, c, sq, out)
    fns, live = {}, {}
    for k, p in pool.items():
        plan = verify(p, limit=p0.LIMIT)
        assert plan["workspace"] == 0 and plan["launches"] == 1 and p.shape == key[1]
        e = session.engine(p)
        assert e.artifact.hit and e.artifact.key == rows[k]["key"]
        fns[k] = session.prepare(p, x, c, sq, out)
        if plan["kind"] == "assign":
            fn = e.fn
            assert fn(*ptr, *p.shape, None, -1, 1) == 0
        else:
            assert plan["kind"] == "tma_assign"
            fn = e.f
        fixed = FixedLaunch(key, 1, 0, fn, None, plan["kind"] == "tma_assign")
        live[k] = lambda f=fixed: f(x, c, c_sq=sq, out=out)
    return fns, live


def measure(timer, data, labels, pairs, rows, replay, rng):
    keys = list(rows)
    graphs = {}
    blocked = []
    with timer:
        for k, r in rows.items():
            for i, tag in enumerate(("integer", "gaussian")):
                check_one(timer, pairs[i][0][k], data[i], labels[i], r, tag)
            fn = pairs[1][0][k]
            check_one(timer, pairs[1][1][k], data[1], labels[1], r, "live_check")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                fn()
            graphs[k] = g
            check_one(timer, g.replay, data[1], labels[1], r, "graph_check")
            for _ in range(3):
                launch(timer, fn, r, "warm")
        print("correct", len(rows), flush=True)
        for j in range(128 if replay else 9):
            order = (
                blocked[-1][::-1] if replay and j % 2 else rng.sample(keys, len(keys))
            )
            blocked.append(order)
            for k in order:
                cold(timer, pairs[1][0][k], rows[k])
        if not replay:
            for j in range(9):
                for k in rng.sample(keys, len(keys)):
                    launch(timer, graphs[k].replay, rows[k], "graph")
                    t = launch(timer, pairs[1][1][k], rows[k], "live")
                    rows[k].setdefault("wall_ns", []).append(t)
    return blocked


def execute(stage, state):
    replay = stage == "confirm"
    cache = Cache(track="eq1-" + ("raw" if replay else stage))
    if not replay and cache.root.exists():
        raise FileExistsError(cache.root)
    session = Session(cache=cache, limit=p0.LIMIT, capacity=128)
    seed = 172001 if stage == "fit" else 172301 if replay else 172101
    rng = random.Random(seed + int(NODE[-1]))
    timer = Activity()
    data = [sample(p0.SHAPE, seed + i, integer=i == 0) for i in range(2)]
    labels = [oracle(a[0], a[1]) for a in data]
    torch.cuda.synchronize()
    begin = perf_counter()
    scope = tool_scope()
    assert scope == scope_id(), "compiler scope differs"
    state["scope_s"] = perf_counter() - begin
    pool, lock = programs(stage, scope)
    state["plan_s"] = perf_counter() - begin
    print("plan", stage, len(pool), flush=True)
    t = perf_counter()
    rows = compile_all(pool, cache, replay)
    state["compile_wall_s"] = perf_counter() - t
    print("compiled", stage, len(rows), round(state["compile_wall_s"], 3), flush=True)
    pairs = [bind_all(a, pool, session, rows) for a in data]
    order = measure(timer, data, labels, pairs, rows, replay, rng)
    state.update(
        seconds=perf_counter() - begin,
        end=monitor(),
        stage=stage,
        scope=scope,
        lock=lock,
        seed=seed,
        rows=rows,
        cupti=timer.version,
        eviction_bytes=timer.buffer.numel(),
        order=order,
    )
    for k, r in rows.items():
        r["launches"] = sum(map(len, r["calls"].values()))
        assert len(r["kernels"]) == 1 and sum(r["kernels"].values()) == r[
            "launches"
        ] == (135 if replay else 34)
        r["us"] = {
            m: median(r["calls"][m]) / 1000
            for m in ("cold", "graph")
            if m in r["calls"]
        }
        if not replay:
            r["us"]["live"] = median(r["wall_ns"]) / 1000
    state.update(
        builds=sum(not r["hit"] for r in rows.values()),
        launches=sum(r["launches"] for r in rows.values()),
        evictions=sum(r["evictions"] for r in rows.values()),
        winner=min(
            (k for k in rows if k != ANCHOR), key=lambda k: rows[k]["us"]["cold"]
        ),
    )
    # This extra pass is a measurement audit, never part of the pre-compile ranking.
    t = perf_counter()

    def capture(k):
        r = rows[k]
        info = dump(cache.root / r["key"] / "kernel.so")
        r["active_sass"] = active(info, r)
        r["function"] = next(iter(r["kernels"]))
        r["instructions"] = info["functions"][r["function"]]["instructions"]

    with ThreadPoolExecutor(4) as tp:
        list(tp.map(capture, rows))
    state["audit_s"] = perf_counter() - t
    save(stage, state)
    print(
        "PASS",
        stage,
        state["builds"],
        state["launches"],
        round(state["seconds"], 3),
        flush=True,
    )


def run(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    assert __debug__ and not (OUT / (stage + ".json")).exists()
    for p, h in json.loads(Path("eq-inputs.json").read_bytes()).items():
        assert sha(Path(p).read_bytes()) == h, p
    state = preflight()
    state["manifest"] = sha(Path("eq-inputs.json").read_bytes())
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(stage, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", *SEARCH, "confirm"))
    run(parser.parse_args().stage)

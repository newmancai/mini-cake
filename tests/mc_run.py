"""MC1 H200 experiment. Probe and freeze before testing. No online ranking changes."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from statistics import median
from random import Random
from pathlib import Path
import argparse
import json

import torch
from minicake import Cache
from minicake.runtime import Session
from minicake_evolve import calibrate as mc, p0
from minicake_evolve.equivalence import tool_scope, scope_id
from .eq_run import (
    NODE,
    ANCHOR,
    preflight,
    monitor,
    sample,
    oracle,
    Activity,
    measure,
    compile_all,
    bind_all,
    cold,
    launch,
    check_one,
)
from .eq_sass import dump, active, sha

OUT = Path("results/mc1")


def save(name, r):
    with (OUT / (name + ".json")).open("x") as f:
        json.dump(r, f, indent=1, allow_nan=False)


def load(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def collect(pool, data, labels, timer, tag, seed):
    cache = Cache(track="mc1-" + tag)
    if cache.root.exists():
        raise FileExistsError(cache.root)
    session = Session(cache=cache, limit=p0.LIMIT, capacity=64)
    start = perf_counter()
    rows = compile_all(pool, cache, False)
    built = perf_counter() - start
    calls = [bind_all(inp, pool, session, rows) for inp in data]
    order = measure(
        timer, data, labels, calls, rows, False, Random(seed + int(NODE[-1]))
    )
    elapsed = perf_counter() - start
    for k, r in rows.items():
        r["us"] = median(r["calls"]["cold"]) / 1000
        assert len(r["kernels"]) == 1 and sum(r["kernels"].values()) == 34
    winner = min(rows, key=lambda k: rows[k]["us"])

    def check(k):
        r = rows[k]
        r["active_sass"] = active(dump(cache.root / r["key"] / "kernel.so"), r)

    t = perf_counter()
    if tag in ("probe", "all"):
        with ThreadPoolExecutor(4) as tp:
            list(tp.map(check, rows))
    result = dict(
        rows=rows,
        order=order,
        winner=winner,
        compile_s=built,
        seconds=elapsed,
        audit_s=perf_counter() - t,
        builds=len(rows),
        launches=34 * len(rows),
        evictions=9 * len(rows),
    )
    print("completed", tag, len(rows), round(elapsed, 3), flush=True)
    return result


def confirmation(state, hold, timer, data, labels, seed):
    prior = load("search")
    assert prior["lock"] == state["lock"]
    save("committed", dict(lock=state["lock"], choices=prior["choices"]))
    hold[ANCHOR] = next(p for p in p0.pool() if p0.analyze(p).code == "cp-va/1")
    cache = Cache(track="mc1-all")
    session = Session(cache=cache, limit=p0.LIMIT, capacity=64)
    t = perf_counter()
    rows = compile_all(hold, cache, True)
    ref = prior["races"]["all"]["rows"]
    for k in ref:
        assert rows[k]["key"] == ref[k]["key"] and rows[k]["stats"] == ref[k]["stats"]
    calls = [bind_all(inp, hold, session, rows) for inp in data]
    rng = Random(seed + int(NODE[-1]))
    order = []
    with timer:
        for k, r in rows.items():
            for j, mode in enumerate(("integer", "gaussian")):
                check_one(timer, calls[j][0][k], data[j], labels[j], r, mode)
            for _ in range(3):
                launch(timer, calls[1][0][k], r, "warm")
        for i in range(256):
            seq = order[-1][::-1] if i % 2 else rng.sample(list(hold), len(hold))
            order.append(seq)
            for k in seq:
                cold(timer, calls[1][0][k], rows[k])
    for r in rows.values():
        assert sum(r["kernels"].values()) == 261
        r["us"] = median(r["calls"]["cold"]) / 1000
    state.update(
        rows=rows,
        order=order,
        builds=1,
        seconds=perf_counter() - t,
        launches=len(hold) * 261,
        evictions=len(hold) * 256,
    )


def run(stage, state):
    scope = tool_scope()
    assert scope == scope_id()
    seed = dict(probe=207001, search=207201, confirm=207301)[stage]
    timer = Activity()
    data = [sample(p0.SHAPE, seed + i, integer=i == 0) for i in range(2)]
    labels = [oracle(a[0], a[1]) for a in data]
    torch.cuda.synchronize()
    state.update(
        stage=stage,
        seed=seed,
        scope=scope,
        cupti=timer.version,
        eviction_bytes=timer.buffer.numel(),
    )
    if stage == "probe":
        pool = {k: p for g in mc.MODES for k, p in mc.probes(g).items()}
        state.update(collect(pool, data, labels, timer, "probe", seed))
    else:
        lock = load("lock")
        assert lock["descriptor"] == mc.descriptor() and lock["probes"][
            NODE
        ] == p0.digest(load("probe"))
        state.update(lock=p0.digest(lock))
        hold = mc.target()
        if stage == "confirm":
            confirmation(state, hold, timer, data, labels, seed)
        else:
            names = [g + "-" + t for g in mc.MODES for t in mc.CASES] + ["all"]
            if NODE == "runB":
                names.reverse()
            races = {}
            for tag in names:
                if tag == "all":
                    pool = hold
                else:
                    frozen = lock["plans"][tag]
                    prices = {
                        k: mc.predict(frozen["model"], hold[k]) for k in frozen["order"]
                    }
                    assert (
                        sorted(prices, key=lambda k: (prices[k], k)) == frozen["order"]
                    )
                    pool = {k: hold[k] for k in frozen["order"][: mc.TOP]}
                races[tag] = collect(pool, data, labels, timer, tag, seed)
            full = races["all"]["rows"]
            picks = {tag: r["winner"] for tag, r in races.items() if tag != "all"}
            for g in mc.MODES:
                subset = [k for k, p in hold.items() if mc.facts(p)[0] == g]
                picks[g + "-all"] = min(subset, key=lambda k: full[k]["us"])
            for r in races.values():
                for k, v in r["rows"].items():
                    assert v["key"] == full[k]["key"] and v["stats"] == full[k]["stats"]
            state.update(races=races, choices=picks)
            for field in ("builds", "launches", "evictions", "seconds", "audit_s"):
                state[field] = sum(r[field] for r in races.values())
    state.update(end=monitor())
    save(stage, state)
    print("PASS", stage, state["builds"], state["launches"], round(state["seconds"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("probe", "search", "confirm"))
    arg = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    assert __debug__ and not (OUT / (arg + ".json")).exists()
    src = Path("mc-inputs.json").read_bytes()
    for k, v in json.loads(src).items():
        assert sha(Path(k).read_bytes()) == v, k
    state = preflight()
    state["manifest"] = sha(src)
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(arg, state)

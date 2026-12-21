"""Post-primary validation. Reuse the frozen six rankings, never refit or reselect P0."""

from random import Random
from statistics import median
from time import perf_counter
import json
from pathlib import Path

import torch
from minicake import Cache
from minicake.runtime import Session
from minicake_evolve import p0
from minicake_evolve.equivalence import scope_id, tool_scope
from minicake_evolve.eq_design import test_pool
from minicake_evolve.eq_rank import MODES, BUDGET
from .eq_run import (
    read,
    save,
    preflight,
    monitor,
    OUT,
    ANCHOR,
    compile_all,
    bind_all,
    measure,
    Activity,
    check_one,
    cold,
    launch,
    sample,
    oracle,
    sha,
    NODE,
)


def groups(lock):
    result = {}
    for group in MODES:
        order = lock["folds"][group]["order"]
        control = [k for k in lock["order"] if k in order]
        assert len(order) == len(control) == 16
        result[group + "-without"] = order[:BUDGET]
        result[group + "-with"] = control[:BUDGET]
    return result


def data_for(seed):
    data = [sample(p0.SHAPE, seed + i, integer=i == 0) for i in range(2)]
    labels = [oracle(a[0], a[1]) for a in data]
    torch.cuda.synchronize()
    return data, labels


def run(state):
    timer = Activity()
    lock = read("lock")
    assert lock["scope"] == tool_scope() == scope_id()
    initial = read("picks")
    assert initial["lock"] == p0.digest(lock)
    plans = groups(lock)
    if NODE == "runB":
        plans = dict(reversed(list(plans.items())))
    full = test_pool()
    data, labels = data_for(175101)
    results = {}
    choices = {}
    for tag, names in plans.items():
        cache = Cache(track="eq-x-" + tag)
        assert not cache.root.exists()
        session = Session(cache=cache, limit=p0.LIMIT)
        start = perf_counter()
        pool = {k: full[k] for k in names}
        rows = compile_all(pool, cache, False)
        pairs = [bind_all(a, pool, session, rows) for a in data]
        order = measure(
            timer, data, labels, pairs, rows, False, Random(175101 + int(NODE[-1]))
        )
        for r in rows.values():
            assert (
                sum(r["kernels"].values()) == sum(map(len, r["calls"].values())) == 34
            )
        winner = min(names, key=lambda k: median(rows[k]["calls"]["cold"]))
        choices[tag] = winner
        results[tag] = dict(
            rows=rows, order=order, winner=winner, seconds=perf_counter() - start
        )
        print(tag, winner, flush=True)
    save("supp_picks", dict(choices=choices, lock=initial["lock"]))
    # New inputs after sealing six winners. Use the exact original cached artifacts.
    ref = read("confirm")["rows"]
    for record in results.values():
        for k, r in record["rows"].items():
            for field in ("key", "source", "stats"):
                assert r[field] == ref[k][field]
    data, labels = data_for(175301)
    full[ANCHOR] = next(p for p in p0.pool() if p0.analyze(p).code == "cp-va/1")
    names = list(
        dict.fromkeys(
            [
                *lock["order"],
                *initial["choices"].values(),
                read("confirm")["winner"],
                ANCHOR,
            ]
        )
    )
    target = {k: full[k] for k in names}
    session = Session(cache=Cache(track="eq1-raw"), limit=p0.LIMIT, capacity=128)
    rows = {
        k: dict(key=ref[k]["key"], calls={}, kernels={}, checks={}, evictions=0)
        for k in names
    }
    rng = Random(175301 + int(NODE[-1]))
    order = []
    start = perf_counter()
    pairs = [bind_all(a, target, session, rows) for a in data]
    with timer:
        for k, r in rows.items():
            for i, tag in enumerate(("integer", "gaussian")):
                check_one(timer, pairs[i][0][k], data[i], labels[i], r, tag)
            for _ in range(3):
                launch(timer, pairs[1][0][k], r, "warm")
        for j in range(256):
            seq = order[-1][::-1] if j % 2 else rng.sample(names, len(names))
            order.append(seq)
            for k in seq:
                cold(timer, pairs[1][0][k], rows[k])
    for v in rows.values():
        assert sum(v["kernels"].values()) == 261
    state.update(
        seconds=perf_counter() - start,
        end=monitor(),
        stage="supp",
        lock=initial["lock"],
        file=sha(Path(__file__).read_bytes()),
        cupti=timer.version,
        order=order,
        rows=rows,
        groups=results,
        builds=30,
        launches=30 * 34 + len(names) * 261,
        evictions=30 * 9 + len(names) * 256,
    )
    save("supp", state)
    print("PASS", state["builds"], state["launches"], flush=True)


if __name__ == "__main__":
    assert __debug__ and not (OUT / "supp_picks.json").exists()
    for f, h in json.loads(Path("eq-inputs.json").read_bytes()).items():
        assert sha(Path(f).read_bytes()) == h
    state = preflight()
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(state)

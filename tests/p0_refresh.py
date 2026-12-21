"""Additional precision check. No update to the fitted model or committed choices."""

import random
from statistics import median
from time import perf_counter

import torch
from minicake import Cache
from minicake.runtime import Session
from minicake_evolve import p0
from minicake_evolve.portfolio import Portfolio
from .p0_run import (
    OUT,
    NODE,
    read,
    save,
    prepare,
    operations,
    check_one,
    cold,
    launch,
    Activity,
    preflight,
    sample,
    oracle,
    monitor,
)

BLOCKS = 256
SEED = 514229


def run(state):
    frozen = read("frozen")
    validation = read("committed")
    assert validation["lock"] == p0.digest(frozen)
    # Same competitors on both devices, taken in frozen rank order.
    codes = frozen["order"]["cold"][:4]
    assert {validation["top"], validation["all"], "cp/1"} <= set(codes)
    pool = {p0.analyze(p).code: p for p in p0.pool()}
    programs = {code: pool[code] for code in codes}
    cache = Cache(track="p0-all")
    api = Portfolio(Session(cache=cache, limit=p0.LIMIT), max_workspace=p0.LIMIT)
    timer = Activity()
    args = sample(p0.SHAPE, SEED)
    truth = oracle(args[0], args[1])
    rec, order = {}, []
    rng = random.Random(SEED + int(NODE[-1]))
    torch.cuda.synchronize()
    start = perf_counter()
    prepare("confirm", programs, api, cache, rec)
    fns, _ = operations(api, programs, args, {})
    with timer:
        for k in codes:
            check_one(timer, fns[k], args, truth, rec[k], "gaussian")
        for _ in range(32):
            for k in codes:
                launch(timer, fns[k], rec[k], "warm")
        for _ in range(BLOCKS):
            perm = rng.sample(codes, len(codes))
            for seq in [perm, perm[::-1]]:
                order.append(seq)
                for k in seq:
                    cold(timer, fns[k], rec[k])
    state.update(
        seconds=perf_counter() - start,
        end=monitor(),
        stage="refresh",
        seed=SEED,
        order=order,
        lock=validation["lock"],
        committed=validation,
        rows=rec,
        cupti=timer.version,
        eviction_bytes=timer.buffer.numel(),
    )
    for r in rec.values():
        r["us"] = {"cold": median(r["calls"]["cold"]) / 1000}
        r["launches"] = sum(map(len, r["calls"].values()))
        assert r["launches"] == sum(r["kernels"].values()) == 1 + 32 + 2 * BLOCKS
    state.update(
        builds=sum(not r["hit"] for r in rec.values()),
        launches=sum(r["launches"] for r in rec.values()),
        evictions=sum(r["evictions"] for r in rec.values()),
    )
    assert state["builds"] == 0
    save("refresh", state)
    print("PASS", state["launches"], {k: v["us"] for k, v in rec.items()})


if __name__ == "__main__":
    assert __debug__ and not (OUT / "refresh.json").exists()
    state = preflight()
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(state)

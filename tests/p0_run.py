"""Fresh build and CUPTI study. Run from the unified project root."""

import argparse
import json
import random
import os
import socket
from statistics import median
from pathlib import Path
from time import perf_counter, perf_counter_ns

import torch
from minicake import Cache, verify
from minicake.runtime import Session
from minicake_evolve.portfolio import Portfolio
from minicake_evolve import p0
from .cake_common import sample, oracle, compare, monitor, preflight
from .cake_span import Activity, ok
from .cases import cases, ANCHORS

OUT = Path("results/p0")
NODE = os.environ.get("MC_RUN","runA")


def save(tag, obj):
    with (OUT / (tag + ".json")).open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=1)


def read(tag):
    return json.loads((OUT / (tag + ".json")).read_text())


def clean(t):
    torch.cuda.synchronize()
    n = t.lib.mc_read(t.records, len(t.records))
    if n < 0:
        ok(n)
    return [
        (bytes(r.name).decode(errors="replace"), r.end - r.start) for r in t.records[:n]
    ]


def launch(t, fn, rec, stage):
    clean(t)
    start = perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    wall = perf_counter_ns() - start
    rows = clean(t)
    if len(rows) != 1:
        raise RuntimeError((stage, rows[:5], len(rows)))
    rec["calls"].setdefault(stage, []).append(rows[0][1])
    rec["kernels"][rows[0][0]] = rec["kernels"].get(rows[0][0], 0) + 1
    return wall


def cold(t, fn, rec):
    clean(t)
    t.flush_l2()
    torch.cuda.synchronize()
    fn()
    rows = clean(t)
    if len(rows) != 2 or "mc_evict_l2" not in rows[0][0] or "mc_evict_l2" in rows[1][0]:
        raise RuntimeError(("cold", rows))
    rec["evictions"] += 1
    rec["calls"].setdefault("cold", []).append(rows[1][1])
    name = rows[1][0]
    rec["kernels"][name] = rec["kernels"].get(name, 0) + 1


def program_set(stage):
    if stage == "fit":
        return {p0.analyze(p).code: p for p in p0.pool(True)}, None
    lock = read("frozen")
    model = lock["model"]
    order = {m: [a.code for _, a, _ in p0.rank(model, m)] for m in p0.MODES}
    assert order == lock["order"] and p0.digest(model) == lock["model_sha"]
    pool = {p0.analyze(p).code: p for p in p0.pool()}
    ordered = order["cold"]
    if stage == "top":
        ordered = ordered[: p0.TOP]
    if stage == "confirm":
        top, full = read("top"), read("all")
        assert top["lock"] == full["lock"] == p0.digest(lock)
        save(
            "committed",
            dict(top=top["winner"], all=full["winner"], lock=p0.digest(lock)),
        )
    return {code: pool[code] for code in ordered}, p0.digest(lock)


def prepare(stage, programs, api, cache, rec):
    for code, p in programs.items():
        engine = api.session.engine(p)
        art = engine.artifact
        assert art.hit == (stage == "confirm")
        info = verify(p, limit=p0.LIMIT)
        assert info["launches"] == 1 and info["workspace"] == 0
        rec[code] = dict(
            source=art.module.digest,
            key=art.key,
            hit=art.hit,
            nvcc=art.build_s,
            sass=art.sass_s,
            build=art.seconds,
            stats=art.stats,
            calls={},
            checks={},
            kernels={},
            evictions=0,
        )
        if stage == "confirm":
            ref = read("all")["rows"][code]
            assert ref["key"] == art.key and ref["stats"] == art.stats
        print("build", code, int(art.hit), round(art.seconds, 2), flush=True)


def check_one(t, fn, args, expected, rec, kind):
    x, c, xs, sq, y = args
    y.fill_(-1)
    launch(t, fn, rec, kind)
    rec["checks"][kind] = compare(x, c, y, expected, integer=kind == "integer")


def operations(api, programs, args, extra):
    x, c, xs, sq, y = args
    fns = {}
    live = {}
    for code, p in programs.items():
        fn = api.session.prepare(p, x, c, sq, y)
        fns[code] = fn
        fixed = api.fixed(x, c, sq, y, code)
        live[code] = lambda fixed=fixed: fixed(x, c, c_sq=sq, out=y)
    for code, p in extra.items():
        fns[code] = api.session.prepare(p, x, c, sq, y)
    return fns, live


def run(stage):
    OUT.mkdir(exist_ok=True, parents=True)
    assert __debug__ and not (OUT / (stage + ".json")).exists()
    state = preflight()
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(stage, state)


def execute(stage, state):
    torch.set_num_threads(3)
    rng = random.Random(634125 if NODE == "runA" else 492003)
    early = stage != "confirm"
    seed = {"fit": 728911, "top": 883301, "all": 883301, "confirm": 944773}[stage]
    cache = Cache(track="p0-" + ("all" if not early else stage))
    if early and cache.root.exists():
        raise FileExistsError(cache.root)
    session = Session(cache=cache, limit=p0.LIMIT, capacity=96)
    api = Portfolio(session, max_workspace=p0.LIMIT)
    timer = Activity()
    data = [sample(p0.SHAPE, seed + i, integer=(i == 0)) for i in range(2)]
    labels = [oracle(a[0], a[1]) for a in data]
    torch.cuda.synchronize()
    rec = {}
    state.update(
        cupti=timer.version,
        eviction_bytes=timer.buffer.numel(),
        seed=seed,
        stage=stage,
        rows=rec,
    )
    start = perf_counter()
    programs, lock = program_set(stage)
    state["rank_s"] = perf_counter() - start
    state["lock"] = lock
    prepare(stage, programs, api, cache, rec)
    extra = {}
    if not early:
        from .cake_reference import baseline

        triton = baseline()
        extra = {k: cases()[k] for k in ANCHORS}
        for k, p in extra.items():
            a = session.engine(p).artifact
            rec[k] = dict(
                source=a.module.digest,
                key=a.key,
                hit=a.hit,
                nvcc=a.build_s,
                sass=a.sass_s,
                build=a.seconds,
                stats=a.stats,
                calls={},
                checks={},
                kernels={},
                evictions=0,
            )
        rec["triton"] = dict(calls={}, checks={}, kernels={}, evictions=0)
    pairs = []
    for idx, inputs in enumerate(data):
        fns, live = operations(api, programs, inputs, extra)
        if not early:

            def ref(args=inputs):
                x, c, xs, sq, y = args
                return triton(x, c, xs, sq, out=y)

            fns["triton"] = ref
        pairs.append((fns, live))
    keys = list(rec)
    blocked = []
    count = 9 if early else 32
    graphs = {}
    with timer:
        for code in keys:
            for idx, kind in enumerate(("integer", "gaussian")):
                check_one(
                    timer, pairs[idx][0][code], data[idx], labels[idx], rec[code], kind
                )
            fn = pairs[1][0][code]
            if code in programs:
                check_one(
                    timer,
                    pairs[1][1][code],
                    data[1],
                    labels[1],
                    rec[code],
                    "live_check",
                )
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                    fn()
                graphs[code] = g
                check_one(timer, g.replay, data[1], labels[1], rec[code], "graph_check")
            for _ in range(3):
                launch(timer, fn, rec[code], "warm")
        print("correctness", len(keys), flush=True)
        # Paired forward / reverse orders in confirmation. Interleave the whole pool.
        for j in range(count):
            if not early and j % 2:
                seq = blocked[-1][::-1]
            else:
                seq = keys.copy()
                rng.shuffle(seq)
            blocked.append(seq)
            for code in seq:
                cold(timer, pairs[1][0][code], rec[code])
        for j in range(9 if early else 16):
            seq = list(programs)
            rng.shuffle(seq)
            for code in seq:
                launch(timer, graphs[code].replay, rec[code], "graph")
                duration = launch(timer, pairs[1][1][code], rec[code], "live")
                rec[code].setdefault("wall_ns", []).append(duration)
    state.update(seconds=perf_counter() - start, end=monitor(), order=blocked)
    for code, r in rec.items():
        r["us"] = {
            m: median(r["calls"][m]) / 1000
            for m in ("cold", "graph")
            if m in r["calls"]
        }
        if code in programs:
            r["us"]["live"] = median(r["wall_ns"]) / 1000
        r["launches"] = sum(map(len, r["calls"].values()))
        assert sum(r["kernels"].values()) == r["launches"]
    state["winner"] = min(programs, key=lambda k: rec[k]["us"]["cold"])
    state["nvcc"] = sum(r.get("nvcc", 0) for r in rec.values())
    state["sass"] = sum(r.get("sass", 0) for r in rec.values())
    state["builds"] = sum(not r.get("hit", True) for r in rec.values())
    state["launches"] = sum(r["launches"] for r in rec.values())
    state["evictions"] = sum(r["evictions"] for r in rec.values())
    save(stage, state)
    print(
        "PASS",
        stage,
        state["winner"],
        state["builds"],
        state["launches"],
        round(state["seconds"], 3),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "top", "all", "confirm"])
    opt = ap.parse_args()
    run(opt.stage)

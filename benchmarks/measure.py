"""Measurement paths for dynamic calls, replay, plan-cache misses and device spans."""

import ctypes
import hashlib
import random
from statistics import median
from time import perf_counter_ns

import torch

from examples.device_plan import bind_device
from .common import (
    FixedAssign,
    candidates,
    check_live,
    compare,
    data,
    graph_trial,
    keys_for,
    oracle,
    repeats,
    sample,
    timing,
)


def warm_case(q, r, index, old, new, base, seed, rng):
    keys = keys_for(q)
    batches = data(q, seed)
    truth = [oracle(x, c) for x, c, _, _ in batches]
    device = batches[0][0].device
    fixed = FixedAssign
    live = [fixed(new, new.fixed(*batches[0], code)) for code in keys]
    actors = [old, base, new]
    for a in actors:
        a.plan(q, "live")
    order = [0, 1, 2] if index % 2 == 0 else [2, 1, 0]
    ns = [0] * 3
    for j in order:
        t = perf_counter_ns()
        decision = actors[j].plan(q, "live")
        ns[j] = perf_counter_ns() - t
        assert decision.code == r["live"][("old", "refit", "new")[j]]
    live += actors
    check_live(live, batches, truth)
    for name, a in zip(("old", "refit", "new"), actors):
        choice = r["live"][name]
        assert a.current(device, q) == choice
        plan = a._plans[(device, q)][1]
        fixed_plan = live[keys.index(choice)].plan
        assert (plan.key, plan.parts, plan.need, plan.tma) == (
            fixed_plan.key,
            fixed_plan.parts,
            fixed_plan.need,
            fixed_plan.tma,
        )
        ptr = lambda fn: ctypes.cast(fn, ctypes.c_void_p).value
        assert ptr(plan.fn) == ptr(fixed_plan.fn)
    real = timing(live, batches, 24, 10, rng)
    # The predictions above must also bind the documented, checked device entry point.
    for name, a in zip(("old", "refit", "new"), actors):
        fn = a.prepare(*batches[0])
        assert a.plan(q).code == r["graph"][name]
        batches[0][-1].fill_(-1)
        assert torch.equal(fn(), truth[0])
    ops = [new.fixed_prepare(*batches[0], code) for code in keys]
    g = graph_trial(ops, batches[0], truth[0], 2 * repeats(q), 16, rng)
    return dict(q=q, seed=seed, keys=keys, live=real, graph=g, plan_ns=ns, labels=q[0] * q[1] * 2)


def first_case(q, idx, p, acts, rng):
    seed = 64710000 + idx * 2
    batches = data(q, seed)
    truth = [oracle(x, c) for x, c, _, _ in batches]
    key = (batches[0][0].device, q)
    check_live(acts, batches, truth)
    expected = [p["live"][k] for k in ("old", "new")]
    assert [a.current(*key) for a in acts] == expected
    # Pre-warm code loading, tensor descriptors, stream scratch and clocks outside timing.
    for _ in range(3):
        for a in acts:
            for x, c, sq, y in batches:
                a(x, c, c_sq=sq, out=y)
    torch.cuda.synchronize()
    trials = {}
    for repeat in (1, 32):
        us = [[], []]
        order = []
        for j in range(3):
            o = rng.sample([0, 1], 2)
            for ids in (o, o[::-1]):
                order.append(ids)
                for i in ids:
                    a = acts[i]
                    a._plans.pop(key)
                    assert key not in a._plans
                    batches[(repeat - 1) % 2][-1].fill_(-1)
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    for it in range(repeat):
                        x, c, sq, y = batches[it % 2]
                        a(x, c, c_sq=sq, out=y)
                    torch.cuda.synchronize()
                    us[i].append((perf_counter_ns() - start) / 1000 / repeat)
                    assert a.current(*key) == expected[i]
                    assert torch.equal(y, truth[(repeat - 1) % 2])
        trials[str(repeat)] = dict(repeat=repeat, us=us, order=order)
    return dict(q=q, keys=expected, seed=seed, trials=trials)


def screen_case(api, q, i, pool, scores):
    width = len(scores) if pool == "all" else min(3, len(candidates(q)))
    keys = [s.code for s in scores[:width]]
    seed = 39453010 + i
    x, c, _, sq, y = sample(q, seed, integer=True)
    truth = oracle(x, c)
    ops = [api.fixed_prepare(x, c, sq, y, code) for code in keys]
    rep = repeats(q)
    measured = graph_trial(ops, (x, c, sq, y), truth, rep, 6, random.Random(seed))
    winner = min(range(len(keys)), key=lambda j: median(measured["us"][j]))
    calls = 1 + 9 * rep
    return dict(
        q=q,
        seed=seed,
        keys=keys,
        chosen=keys[winner],
        calls=calls * len(keys),
        launches=calls * sum(1 + int(not k.endswith("/1")) for k in keys),
        **measured,
    )


def public_wall(fns, order):
    # Alternating batches, ten public dispatches per measured batch. No profiling.
    for fn in fns:
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    raw = [[], []]
    for _ in range(8):
        for seq in [order, order[::-1]]:
            for j in seq:
                t = perf_counter_ns()
                for _ in range(10):
                    fns[j]()
                torch.cuda.synchronize()
                raw[j].append(perf_counter_ns() - t)
    return [dict(batch_ns=r, count=10) for r in raw]


def public_case(case, pred, ref, api, timer):
    q = tuple(case["q"])
    x, c, xs, sq, a = sample(q, case["seed"])
    b = torch.empty_like(a)
    truth = oracle(x, c)

    def ref_pre():
        return ref(x, c, xs, sq, out=a)[0]

    def fast_pre():
        return api(x, c, c_sq=sq, out=b)

    def ref_refresh():
        return ref(x, c, xs, (c.float() ** 2).sum(-1).contiguous(), out=a)[0]

    def fast_refresh():
        return api(x, c, out=b)

    def ref_raw():
        sx = (x.float() ** 2).sum(-1).contiguous()
        sc = (c.float() ** 2).sum(-1).contiguous()
        return ref(x, c, sx, sc, out=torch.empty((q[0], q[1]), device=x.device, dtype=torch.int32))[
            0
        ]

    def fast_raw():
        # Charge the same two Torch expressions in the raw benchmark.
        _sx = (x.float() ** 2).sum(-1).contiguous()
        sc = (c.float() ** 2).sum(-1).contiguous()
        return api(x, c, c_sq=sc, out=torch.empty((q[0], q[1]), device=x.device, dtype=torch.int32))

    order = [1, 0]
    if hashlib.sha256(case["name"].encode()).digest()[0] & 1:
        order.reverse()
    actual = api.compute_norms(c)
    expected = c.double().square().sum(-1)
    norm_rel = float(((actual.double() - expected).abs() / expected.clamp_min(1.0)).max().item())
    assert norm_rel <= 1e-5, (q, norm_rel)
    row = dict(
        name=case["name"],
        seed=case["seed"],
        q=q,
        code=pred["live"],
        order=order,
        norm_rel=norm_rel,
        checks={},
    )
    for lane, fns in (
        ("assign", (ref_pre, fast_pre)),
        ("raw", (ref_raw, fast_raw)),
        ("refresh", (ref_refresh, fast_refresh)),
    ):
        a.fill_(-1)
        b.fill_(-1)
        row["checks"][lane] = [compare(x, c, fn(), truth) for fn in fns]
        assert api.current(x.device, q) == pred["live"]
        if timer is None:
            costs = public_wall(fns, order)
        else:
            costs = [None, None]
            for j in order:
                expected = None
                if lane == "assign" or (lane == "refresh" and j == 1):
                    expected = (
                        1 + int(j == 1 and not pred["live"].endswith("/1")) + int(lane == "refresh")
                    )
                costs[j] = timer.measure(fns[j], kernels=expected)
        row[lane] = dict(reference=costs[0], candidate=costs[1])
    return row


def direct(x, c, y, truth):
    diff = []
    where = torch.where(y != truth)
    for b, j in zip(*[t.tolist() for t in where]):
        dist = (x[b, j].cpu().double() - c[b].cpu().double()).square().sum(-1)
        i = int(y[b, j])
        best = int(dist.argmin())
        assert int(truth[b, j]) == best and 0 <= i < c.size(1)
        value = float(dist[i])
        reference = float(dist[best])
        loss = (value - reference) / max(1.0, reference)
        assert 0 <= loss <= 1e-5
        diff.append([b, j, i, best, value, reference, loss])
    return diff


def device_case(group, i, r, seed, api, ref, fixed, timer, flip):
    q = tuple(r["q"])
    ix, ic, _, isq, iy = sample(q, seed, integer=True)
    exact = oracle(ix, ic)
    plan = bind_device(api, ix, ic, isq, iy)
    assert (plan.mode, plan.code, plan.shape) == (r["mode"], r["device"], q)
    for fn in [plan, api]:
        iy.fill_(-1)
        assert torch.equal(fn(ix, ic, c_sq=isq, out=iy), exact)
    assert api.current(ix.device, q) == r["live"]
    x, c, xs, sq, y = sample(q, seed)
    truth = oracle(x, c)
    # Verify the plan can rebind disjoint addresses before measuring it.
    y.fill_(-1)
    check = compare(x, c, plan(x, c, c_sq=sq, out=y), truth)
    t = perf_counter_ns()
    dev = bind_device(api, x, c, sq, y)
    setup = perf_counter_ns() - t
    assert (dev.mode, dev.code) == (r["mode"], r["device"])

    def forced(code):
        op = fixed(api, api.fixed(x, c, sq, y, code))
        return lambda: op(x, c, c_sq=sq, out=y)

    names = ["ref", "device"]
    codes = [r["ref"], r["device"]]
    calls = [
        forced(r["ref"]) if r["mode"] == "cold" else lambda: api(x, c, c_sq=sq, out=y),
        lambda: dev(x, c, c_sq=sq, out=y),
    ]
    for k in keys_for(q):
        names.append(k)
        codes.append(k)
        calls.append(forced(k))
    row = dict(group=group, idx=i, q=q, seed=seed, setup_ns=setup, checks={}, cpu={})

    def triton():
        return ref(x, c, xs, sq, out=y)[0]

    if ref is not None:
        from triton.runtime.errors import OutOfResources

        try:
            triton()
        except OutOfResources as exc:
            row["failure"] = dict(error=type(exc).__name__, message=str(exc)[:340])
        else:
            names.append("triton")
            codes.append("triton/1")
            calls.append(triton)
    for k, op in zip(names, calls):
        y.fill_(-1)
        z = op()
        row["checks"][k] = compare(x, c, z, truth)
        if k in ("device", "ref", "triton"):
            row["cpu"][k] = direct(x, c, z, truth)
    assert check == row["checks"]["device"]
    order = random.Random(seed + 7).sample(range(len(names)), len(names))
    if flip:
        order.reverse()
    samples = [None] * len(names)
    for j in order:
        samples[j] = timer.measure(calls[j], kernels=1 + int(not codes[j].endswith("/1")))
    row.update(names=names, keys=codes, order=order, times=samples)
    return row

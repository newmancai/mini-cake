"""A small pre-lowering transfer model for the P0 Assign shape."""

from math import exp, log
from statistics import mean
from minicake import verify
from minicake.errors import require
from . import p0
from .eq_design import training, test_pool
from .equivalence import partition, scope_id, independent, supported

TERMS = (
    "tensor_map",
    "four_warp_copy",
    "single_slot",
    "third_slot",
    "shared_32KiB",
    "pre_drain_copy",
    "separate_commits",
    "predicated",
    "reverse_shuffle",
    "select_tie",
)
RIDGE = 0.5
BUDGET = 5
MODES = ("regular", "split", "bulk")


def features(p):
    plan = verify(p, limit=p0.LIMIT)
    s = p.schedule
    require(
        p.shape == p0.SHAPE
        and p.parts == 1
        and s in supported()
        and p.boundary == p0.assign.Boundary(),
        "UNCALIBRATED",
        "features",
        "outside bounded experiment",
        "unsupported",
    )
    g = s.loop
    warps = next(len(r.warps) for r in g.roles if r.name == "centroids")
    depth = next(r.stages for r in g.regions if r.name == "C")
    ops = [o.kind for o in g.body]
    bulk = g.transfer == "tma3d"
    group = "bulk" if bulk else "split" if warps == 4 else "regular"
    pos = ops.index("tma.load" if bulk else "cp.async")
    x = [
        bulk,
        warps == 4,
        depth == 1,
        depth == 3,
        plan["smem_bytes"] / 32768,
        pos < ops.index("wgmma.wait"),
        sum(o.kind == "cp.commit" for o in g.prologue) > 1,
        s.scores.minimum == "predicated",
        s.scores.shuffle == (2, 1),
        s.scores.tie == "select",
    ]
    return group, tuple(map(float, x))


def fit(times, omit=None):
    train = training()
    assert len(times) == 2 and all(set(t) == set(train) for t in times)
    points = []
    for k, p in train.items():
        family, x = features(p)
        if family == omit:
            continue
        points.append((x, mean(log(t[k]) for t in times)))
    n = len(TERMS)
    center = [mean(v) for v in zip(*(x for x, _ in points))]
    y0 = mean(y for _, y in points)
    a = [[RIDGE if i == j else 0.0 for j in range(n)] for i in range(n)]
    b = [0.0] * n
    for x, y in points:
        dx = [v - u for v, u in zip(x, center)]
        for i in range(n):
            b[i] += dx[i] * (y - y0)
            for j in range(n):
                a[i][j] += dx[i] * dx[j]
    return dict(
        n=len(points), omit=omit, center=center, intercept=y0, beta=p0.solve(a, b)
    )


def estimate(p, model):
    _, x = features(p)
    return exp(
        model["intercept"]
        + sum((v - c) * w for v, c, w in zip(x, model["center"], model["beta"]))
    )


def rank(programs, model, scope=None):
    reps = partition(programs, scope)
    values = {k: estimate(p, model) for k, p in programs.items() if reps[k] == k}
    return sorted(values, key=lambda k: (values[k], k)), values, reps


def freeze(times):
    hold = test_pool()
    scope = scope_id()
    split = independent(training(), hold, scope)
    main = fit(times)
    order, pred, reps = rank(hold, main, scope)
    assert split == (5, 6, 20, 48) and len(order) == 48 and len(reps) == 96
    # Stable raw ordering with variants grouped only by their independently computed price.
    raw, values, _ = rank(hold, main, None)
    assert len(raw) == 96 and all(values[k] == pred[reps[k]] for k in raw)
    folds = {}
    for group in MODES:
        other = fit(times, omit=group)
        unseen = {k: p for k, p in hold.items() if features(p)[0] == group}
        ranked, prices, _ = rank(unseen, other, scope)
        assert len(ranked) == 16
        folds[group] = dict(model=other, order=ranked, us=prices)
    return dict(
        schema="eq1",
        scope=scope,
        fit_sha=p0.digest(times),
        main=main,
        terms=list(TERMS),
        ridge=RIDGE,
        raw=raw,
        order=order,
        prediction=pred,
        reps=reps,
        folds=folds,
        budget=BUDGET,
    )

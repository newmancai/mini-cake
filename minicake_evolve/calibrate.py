"""Bounded calibration and coverage diagnostics for the EQ1 H200 Assign model."""

from dataclasses import replace, asdict
from functools import lru_cache
from math import exp, log, isfinite
from statistics import mean

from minicake import verify
from minicake.core.schedules import Op
from minicake.errors import require
from minicake.ops.assign import bind, Binding, Boundary
from minicake.ops.assign.structures import specialize
from . import p0, eq_rank
from .eq_design import loops, TEST, training
from .equivalence import structure

MODES = eq_rank.MODES
CASES = {"zero": (), "low": (0,), "high": (1,), "two": (0, 1), "four": (0, 1, 2, 3)}
PAIRS = {
    "regular": ("all_single", "cp"),
    "split": ("group1", "group2"),
    "bulk": ("tma2", "tma3"),
}
MASKS = (0, 1, 4, 5, 8, 9, 12, 13)
TOP = 5


def probes(group):
    lo, hi = PAIRS[group]
    return {
        f"{group}-probe-{i}": bind(specialize(loops()[family], bits), p0.SHAPE)
        for i, (family, bits) in enumerate(((lo, 0), (hi, 0), (lo, 13), (hi, 13)))
    }


def target():
    out = {}
    for name in TEST:
        s = loops()[name]
        load = Op("dot", "load.norms", ("sq",))
        g = replace(s.loop, body=(load,) + s.loop.body)
        fresh = replace(s, loop=g, scores=replace(s.scores, norm="early"))
        for bits in MASKS:
            out[f"{name}-norm-{bits:x}"] = bind(specialize(fresh, bits), p0.SHAPE)
    return out


@lru_cache(1)
def fresh_domain():
    return frozenset(target().values())


def facts(p):
    require(type(p) is Binding, "TYPE", "calibrate", "Assign binding required")
    plan = verify(p, limit=p0.LIMIT)
    require(
        p.shape == p0.SHAPE and p.parts == 1 and p.boundary == Boundary(),
        "UNCALIBRATED",
        "binding",
        "paper shape only",
        "unsupported",
    )
    # The EQ1 feature set omits placement of the independent norms load.
    # Project only to reuse that extractor. Execution always uses the checked original.
    view = p
    if p.schedule.scores.norm == "early":
        require(
            p in fresh_domain(),
            "UNCALIBRATED",
            "loop",
            "unsupported early load",
            "unsupported",
        )
        s = p.schedule
        view = replace(
            p,
            schedule=replace(
                s,
                loop=replace(s.loop, body=s.loop.body[1:]),
                scores=replace(s.scores, norm="inline"),
            ),
        )
        base = verify(view, limit=p0.LIMIT)
        require(
            all(
                plan[k] == base[k]
                for k in ("smem_bytes", "launches", "workspace", "grid")
            ),
            "PROJECTION",
            "resources",
            "feature mismatch",
        )
    group, x = eq_rank.features(view)
    depth = next(v.stages for v in p.schedule.loop.regions if v.name == "C")
    return group, depth, x


def support(group):
    return {k: p for k, p in training().items() if facts(p)[0] != group}


def coverage(domain, cal):
    needed = {(m, d) for m, d, _ in map(facts, domain.values())}
    present = {(m, d) for m, d, _ in map(facts, cal.values())}
    want = needed - present
    return dict(
        status="uncovered" if want else "covered",
        missing=[list(w) for w in sorted(want)],
        requested=[list(w) for w in sorted(needed)],
        new_loops=len(
            {structure(p) for p in domain.values()}
            - {structure(p) for p in cal.values()}
        ),
    )


def fit(cal, times):
    require(
        bool(cal) and len(times) == 2 and all(set(t) == set(cal) for t in times),
        "MODEL",
        "calibration",
        "exactly the specified programs on both cards",
    )
    rows = []
    for k, p in cal.items():
        t = [sample[k] for sample in times]
        require(all(isfinite(v) and v > 0 for v in t), "MODEL", k, "bad timing")
        rows.append((facts(p)[2], mean(map(log, t))))
    n = len(eq_rank.TERMS)
    center = [mean(v) for v in zip(*(x for x, _ in rows))]
    y0 = mean(y for _, y in rows)
    a = [[eq_rank.RIDGE if i == j else 0.0 for j in range(n)] for i in range(n)]
    b = [0.0] * n
    for x, y in rows:
        dx = [v - u for v, u in zip(x, center)]
        for i in range(n):
            b[i] += dx[i] * (y - y0)
            for j in range(n):
                a[i][j] += dx[i] * dx[j]
    return dict(center=center, intercept=y0, beta=p0.solve(a, b), n=len(rows))


def predict(model, p):
    x = facts(p)[2]
    return exp(
        model["intercept"]
        + sum((v - c) * w for v, c, w in zip(x, model["center"], model["beta"]))
    )


def plan(group, case, times, *, diagnostic=False):
    """Refuse unrepresented transport/depth combinations outside the explicit ablation."""
    require(
        group in MODES and case in CASES, "SPLIT", "budget", "unknown calibration split"
    )
    domain = {k: p for k, p in target().items() if facts(p)[0] == group}
    cal = support(group)
    cal.update(
        {k: p for i, (k, p) in enumerate(probes(group).items()) if i in CASES[case]}
    )
    cov = coverage(domain, cal)
    require(
        not cov["missing"] or diagnostic is True,
        "UNCALIBRATED",
        "coverage",
        str(cov["missing"]),
        "unsupported",
    )
    require(
        not (
            {structure(p) for p in domain.values()}
            & {structure(p) for p in cal.values()}
        ),
        "LEAK",
        "calibration",
        "overlap in physical loops",
    )
    model = fit(cal, times)
    prices = {k: predict(model, p) for k, p in domain.items()}
    order = sorted(prices, key=lambda k: (prices[k], k))
    return dict(
        train=list(cal),
        samples=p0.digest(times),
        coverage=cov,
        model=model,
        prices=prices,
        order=order,
    )


def descriptor():
    all_programs = {**training(), **target()}
    for g in MODES:
        all_programs.update(probes(g))
    return p0.digest({k: asdict(p) for k, p in all_programs.items()})

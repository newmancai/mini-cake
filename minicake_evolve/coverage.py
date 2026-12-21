"""MC2: matched probes and a new physical holdout, isolated from the MC1 audit."""

from dataclasses import replace, asdict
from functools import lru_cache
from math import exp
from minicake import verify
from minicake.core.schedules import Op
from minicake.errors import require
from . import calibrate as mc, p0
from .equivalence import structure

MODES = mc.MODES
CASES = {**mc.CASES, "legacy": (0, 1), "diverse": ()}
TOP = mc.TOP


def early(p):
    s = p.schedule
    g = s.loop
    require(s.scores.norm == "inline", "NORMS", "probe", "expected inline loads")
    load = Op("dot", "load.norms", ("sq",))
    out = replace(
        p,
        schedule=replace(
            s,
            loop=replace(g, body=(load,) + g.body),
            scores=replace(s.scores, norm="early"),
        ),
    )
    verify(out, limit=p0.LIMIT)
    return out


def probes(group):
    return {k: early(p) for k, p in mc.probes(group).items()}


@lru_cache(1)
def layout_pairs():
    out = {}
    for key, p in mc.target().items():
        g = p.schedule.loop
        if g.transfer == "tma3d":
            warps = {"points": (2,), "centroids": (3,)}
            g = replace(
                g,
                roles=tuple(
                    replace(r, warps=warps[r.name]) if r.name in warps else r
                    for r in g.roles
                ),
            )
        else:
            prologue = mc.loops()[
                "cp" if key.startswith("split") else "group1"
            ].loop.prologue
            g = replace(g, prologue=prologue)
        schedule = replace(
            p.schedule, loop=g, scores=replace(p.schedule.scores, initial="K")
        )
        q = replace(p, schedule=schedule)
        verify(q, limit=p0.LIMIT)
        out[key.replace("-norm-", "-mc2-")] = (q, p)
    return out


def target():
    return {k: q for k, (q, _) in layout_pairs().items()}


@lru_cache(1)
def parents():
    out = {q: p for q, p in layout_pairs().values()}
    for group in MODES:
        old = mc.probes(group)
        out.update({p: old[k] for k, p in probes(group).items()})
    return out


def facts(p):
    plan = verify(p, limit=p0.LIMIT)
    parent = parents().get(p, p)
    group, depth, features = mc.facts(parent)
    require(
        plan["smem_bytes"] == verify(parent, limit=p0.LIMIT)["smem_bytes"],
        "MODEL",
        "smem",
        "structural mismatch",
    )
    x = list(features)
    x[mc.eq_rank.TERMS.index("separate_commits")] = float(
        sum(o.kind == "cp.commit" for o in p.schedule.loop.prologue) > 1
    )
    return group, depth, tuple(x)


def coverage(domain, cal):
    def observed(p):
        group, depth, _ = facts(p)
        return group, depth, p.schedule.scores.norm

    needed = set(map(observed, domain.values()))
    have = set(map(observed, cal.values()))
    return dict(
        status="uncovered" if needed - have else "covered",
        missing=[list(t) for t in sorted(needed - have)],
        requested=[list(t) for t in sorted(needed)],
    )


def predict(model, p):
    x = facts(p)[2]
    return exp(
        model["intercept"]
        + sum((v - c) * w for v, c, w in zip(x, model["center"], model["beta"]))
    )


def plan(group, case, times, *, diagnostic=False):
    require(group in MODES and case in CASES, "SPLIT", "case", "invalid")
    domain = {k: p for k, p in target().items() if facts(p)[0] == group}
    cal = mc.support(group)
    bank = mc.probes(group) if case == "legacy" else probes(group)
    cal.update({k: p for i, (k, p) in enumerate(bank.items()) if i in CASES[case]})
    cov = coverage(domain, cal)
    require(
        not cov["missing"] or diagnostic is True or case == "diverse",
        "UNCALIBRATED",
        "mechanism, slots, norms",
        str(cov["missing"]),
        "unsupported",
    )
    require(
        not set(map(structure, domain.values())).intersection(
            map(structure, cal.values())
        ),
        "LEAK",
        "calibration",
        "shared physical loop",
    )
    # Only features are projected. Probe timings always belong to the indicated version.
    inputs = {k: parents().get(p, p) for k, p in cal.items()}
    require(
        all(facts(cal[k]) == mc.facts(v) for k, v in inputs.items()),
        "MODEL",
        "features",
        "projection drift",
    )
    model = mc.fit(inputs, times)
    prices = {k: predict(model, p) for k, p in domain.items()}
    order = sorted(prices, key=lambda k: (prices[k], k))
    if case == "diverse":
        first = facts(domain[order[0]])[1]
        a = [k for k in order if facts(domain[k])[1] == first]
        b = [k for k in order if facts(domain[k])[1] != first]
        head = [a[0], b[0], a[1], b[1], a[2]]
        order = head + [k for k in order if k not in head]
    return dict(
        train=list(cal),
        samples=p0.digest(times),
        coverage=cov,
        model=model,
        prices=prices,
        order=order,
    )


def descriptor():
    all_programs = {**mc.training(), **target()}
    for g in MODES:
        all_programs.update(probes(g))
    return p0.digest({k: asdict(p) for k, p in all_programs.items()})

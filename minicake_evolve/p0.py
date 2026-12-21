"""Generation-time P0 pricing. No Torch, compilation, SASS or device calls here."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from statistics import mean
import json
import math

from minicake import Finding, verify
from minicake.errors import require
from minicake.ops import assign
from minicake.ops.assign.structures import FAMILIES, designs, key, template, specialize

SHAPE = (32, 65536, 1024, 128)
DEVICE = (132, "NVIDIA H200")
LIMIT = 4 << 20
MODES = ("cold", "graph", "live")
TERMS = ("predicated", "zero_rw", "reverse_shuffle", "select_tie")
RIDGE = 1.0
TOP = 5


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Analysis:
    program: assign.Binding
    code: str
    structure: str
    features: tuple
    resources: dict


@lru_cache(None)
def signatures():
    return {specialize(template(f), v): (f, v) for f in FAMILIES for v in range(16)}


def analyze(p, *, budget=LIMIT):
    """Gate legality before coverage. Match physical fields, never caller-defined labels."""
    require(
        type(p) is assign.Binding,
        "TYPE",
        "candidate",
        "expected a bound Assign ScheduleIR",
    )
    plan = verify(p, limit=budget)
    require(
        p.shape == SHAPE and p.parts == 1 and p.boundary == assign.Boundary(),
        "UNCALIBRATED",
        "binding",
        "fixed shape, default boundary and one partition only",
        "unsupported",
    )
    s = p.schedule
    require(
        s in signatures(),
        "UNCALIBRATED",
        "hardware",
        "legal hardware graph outside the fitted vocabulary",
        "unsupported",
    )
    family, v = signatures()[s]
    roles = {r.name: r.warps for r in s.loop.roles}
    producers = [roles[n] for n in ("points", "centroids")]
    ops = tuple(o.kind for o in s.loop.body)
    depth = next(r.stages for r in s.loop.regions if r.name == "C")
    facts = dict(
        transfer=s.loop.transfer,
        producer_warps=producers,
        stages=depth,
        shared=plan["smem_bytes"],
        body=ops,
        workspace=plan["workspace"],
        disjoint=set(producers[0]).isdisjoint(producers[1]),
        launches=plan["launches"],
    )
    x = (
        int(s.scores.minimum == "predicated"),
        int(s.loop.math.first == "zero_rw"),
        int(s.scores.shuffle == (2, 1)),
        int(s.scores.tie == "select"),
    )
    return Analysis(p, key(family, v) + "/1", digest(facts), x, facts)


def pool(calibration=False):
    return [assign.bind(s, SHAPE, 1) for s in designs(calibration)]


@lru_cache(None)
def fingerprint():
    # Include all supported programs, their resource groups and the training split.
    return digest(
        [
            [(s.dump(), analyze(assign.bind(s, SHAPE)).structure) for s in designs(cal)]
            for cal in (True, False)
        ]
    )


def solve(a, b):
    # Positive-definite regularized normal equations in four dimensions.
    for i in range(len(b)):
        d = a[i][i]
        require(d > 0, "MODEL", "fit", "singular design")
        a[i] = [v / d for v in a[i]]
        b[i] /= d
        for j in range(len(b)):
            if i != j:
                f = a[j][i]
                a[j] = [v - f * w for v, w in zip(a[j], a[i])]
                b[j] -= f * b[i]
    return b


def fit(samples):
    """Fit only the prescribed design set. Each card has equal log-time weight."""
    entries = [analyze(p) for p in pool(True)]
    need = {a.code for a in entries}
    require(
        samples and all(set(d) == need for d in samples),
        "MODEL",
        "samples",
        "expected exactly the calibration split",
    )
    out = dict(
        schema="p0-h200-1",
        device=list(DEVICE),
        shape=list(SHAPE),
        fingerprint=fingerprint(),
        ridge=RIDGE,
        calibration=digest(samples),
        modes={},
    )
    for mode in MODES:

        def target(k):
            times = [d[k][mode] for d in samples]
            require(
                all(math.isfinite(t) and t > 0 for t in times),
                "MODEL",
                "sample",
                "invalid microseconds",
            )
            return mean(map(math.log, times))

        groups = {}
        for a in entries:
            groups.setdefault(a.structure, []).append((a.features, target(a.code)))
        require(
            len(groups) == 5 and all(len(v) == 4 for v in groups.values()),
            "MODEL",
            "groups",
            "invalid structures",
        )
        offsets = {k: mean(y for _, y in v) for k, v in groups.items()}
        n = len(TERMS)
        mat = [[float(i == j) * RIDGE for j in range(n)] for i in range(n)]
        rhs = [0.0] * n
        for a in entries:
            # Every axis is balanced within every group.
            x = [v - 0.5 for v in a.features]
            for i, t in enumerate(x):
                rhs[i] += t * (target(a.code) - offsets[a.structure])
                for j, u in enumerate(x):
                    mat[i][j] += t * u
        out["modes"][mode] = dict(log_us=offsets, beta=solve(mat, rhs))
    return out


def estimate(a, model, mode):
    require(mode in MODES, "MODE", "pricing", "expected cold, graph or live")
    require(
        (
            model.get("schema"),
            model.get("device"),
            model.get("shape"),
            model.get("fingerprint"),
        )
        == ("p0-h200-1", list(DEVICE), list(SHAPE), fingerprint()),
        "MODEL",
        "contract",
        "calibration mismatch",
    )
    fit = model["modes"][mode]
    require(
        len(fit["beta"]) == len(TERMS) and a.structure in fit["log_us"],
        "MODEL",
        "parameters",
        "incomplete calibration",
    )
    terms = (("structure", fit["log_us"][a.structure]),) + tuple(
        (k, (x - 0.5) * c) for k, x, c in zip(TERMS, a.features, fit["beta"])
    )
    value = sum(v for _, v in terms)
    require(
        math.isfinite(value) and -700 < value < 700,
        "MODEL",
        "prediction",
        "invalid log-time",
    )
    return math.exp(value), terms


def screen(programs, model, *, mode="cold", sm=132, name="NVIDIA H200", budget=LIMIT):
    """Return priced IR and structured findings. The caller lowers only survivors."""
    require(
        (sm, name) == DEVICE,
        "UNCALIBRATED",
        "device",
        "132 SM H200 only",
        "unsupported",
    )
    require(type(budget) is int and budget >= 0, "WORKSPACE", "budget", "invalid limit")
    ranked = []
    findings = []
    seen = set()
    for idx, p in enumerate(programs):
        try:
            a = analyze(p, budget=min(budget, LIMIT))
        except Finding as e:
            findings.append(dict(index=idx, **e.dump()))
            continue
        if p in seen:
            findings.append(
                dict(
                    index=idx,
                    status="duplicate",
                    code="DUPLICATE",
                    where="binding",
                    detail=a.code,
                )
            )
            continue
        seen.add(p)
        us, terms = estimate(a, model, mode)
        ranked.append((us, a, terms))
    return sorted(ranked, key=lambda r: (r[0], r[1].code)), findings


def rank(model, mode="cold", *, sm=132, name="NVIDIA H200", budget=LIMIT):
    ranked, errors = screen(pool(), model, sm=sm, name=name, budget=budget, mode=mode)
    require(not errors, "MODEL", "search", "generated pool no longer accepted")
    return ranked

"""Keep launch parameters out of artifact identity. No Torch import on build hosts."""
from dataclasses import dataclass
from pathlib import Path
from minicake.compiler.api import Module
from minicake.errors import require


@dataclass(frozen=True)
class Schedule:
    value_tile: int = 8
    vector: int = 4
    warps: int = 2
    state: str = "kv-f32"
    dim: int = 128
    reduction: str = "shuffle_xor"
    target: str = "sm90a"


def verify(p):
    require(type(p) is Schedule, "KDA_TYPE", "program", "expected KDA schedule")
    require(p.target == "sm90a" and type(p.dim) is int and p.dim == 128,
            "KDA_ARCH", "target", "H200 D128 only", "unsupported")
    require(p.state == "kv-f32" and p.reduction == "shuffle_xor",
            "KDA_LAYOUT", "state", "expected K-major FP32 and warp reduction")
    for name, choices in (("value_tile", (2, 4, 8, 16, 32)), ("vector", (1, 2, 4)),
                          ("warps", (1, 2, 4, 8))):
        x = getattr(p, name)
        require(type(x) is int and x in choices, "KDA_TILE", name, str(choices))
    v, w = p.value_tile, p.warps
    require(v >= p.vector, "KDA_VEC", "vector", "vector exceeds tile")
    group = v // p.vector
    require(p.dim % (v*w) == 0, "KDA_COVERAGE", "warps", "CTA must tile one head")
    require(group <= 8, "KDA_ROWS", "reduction", "at least four K lanes", "unsupported")
    state = 4*v
    # State and the live normalized key/query fragments are concurrent.
    live = state + 8*group + 2*p.vector
    require(live <= 128, "KDA_LIVE", "registers", "conservative schedule budget", "unsupported")
    return dict(kind="kda", threads=32*w, splits=128//(v*w), k_lanes=32//group,
                value_lanes=group, live_floats=live, state_floats=state, shared_bytes=0,
                state_read_bytes=65536, state_write_bytes=65536)


def lower(p):
    plan = verify(p)
    text = Path(__file__).with_name("kernel.cu.in").read_text(encoding="utf8")
    for token, value in (("@V@", p.value_tile), ("@P@", p.vector), ("@W@", p.warps)):
        text = text.replace(token, str(value))
    return Module("kda", p, plan, text)


def candidates():
    return [Schedule(t, p, w) for t, p, w in (
        (4, 4, 1), (4, 4, 2), (4, 4, 4), (4, 2, 2),
        (8, 4, 1), (8, 4, 2), (8, 4, 4), (8, 2, 2),
        (16, 4, 1), (16, 4, 2), (16, 4, 4), (8, 1, 2))]


def shortlist(programs, batch_heads, steps, count=6):
    """Cheap scheduling heuristic. Prefer complementary tiles under uncertainty."""
    require(type(batch_heads) is int and batch_heads > 0 and type(steps) is int and steps > 0,
            "KDA_SHAPE", "launch", "positive integral dimensions required")
    require(type(count) is int and count > 0, "KDA_BUDGET", "count", "positive integer")
    def score(p):
        a = verify(p)
        ctas = batch_heads * a["splits"]
        # The 128-wide state is read once. Per-step repeated loads, lane reductions
        # and occupancy interact, so two different physical tilings must survive.
        repeat = (128/p.value_tile) * steps
        return (max(1, 264/ctas) * (1 + a["live_floats"]/128)
                * (1 + repeat/96) * (1 + 0.1*(4/p.vector-1)) * (1 + 0.08*(p.warps==1)))
    pool = sorted(dict.fromkeys(programs), key=score)
    head = []
    for field in ("value_tile", "warps", "vector"):
        for item in pool:
            if getattr(item,field) not in {getattr(x,field) for x in head}:
                head.append(item)
    return (head + [p for p in pool if p not in head])[:count]

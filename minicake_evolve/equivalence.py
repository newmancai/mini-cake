"""Conservative candidate equivalence for the audited BF16 Assign domain."""

from dataclasses import replace, asdict
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import shutil
import os

from minicake import verify
from minicake.compiler.cache import FLAGS, ABI
from minicake.ops.assign import Binding, Boundary
from minicake.ops.assign.structures import specialize
from minicake.errors import require
from .eq_design import loops
from . import p0
from ._eq_scope import TOOLS, SOURCES, OPTIONS

RULE = "assign-sm90a-immediate-k0-v1"


def tool_scope():
    """No compile or disassembly. Validate the environment once before a search."""
    paths = {tool: shutil.which(tool) for tool in TOOLS}
    if not all(paths.values()):
        return None
    if any(
        os.environ.get(k)
        for k in (
            "NVCC_PREPEND_FLAGS",
            "NVCC_APPEND_FLAGS",
            "NVCC_CCBIN",
            "CPATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
        )
    ):
        return None
    if p0.digest([ABI, FLAGS]) != OPTIONS:
        return None
    tools = {k: sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items()}
    if tools != TOOLS:
        return None
    root = Path(__file__).resolve().parents[1]
    if any(
        sha256((root / p).read_bytes()).hexdigest() != h for p, h in SOURCES.items()
    ):
        return None
    return scope_id()


def scope_id():
    return p0.digest([RULE, TOOLS, SOURCES, OPTIONS])


@lru_cache(1)
def supported():
    return frozenset(specialize(s, v) for s in loops().values() for v in range(16))


def normalized(p, scope=None, limit=p0.LIMIT):
    """Predict equality only within the pinned domain. Keep original programs intact."""
    require(type(p) is Binding, "TYPE", "eq", "expected bound Assign")
    verify(p, limit=limit)
    if (
        scope != scope_id()
        or p.shape != p0.SHAPE
        or p.parts != 1
        or p.boundary != Boundary()
        or p.schedule not in supported()
    ):
        return p
    s = p.schedule
    math = s.loop.math
    if (math.instruction, math.tile, math.predicate) != (
        "wgmma.ss",
        (64, 128, 16),
        "immediate",
    ):
        return p
    # The k=0 WGMMA has scale-D false. The accumulator's prior contents are dead.
    # Physical byte equality is a prediction, separately audited on every raw pair.
    if math.first == "overwrite":
        return p
    return replace(
        p,
        schedule=replace(
            s, loop=replace(s.loop, math=replace(math, first="overwrite"))
        ),
    )


def equivalence_key(p, scope=None, limit=p0.LIMIT):
    return p0.digest([RULE, scope, asdict(normalized(p, scope, limit))])


def partition(programs, scope=None, limit=p0.LIMIT):
    """Each entry links directly to an original representative, never rewritten source."""
    groups = {}
    for name, p in programs.items():
        code = equivalence_key(p, scope, limit)
        groups.setdefault(code, []).append(name)
    reps = {}
    for members in groups.values():
        first = min(
            members,
            key=lambda k: (programs[k].schedule.loop.math.first != "overwrite", k),
        )
        for k in members:
            reps[k] = first
    return reps


def structure(p):
    """Strip epilogue choices and the initialization spelling, preserve full physical loop."""
    verify(p, limit=p0.LIMIT)
    g = p.schedule.loop
    return p0.digest(asdict(replace(g, math=replace(g.math, first="overwrite"))))


def independent(calibration, test, scope):
    a, b = [{structure(p) for p in pool.values()} for pool in (calibration, test)]
    require(not (a & b), "LEAK", "structure", "shared physical loop")
    ca, cb = [
        {equivalence_key(p, scope) for p in pool.values()}
        for pool in (calibration, test)
    ]
    require(not (ca & cb), "LEAK", "candidate", "shared equivalence class")
    return len(a), len(b), len(ca), len(cb)

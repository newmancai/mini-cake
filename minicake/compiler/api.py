"""Explicit routing by IR type. A dynamic launch plan is never stored in the binary cache."""
from dataclasses import dataclass, asdict, is_dataclass
from hashlib import sha256
from ..errors import Finding, require
from .. import core
from ..ops import assign, centroid, argmax, csr
from ..ops.assign.split import Split
from ..ops.assign.schedule import normalize, verify_binding
from ..ops.assign.lower import emit_binding
from ..ops.centroid import ordered

DEFAULT_LIMIT = 256 << 20


@dataclass(frozen=True)
class Module:
    kind: str
    program: object
    plan: dict
    source: str
    libs: tuple = ()

    @property
    def digest(self):
        return sha256(self.source.encode()).hexdigest()


def _check(p, lengths, limit):
    require(type(limit) is int and limit >= 0, "WORKSPACE", "limit", "nonnegative integer")
    require(lengths is None or type(p) is argmax.Program, "SHAPE","lengths","only segmented ArgMax has external lengths")
    if type(p) is core.Program:
        return "core", core.verify(p)
    if type(p) in (assign.Program, assign.Binding, Split):
        a = normalize(p)
        require(type(p) is not Split or a.parts!=1,"PARTS","parts","use plain Assign for one partition")
        v = verify_binding(a,limit)
        kind = "tma_assign" if a.schedule.loop.transfer=="tma3d" else "split" if a.parts>1 else "assign"
        return kind,v
    if type(p) is centroid.Update:
        return "centroid", centroid.verify(p, limit=limit)
    if type(p) is ordered.SplitRuns:
        v = p.verify(limit)
        return "stable", dict(asdict(v), radix=ordered.use_radix(p.root.shape))
    if type(p) is csr.Program:
        return "csr", csr.verify(p, limit)
    if type(p) is argmax.Program:
        argmax.verify(p)
        return "argmax", (argmax.trace_shape(p, lengths, limit) if lengths is not None else {"unbound":True})
    if type(p) is centroid.LloydPlan:
        return "lloyd", centroid.verify_loop(p,limit=limit)
    raise Finding("TYPE","program",type(p).__name__,"unsupported")


def verify(p, *, lengths=None, limit=DEFAULT_LIMIT):
    family, v = _check(p, lengths, limit)
    return dict(kind=family, **(asdict(v) if is_dataclass(v) else v))


def lower(p, *, lengths=None, limit=DEFAULT_LIMIT):
    v = verify(p, lengths=lengths, limit=limit)
    kind = v["kind"]
    libs = ()
    if kind == "core":
        source, _ = core.emit(p)
        if p.transfer == "tma2d":
            libs = ("cuda",)
    elif kind in ("assign","split","tma_assign"):
        source = emit_binding(normalize(p))
        if kind=="tma_assign":
            libs = ("cuda",)
    elif kind == "centroid":
        source, _ = centroid.emit((p.shape[-1],), (p.schedule,))
    elif kind == "stable":
        source = ordered.emit(p)
    elif kind == "csr":
        source = csr.emit(p)
    elif kind == "argmax":
        source = argmax.emit(p)
    else:
        raise Finding("COMPOSITION", "lloyd", "use Session.lloyd to bind two modules", "unsupported")
    return Module(kind, p, v, source, libs)

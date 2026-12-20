"""Hardware-explicit Euclidean Assign IR. A program binds a reusable schedule to a shape."""
from dataclasses import dataclass, asdict, field
from functools import lru_cache
from typing import Literal

DIMS = tuple(range(16, 129, 16))
MAX_AXIS = (1 << 31) - 128
ORIGINAL = (32, 65536, 1024, 128)
TILE = (128, 128, 16)
TYPES = ("bf16", "bf16", "f32", "i32")
OPS = frozenset("wait0 wait1 sync issue commit prefetch drain reduce norms".split())


from ...errors import Finding as Violation, require


@dataclass(frozen=True)
class Boundary:
    points: Literal["zero", "aligned"] = "zero"
    writeback: Literal["guard", "aligned"] = "guard"
    centroids: Literal["zero", "aligned"] = "zero"
    invalid_score: Literal["inf", "aligned"] = "inf"
    norms: Literal["scalar_guard", "vector"] = "scalar_guard"
    threads: Literal["all"] = "all"


@dataclass(frozen=True)
class Schedule:
    target: str = "sm_90a"
    op: str = "euclidean_assign"
    tile: tuple = TILE
    types: tuple = TYPES
    copy_roles: tuple = (0, 1)
    compute_roles: tuple = (0, 1)
    x_slots: int = 1
    c_slots: int = 2
    swizzle: int = 128
    align: int = 1024
    transfer: str = "linear_vec"
    prologue: str = "joint"
    pipeline: tuple = tuple("wait0 sync issue commit prefetch drain reduce".split())
    mma: str = "wgmma.ss"
    acc: str = "f32"
    first: str = "overwrite"
    predicate: str = "immediate"
    norm: str = "inline"
    score: str = "fmaf"
    minimum: str = "pair"
    shuffle: tuple = (1, 2)
    tie: str = "min"
    initial_index: str = "zero"


@dataclass(frozen=True)
class Program:
    shape: tuple
    schedule: Schedule = field(default_factory=Schedule)
    boundary: Boundary = field(default_factory=Boundary)
    version: str = "0.2"

    def dump(self):
        return asdict(self)

    @classmethod
    def read(cls, data):
        """Migrate the previous exact-shape JSON without widening its input contract."""
        try:
            if data["version"] == "0.1":
                require(tuple(data["shape"]) == ORIGINAL, "LEGACY", "shape", "expected J08 domain")
                require(set(data) == set("version shape target op tile types roles shared transfer prologue pipeline mma epilogue".split()),
                        "FIELDS", "legacy", "unknown or missing field")
                r, m, a, e = (data[key] for key in ("roles", "shared", "mma", "epilogue"))
                for obj, keys in [(r,"copy compute"),(m,"x c swizzle align"),(a,"kind acc first predicate"),
                                  (e,"norm score min shuffle tie initial_index")]:
                    require(set(obj) == set(keys.split()), "FIELDS", "legacy", keys)
                z = e["initial_index"]
                require(type(z) is int and z in (0, ORIGINAL[2]), "TIE", "initial_index", "expected 0 or K")
                s = Schedule(data["target"], data["op"], tuple(data["tile"]), tuple(data["types"]),
                             tuple(r["copy"]), tuple(r["compute"]), m["x"], m["c"], m["swizzle"], m["align"],
                             data["transfer"], data["prologue"], tuple(data["pipeline"]), a["kind"], a["acc"],
                             a["first"], a["predicate"], e["norm"], e["score"], e["min"], tuple(e["shuffle"]),
                             e["tie"], "zero" if z == 0 else "sentinel")
            else:
                require(data["version"] == "0.2", "VERSION", "version", "expected 0.2")
                require(set(data)=={"version","shape","schedule","boundary"}, "FIELDS", "program", "invalid keys")
                values = dict(data["schedule"])
                for key in ("tile","types","copy_roles","compute_roles","pipeline","shuffle"):
                    values[key] = tuple(values[key])
                s = Schedule(**values)
            bound = Boundary(**data.get("boundary", {}))
            p = cls(tuple(data["shape"]), s, bound)
            verify(p)
            return p
        except (KeyError, TypeError, AttributeError) as exc:
            raise Violation("SCHEMA", "program", str(exc)) from exc


@dataclass(frozen=True)
class Plan:
    shape: tuple
    grid: tuple
    threads: int
    iterations: int
    smem_bytes: int
    tile_bytes: int
    mma_offsets16: tuple
    tail_n: int
    tail_k: int
    route: str


def check_schedule(s):
    require(isinstance(s, Schedule), "SCHEMA", "schedule", "expected Schedule")
    require((s.target, s.op, s.types) == ("sm_90a", "euclidean_assign", TYPES),
            "TARGET", "target/op/types", "SM90a BF16 inputs, FP32 norms, i32 output")
    for key, want in (("tile", TILE), ("copy_roles",(0,1)), ("compute_roles",(0,1))):
        x = getattr(s, key)
        require(x == want and all(type(j) is int for j in x), "ROLE_TILE", key, str(want))
    slots = (s.x_slots, s.c_slots, s.swizzle, s.align)
    require(slots == (1, 2, 128, 1024) and all(type(j) is int for j in slots),
            "SHARED", "layout", "one X, two C slots, SW128, 1024-byte base alignment")
    require((s.mma, s.acc)==("wgmma.ss","f32"), "MMA", "mma", "expected shared/shared BF16 MMA")
    for key, choices in dict(transfer=("linear_vec","linear_bf16","slab32"), prologue=("joint","split"),
                             first=("overwrite","zero_rw"), predicate=("register","immediate"),
                             score=("fmaf","ptx_rn"), minimum=("pair","predicated"), norm=("early","inline"),
                             tie=("min","select"), initial_index=("zero","sentinel")).items():
        require(getattr(s,key) in choices, "ENUM", key, str(choices))
    require(s.shuffle in ((1,2),(2,1)) and all(type(j) is int for j in s.shuffle),
            "SHUFFLE", "shuffle", "cover both four-lane XOR distances")
    ops = s.pipeline
    require(isinstance(ops, tuple) and all(type(x) is str and x in OPS for x in ops),
            "OP", "pipeline", "unknown operation")
    for name in ("prefetch","issue","commit","drain","reduce","norms"):
        expected = int(s.norm=="early") if name=="norms" else 1
        require(ops.count(name)==expected, "COUNT", "pipeline."+name, f"expected {expected}")


@lru_cache(maxsize=8)
def layout(d):
    # Each 64-column slab has 128 rows, each occupying one 128-byte swizzle row.
    nbytes = ((d+63)//64)*128*128
    offsets = tuple((k//4)*1024+(k%4)*2 for k in range(d//16))
    for wg in (0,1):
        for k,off in enumerate(offsets):
            start = wg*8192 + off*16
            expected = (16*k//64)*16384+wg*64*128+(16*k%64)*2
            require(start==expected and start+63*128+32<=nbytes, "ADDRESS","mma", "invalid descriptor region")
    return nbytes, offsets


def check_shape(shape):
    require(type(shape) is tuple and len(shape)==4 and all(type(v) is int and v>0 for v in shape),
            "SHAPE","shape","four positive integers B,N,K,D")
    b,n,k,d = shape
    require(1<=b<=65535 and max(n,k)<=MAX_AXIS,"GRID","B/N/K","outside CUDA grid or int32 tile bound")
    require(d in DIMS,"DIM","D", "expected 16..128 in steps of 16")
    return b,n,k,d


def check_boundary(h,n,k):
    require(isinstance(h, Boundary),"BOUNDARY","boundary","missing")
    for key, safe, aligned, active in [
        ("points","zero","aligned",n%128), ("writeback","guard","aligned",n%128),
        ("centroids","zero","aligned",k%128), ("invalid_score","inf","aligned",k%128),
        ("norms","scalar_guard","vector",k%128)]:
        value = getattr(h,key)
        require(value==safe or (not active and value==aligned), "TAIL", "boundary."+key, "requires "+safe)
    require(h.threads=="all","SYNC","boundary.threads","no divergent early return")


def verify(p):
    """Legacy plan view. The underlying proof is shared with explicit schedules."""
    from .schedule import normalize, verify_binding
    require(type(p) is Program,"TYPE","program","expected legacy Assign")
    v = verify_binding(normalize(p))
    return Plan(**{name:v[name] for name in Plan.__dataclass_fields__})

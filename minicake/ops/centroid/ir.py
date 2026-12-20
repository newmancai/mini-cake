"""Mini Cake 0.3: explicit keys, ownership, accumulation, tails and loop-carried state."""
from dataclasses import dataclass, asdict, field
from ..assign.ir import Program, Violation, require, check_shape

TYPES = ("bf16", "i32", "bf16", "f32", "i32", "bf16", "f32", "f32")
GROUPING = {"input": (), "sorted": ("sort",), "bucket": ("rank", "prefix", "scatter")}


@dataclass(frozen=True)
class Rules:
    tail: str = "mask"
    label: str = "check_range"
    gaps: str = "skip"
    empty: str = "keep_old"
    accumulation: str = "f32"
    count: str = "i32"
    inverse: str = "ptx_div_full"
    shift: str = "before_rounding"
    peak: str = "all_batches"
    alias: str = "disjoint_writes"
    order: str = "relaxed"


@dataclass(frozen=True)
class Schedule:
    layout: str = "input"
    rows: int = 8
    warps: int = 4
    merge: str = "atomic_runs"
    lanes: int = 16
    target: str = "sm_90a"
    preload: int = 1


@dataclass(frozen=True)
class Update:
    shape: tuple
    schedule: Schedule
    stages: tuple
    rules: Rules = field(default_factory=Rules)
    types: tuple = TYPES
    op: str = "euclidean_centroid_update"
    version: str = "0.3"

    def dump(self):
        return asdict(self)

    @classmethod
    def read(cls, obj):
        try:
            fields(obj, cls, "program")
            fields(obj["schedule"], Schedule, "schedule")
            fields(obj["rules"], Rules, "rules")
            for key in ("shape","types","stages"):
                require(type(obj[key]) in (list,tuple),"FIELDS",key,"expected a sequence")
            p = cls(tuple(obj["shape"]), Schedule(**obj["schedule"]), tuple(obj["stages"]),
                    Rules(**obj["rules"]), tuple(obj["types"]), obj["op"], obj["version"])
            verify(p)
            return p
        except (KeyError,TypeError) as e:
            raise Violation("FIELDS","update",str(e)) from e


def fields(obj, cls, path):
    require(type(obj) is dict and set(obj)==set(cls.__dataclass_fields__),
            "FIELDS",path,"unexpected or missing field")


def stages(s):
    require(isinstance(s,Schedule) and type(s.layout) is str and s.layout in GROUPING,
            "GROUP","schedule.layout","input, sorted or bucket")
    return ("clear",)+GROUPING[s.layout]+("segments","mean_shift","reduce_max")


def bind(shape, s=Schedule()):
    return Update(tuple(shape),s,stages(s),Rules(order="fixed" if s.merge=="owner" else "relaxed"))


def family():
    for layout in GROUPING:
        for length in (1,4,8,16):
            if length==1 and layout!="input":
                continue
            for w in (2,4,8):
                yield Schedule(layout,length,w)
    for w in (2,4,8):
        yield Schedule("sorted",0,w,"owner")
    for layout in GROUPING:
        for length,depth in ((4,4),(8,4),(16,4),(16,8)):
            for w in (2,4,8):
                yield Schedule(layout,length,w,preload=depth)


_COMPILED = tuple(family())


@dataclass(frozen=True)
class Plan:
    shape: tuple
    route: str
    threads: int
    grid: tuple
    groups: int
    tail: int
    workspace: int
    shared: int
    launch: int


def verify(p, *, limit=None):
    require(isinstance(p,Update) and p.version=="0.3" and p.op=="euclidean_centroid_update",
            "VERSION","update","expected a v0.3 centroid update")
    b,n,k,d=check_shape(p.shape)
    require(max(b*n,b*k)<=2**31-1024,"OFFSET","shape","row indices and padded launch must fit i32")
    require(p.types==TYPES,"TYPES","types","expected BF16/i32 inputs and FP32 statistics")
    s=p.schedule
    expected=stages(s)
    require(s.target=="sm_90a","TARGET","schedule.target","requires sm90a")
    require(type(s.lanes) is int and s.lanes==16 and d%s.lanes==0,
            "LANES","schedule.lanes","exactly 16 contiguous lanes per feature vector")
    require(type(s.warps) is int and s.warps in (2,4,8),"BLOCK","schedule.warps","2, 4 or 8 full warps")
    require(s.merge in ("atomic_runs","owner"),"MERGE","schedule.merge","cross-tile accumulation required")
    owner=s.merge=="owner"
    if owner:
        require(s.layout=="sorted" and type(s.rows) is int and s.rows==0,"OWNER","schedule.rows",
                "one CTA owns the full sorted interval, with no finite row limit")
    else:
        require(type(s.rows) is int and (s.rows in (4,8,16) or (s.layout=="input" and s.rows==1)),
                "ROWS","schedule.rows","a complete masked tile or the input-atomic control")
    require(type(s.preload) is int and (s.preload==1 or (s.rows,s.preload) in
            ((4,4),(8,4),(16,4),(16,8))),"PREFETCH","schedule.preload","complete groups of rows")
    require(isinstance(p.rules,Rules),"RULE","rules","missing numerical or boundary contract")
    reference=asdict(Rules(order="fixed" if owner else "relaxed"))
    for key,val in asdict(p.rules).items():
        require(val==reference[key],"RULE","rules."+key,str(reference[key]))
    # Kernels are ordered on one stream. Counts must be zeroed before rank,
    # and scatter is legal only after creation of disjoint prefix intervals.
    require(isinstance(p.stages,tuple) and len(p.stages)==len(expected),"FLOW","stages","missing/extra stage")
    for i,(seen,needed) in enumerate(zip(p.stages,expected)):
        require(seen==needed,"FLOW",f"stages[{i}]","expected "+needed)
    if s.layout=="bucket":
        require(k<=16384,"PREFIX","K","bounded in-batch prefix scan")
    threads=32*s.warps
    groups=threads//s.lanes
    # Each (token,feature) belongs to exactly one pair (tile, lane).
    if owner:
        grid=(k,b,1)
        shared=groups*d*4+8
        tail=0
    else:
        span=s.rows*groups
        grid=((n+span-1)//span,b,1)
        tail=n%span
        shared=32 if s.layout=="bucket" else 0
        require((grid[0]-1)*span<n<=grid[0]*span,"COVER","grid","incomplete coverage")
    # Persistent auxiliary bytes, excluding results and torch.sort internal scratch.
    workspace={"input":0,"sorted":16*b*n,"bucket":4*b*(3*n+k)}[s.layout]
    if limit is not None:
        require(type(limit) is int and workspace<=limit,"WORKSPACE","budget","insufficient temporary storage")
    route=f"{s.layout}/{'owner' if owner else 'r'+str(s.rows)}/w{s.warps}/d{d}"
    if s.preload>1: route+=f"/p{s.preload}"
    return Plan(p.shape,route,threads,grid,groups,tail,workspace,shared,_COMPILED.index(s))


@dataclass(frozen=True)
class LloydPlan:
    assign: object  # Fixed Assign, multi-shape Assign or Split
    update: object  # Update or SplitRuns
    steps: int=5
    buffers: int=2
    loop: tuple=("norm","assign","update","swap")
    output: str="last_assignment_updated_centers"


def verify_loop(p, *, limit=256<<20):
    from ...core import Program as FixedAssign
    from ..assign.split import Split
    from ..assign.schedule import Binding
    from .ordered import SplitRuns
    from ...compiler.api import verify as check
    require(type(p) is LloydPlan,"LOOP","pipeline","expected a LloydPlan")
    require(type(p.assign) in (Program,FixedAssign,Split,Binding) and type(p.update) in (Update,SplitRuns),
            "LINK","types","expected Assign and Centroid programs")
    a=check(p.assign,limit=limit)
    # Two prepared assignments own two arenas. Both update directions alias one arena.
    remaining=limit-2*a.get("workspace",0)
    u=check(p.update,limit=remaining)
    shape=p.assign.program.shape if type(p.assign) is Split else p.assign.shape
    target=p.update.root if type(p.update) is SplitRuns else p.update
    require(shape==target.shape,"LINK","shape","assign and centroid dimensions differ")
    require(type(p.steps) is int and 0<p.steps<=10000,"STEPS","steps","positive bounded step count")
    require(type(p.buffers) is int and p.buffers==2,"ALIAS","buffers","old centers are live through finalize")
    require(p.loop==("norm","assign","update","swap"),"FLOW","loop","illegal producer/consumer order")
    require(p.output=="last_assignment_updated_centers","RESULT","output","Lloyd label convention")
    return dict(assign=a.get("route",a["kind"]),update=u["route"],final_slot=p.steps%2,steps=p.steps,
                shape=shape,update_limit=remaining,workspace=limit-remaining+u["workspace"])

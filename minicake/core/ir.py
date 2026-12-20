"""CAKE Fig. 3 / App. B inspired authoring surface. Static BF16 Assign subset."""
from dataclasses import dataclass, is_dataclass
from functools import lru_cache
from typing import Literal, get_args, get_origin, get_type_hints


from ..errors import Finding, require


@lru_cache(None)
def _schema(t):
    return get_type_hints(t)


def _is(value, t):
    if get_origin(t) is Literal:
        return any(value == x and type(value) is type(x) for x in get_args(t))
    if get_origin(t) is tuple:
        return type(value) is tuple and all(_is(v, get_args(t)[0]) for v in value)
    return type(value) is t


class Node:
    def __post_init__(self):
        for name, t in _schema(type(self)).items():
            v = getattr(self, name)
            require(_is(v, t), "TYPE", f"{type(self).__name__}.{name}", f"expected {t}, got {v!r}")


@dataclass(frozen=True)
class Role(Node):
    name: str
    warps: tuple[int, ...]


@dataclass(frozen=True)
class Pool(Node):
    name: str
    space: str
    capacity: int
    alignment: int


@dataclass(frozen=True)
class View(Node):
    name: str
    pool: str
    source: str
    offset: int                 # bytes, relative to pool
    shape: tuple[int, ...]
    dtype: str
    stages: int
    swizzle: int                # bytes
    producer: str
    consumer: str
    pipeline: str
    lifetime: Literal["cta", "iteration"]


@dataclass(frozen=True)
class Fragment(Node):
    name: str
    owner: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Pipeline(Node):
    name: str
    depth: int
    buffer: str


@dataclass(frozen=True)
class Barrier(Node):
    """CTA rendezvous completing producer publication or reader release, not mbarrier."""
    name: str
    pipeline: str
    participants: str
    producer: str
    consumer: str
    effect: Literal["publish", "release", "both"]
    scope: str = "cta"


@dataclass(frozen=True)
class Op(Node):
    role: str
    kind: str
    args: tuple[str, ...] = ()
    index: int = 0              # relative tile on copy, pending group count on wait


@dataclass(frozen=True)
class Math(Node):
    instruction: str
    tile: tuple[int, ...]
    first: Literal["zero_rw", "overwrite"]
    predicate: Literal["register", "immediate"]


@dataclass(frozen=True)
class Epilogue(Node):
    norm: Literal["early", "inline"]
    score: Literal["fmaf", "ptx_rn"]
    min: Literal["predicated", "pair"]
    shuffle: tuple[int, ...]
    tie: Literal["select", "min"]
    initial_index: int


@dataclass(frozen=True)
class Program(Node):
    version: str
    target: str
    shape: tuple[int, ...]
    types: tuple[str, ...]
    roles: tuple[Role, ...]
    pool: Pool
    views: tuple[View, ...]
    accumulator: Fragment
    pipelines: tuple[Pipeline, ...]
    barriers: tuple[Barrier, ...]
    transfer: str
    math: Math
    epilogue: Epilogue
    prologue: tuple[Op, ...]
    body: tuple[Op, ...]
    exit: tuple[Op, ...]


def decode(data, t=Program, path="program"):
    """Read the exact schema, never insert missing scheduling decisions silently."""
    if is_dataclass(t):
        schema = _schema(t)
        require(type(data) is dict and data.keys() == schema.keys(),
                "SCHEMA", path, f"expected fields {tuple(schema)}")
        return t(**{k: decode(data[k], v, f"{path}.{k}") for k, v in schema.items()})
    if get_origin(t) is tuple:
        require(type(data) in (list, tuple), "SCHEMA", path, "expected array")
        return tuple(decode(x, get_args(t)[0], f"{path}[{i}]") for i, x in enumerate(data))
    require(_is(data, t), "TYPE", path, f"expected {t}")
    return data

"""Emit only legal D x schedule instantiations, with a stable numeric launch ABI."""
from pathlib import Path
from string import Template
from dataclasses import asdict
from ...primitives import BOUND, LOAD_ROW
from ..assign.ir import DIMS, require
from .ir import bind, family, verify, Rules


def common():
    header = Template(Path(__file__).with_name("common.cu.in").read_text())
    inverse = 'asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(1.f), "f"(denom));'
    return header.substitute(load_row=LOAD_ROW, bound=BOUND, inverse=inverse)


def emit(dims=DIMS,schedules=None):
    allowed=tuple(family()) if schedules is None else tuple(schedules)
    dims=tuple(dims)
    require(dims and len(set(dims))==len(dims),"DIMS","dimensions","unique widths")
    require(allowed and len(set(allowed))==len(allowed),"FAMILY","schedules","unique schedules")
    code,manifest=[],[]
    for d in dims:
        body=[]
        for s in allowed:
            # The same ABI accepts runtime B,N,K. Verify unaligned dimensions before emission.
            p=bind((3,257,513,d),s)
            v=verify(p)
            mode=3 if s.merge=="owner" else {"input":0,"sorted":1,"bucket":2}[s.layout]
            checks=[]
            if mode: checks.append("!keys || !indices")
            if mode==2: checks.append("!ranks || !starts || k>16384")
            if mode not in (1,3): checks.append("stage==1")
            guard=f"if ({' || '.join(checks)}) return -3; " if checks else ""
            body.append(f"      case {v.launch}: {guard}return run<{d},{s.rows},{mode},{s.preload}>(a,{s.warps},stage,stream);")
            manifest.append(dict(d=d,launch=v.launch,stage=list(p.stages),schedule=asdict(s)))
        code.append(f"    case {d}: switch(schedule) {{\n"+"\n".join(body)+"\n    } break;")
    t=Template(Path(__file__).with_name("kernels.cu.in").read_text())
    return common() + t.substitute(cases="\n".join(code)),manifest

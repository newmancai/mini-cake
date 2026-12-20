"""Weighted CSR BF16 -> FP32. Two audited historical bodies, not arbitrary CUDA text."""
from dataclasses import dataclass
from pathlib import Path
from ...errors import require
from ...primitives import LOAD_ROW
from ...analysis.lengths import Workload


@dataclass(frozen=True)
class Program:
    lengths: tuple
    columns: int
    mode: str = "direct"
    d: int = 128
    target: str = "sm_90a"


def verify(p, limit=256<<20):
    require(type(p) is Program, "TYPE", "csr", "expected CSR program")
    require(p.target == "sm_90a" and type(p.d) is int and p.d == 128,
            "DOMAIN", "csr", "only SM90a D=128 BF16", "unsupported")
    try:
        w = Workload(p.lengths)
    except ValueError as e:
        from ...errors import Finding
        raise Finding("EXTENT","csr.lengths",str(e)) from e
    rows, edges = len(w.lengths), w.total
    require(type(p.columns) is int and 0 < p.columns < 2**24 and rows < 2**24 and
            edges <= 2**31-1024, "BOUNDS", "csr", "32-bit address arithmetic")
    require(p.mode in ("direct","packed"), "MODE", "csr", "direct or packed")
    if p.mode == "packed":
        # U8 encodes row in 16 bits, col in 19, offset as two 13-bit fragments.
        require(rows <= 65536 and p.columns <= 524288 and max(w.lengths) <= 1024
                and edges < 2**26, "PACKED", "csr.indices", "cannot encode U8 topology")
    setup = p.mode == "packed" and edges >= 24 * rows
    need = (32 * rows + ((edges+31)//32)*32) * 4 if setup else 0
    require(type(limit) is int and need <= limit, "WORKSPACE", "csr", "topology exceeds limit")
    return dict(route=p.mode, rows=rows, values=edges, prepare=setup, workspace=need,
                threads=64, grid=(rows,1,1), launches=1)


def emit(p):
    verify(p)
    recipe = "weighted" if p.mode == "direct" else "packed"
    return (Path(__file__).parent / (recipe+".cu.in")).read_text().replace("@@LOAD@@", LOAD_ROW)

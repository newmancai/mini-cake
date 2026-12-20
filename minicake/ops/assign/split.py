"""Compatibility front end for two-stage centroid partitioning."""
from dataclasses import dataclass
from .ir import Program, require
from .schedule import normalize, verify_binding


@dataclass(frozen=True)
class Split:
    program: Program
    parts: int
    merge: str = "min_score_then_index"

    def check(self):
        require(self.parts != 1,"PARTS","parts","use plain Assign for one partition")
        return verify_binding(normalize(self))


def emit_split():
    from .lower import emit_binding
    return emit_binding(normalize(Split(Program((1,129,1025,128)),8)))

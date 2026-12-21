"""Opt-in EQ1 shortlist. Does not change hot-path dispatch or launch a kernel."""

from pathlib import Path
import json

from minicake.errors import require
from . import p0
from .equivalence import tool_scope, scope_id
from .eq_rank import rank, BUDGET

LOCK = "4610d0eb72c33e64d99d5bba1a465f10addbb1c9186dca032fa1cbe62b8664c2"


def shortlist(programs, calibration, *, sm, name, count=BUDGET):
    """Return representative bindings, prices and aliases for checked H200 programs.

    The model is fixed to the scope and lock of the EQ1 experiment.
    New calibrations should invoke eq_rank.rank with their own validated scope.
    """
    require(
        type(sm) is int and (sm, name) == p0.DEVICE,
        "UNCALIBRATED",
        "device",
        "requires 132 SM H200",
        "unsupported",
    )
    require(type(count) is int and count > 0, "BUDGET", "count", "positive integer")
    lock = json.loads(Path(calibration).read_bytes())
    require(
        p0.digest(lock) == LOCK, "MODEL", "eq1", "unknown calibration", "unsupported"
    )
    scope = tool_scope()
    require(
        scope == scope_id() == lock["scope"],
        "UNCALIBRATED",
        "compiler",
        "toolchain or source mismatch, do not merge speculative aliases",
        "unsupported",
    )
    ordered, prices, reps = rank(programs, lock["main"], scope)
    return [(k, programs[k], prices[k]) for k in ordered[:count]], reps


if __name__ == "__main__":
    from .eq_design import test_pool

    path = Path("data/assign/eq1/lock.json")
    pool = test_pool()
    if tool_scope() is None:
        lock = json.loads(path.read_bytes())
        require(p0.digest(lock) == LOCK, "MODEL", "eq1", "unknown calibration")
        print("Recorded H200 plan only. Local compiler scope unavailable.")
        print(
            "unmerged local inputs",
            len(pool),
            "archived shortlist",
            lock["order"][:BUDGET],
        )
    else:
        items, aliases = shortlist(pool, path, sm=132, name="NVIDIA H200")
        print("H200 target", len(pool), "representatives", len(set(aliases.values())))
        print([(k, round(us, 2)) for k, _, us in items])

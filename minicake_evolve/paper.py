"""H200 P0 plans. The predictor and the independently selected deployment are separate."""

import math
from functools import lru_cache
from .pricing import Estimate, Decision
from . import p0
from ._p0_fitted import MODEL, MODEL_SHA, CHOICES
from ._p0_selected import SELECTED, TABLE_SHA
from minicake.errors import require
from minicake.ops.assign.router import hardware
from minicake.ops.assign import bind
from minicake import verify


@lru_cache(1)
def model():
    require(
        p0.digest(MODEL) == MODEL_SHA
        and p0.digest([MODEL_SHA, CHOICES, SELECTED]) == TABLE_SHA,
        "MODEL",
        "p0",
        "frozen model or selection digest mismatch",
    )
    return MODEL


def check_device(sm, name):
    require(
        type(sm) is int and type(name) is str and (sm, name) == p0.DEVICE,
        "UNCALIBRATED",
        "device",
        "132 SM H200 only",
        "unsupported",
    )


def components(log_terms):
    """Convert cumulative log predictions to additive microsecond deltas in IR order."""
    total, previous = 0.0, 0.0
    parts = []
    for name, change in log_terms:
        total += change
        value = math.exp(total)
        parts.append((name, value - previous))
        previous = value
    return tuple(parts)


def ranking(sm, name, budget, mode):
    check_device(sm, name)
    return tuple(
        Estimate(
            a.code,
            value,
            a.program,
            a.resources["workspace"],
            a.resources["launches"],
            components(terms),
            "p0-" + mode,
            value,
            a.structure,
        )
        for value, a, terms in p0.rank(model(), mode, sm=sm, name=name, budget=budget)
    )


def first(sm, name, budget, mode, *, measured=False):
    """Use the offline plan on a cache miss. No compilation or search in this call."""
    check_device(sm, name)
    require(type(budget) is int and budget >= 0, "WORKSPACE", "budget", "invalid limit")
    require(mode in p0.MODES, "MODE", "call", "expected graph, live or cold")
    require(type(measured) is bool, "MODE", "measured", "expected boolean")
    model()
    code, value = (SELECTED if measured else CHOICES)[mode]
    family, parts = code.split("/")
    prog = bind(hardware(family), p0.SHAPE, int(parts))
    verify(prog, limit=min(budget, p0.LIMIT))
    # us remains a prediction for this call mode. Only cold determined the selection.
    reason = "p0-short-cold" if measured else "p0-predicted-" + mode
    return Decision(code, prog, reason, value)

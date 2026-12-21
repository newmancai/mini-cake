"""Flash-KMeans physical schedules. Names are serialization aids, not model features."""

from dataclasses import replace
from functools import lru_cache
from ...core import schedules
from ...errors import require
from .schedule import from_core, from_legacy, tma

FAMILIES = ("cp", "group1", "group2", "tma2", "tma3")


@lru_cache(None)
def template(family):
    require(family in FAMILIES, "ROUTE", "family", "unknown Assign implementation")
    if family == "cp":
        return from_legacy()
    if family.startswith("group"):
        return from_core(schedules.structural(int(family[-1])))
    return tma(int(family[-1]))


def specialize(s, bits):
    """Independent choices. Bit 3 flips the tie implementation, never the tie rule."""
    require(type(bits) is int and 0 <= bits < 16, "ROUTE", "mask", "expected 4 bits")
    ep, loop = s.scores, s.loop
    math = replace(loop.math, first="zero_rw" if bits & 2 else "overwrite")
    tie = {"min": "select", "select": "min"}[ep.tie] if bits & 8 else ep.tie
    scores = replace(
        ep,
        minimum="predicated" if bits & 1 else "pair",
        shuffle=(2, 1) if bits & 4 else (1, 2),
        tie=tie,
    )
    return replace(s, scores=scores, loop=replace(loop, math=math))


def key(family, bits):
    return family if bits == 0 else f"{family}-v{bits:x}"


@lru_cache(100)
def decode(name):
    family, sep, suffix = name.partition("-v")
    if not sep:
        return template(family)
    require(
        len(suffix) == 1 and suffix in "123456789abcdef",
        "ROUTE",
        "variant",
        "unknown variant",
    )
    return specialize(template(family), int(suffix, 16))


def designs(calibration=False):
    """Complementary odd masks for calibration, all even masks for evaluation."""
    for i, family in enumerate(FAMILIES):
        a, b = 1 << (i % 4), 1 << ((i + 1) % 4)
        masks = (a, 15 - a, b, 15 - b) if calibration else (0, 3, 5, 6, 9, 10, 12, 15)
        for bits in masks:
            yield decode(key(family, bits))

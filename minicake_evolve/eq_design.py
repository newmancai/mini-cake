"""Two disjoint sets of legal physical loops for the original H200 Assign."""

from dataclasses import replace
from functools import lru_cache
from minicake import verify
from minicake.ops.assign import bind
from minicake.ops.assign.structures import template, specialize, FAMILIES
from minicake_evolve import p0

TRAIN = FAMILIES
TEST = (
    "all_single",
    "all_early",
    "split_reversed",
    "split_late",
    "bulk2_swap",
    "bulk3_swap",
)


def exchange(s):
    roles = {r.name: r.warps for r in s.loop.roles}
    other = {"points": "centroids", "centroids": "points"}
    new = tuple(
        replace(r, warps=roles[other[r.name]]) if r.name in other else r
        for r in s.loop.roles
    )
    return replace(s, loop=replace(s.loop, roles=new))


@lru_cache(1)
def loops():
    cp, one, two, bulk2, bulk3 = map(template, TRAIN)
    all_single = replace(
        cp,
        loop=replace(
            one.loop,
            roles=cp.loop.roles,
            transfer=cp.loop.transfer,
            prologue=cp.loop.prologue,
        ),
    )
    all_early = replace(cp, loop=replace(cp.loop, body=two.loop.body))
    split_late = exchange(replace(two, loop=replace(two.loop, body=cp.loop.body)))
    extra = (
        all_single,
        all_early,
        exchange(one),
        split_late,
        exchange(bulk2),
        exchange(bulk3),
    )
    return dict(zip(TRAIN + TEST, (cp, one, two, bulk2, bulk3, *extra)))


def training():
    return {p0.analyze(p).code: p for p in p0.pool(True)}


def test_pool():
    result = {}
    for f in TEST:
        for mask in range(16):
            p = bind(specialize(loops()[f], mask), p0.SHAPE)
            verify(p, limit=p0.LIMIT)
            result[f + "-" + format(mask, "x")] = p
    return result

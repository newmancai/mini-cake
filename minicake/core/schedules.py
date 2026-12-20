"""Schedules only. The compiler never consults a fixture name or a reference kernel."""
from .ir import (Barrier, Epilogue, Fragment, Math, Op, Pipeline, Pool, Program, Role,
                View, require)
from dataclasses import replace

SHAPE = (32, 65536, 1024, 128)
TYPES = ("bf16", "bf16", "f32", "i32")
ALL = tuple(range(8))
TILE_BYTES = 128 * 128 * 2


def assign(*, depth, x_warps, c_warps, separate_commit, transfer, math, epilogue, body):
    """Build a named, typed graph. Each transfer is a full SW128 tile."""
    prologue = [Op("points", "cp.async", ("X",))]
    if separate_commit:
        prologue.append(Op("cta", "cp.commit"))
    prologue.extend((Op("centroids", "cp.async", ("C",)), Op("cta", "cp.commit")))
    return Program(
        "core-1", "sm_90a", SHAPE, TYPES,
        (Role("cta", ALL), Role("points", x_warps), Role("centroids", c_warps),
         Role("dot", ALL)),
        Pool("shared", "smem", (1 + depth) * TILE_BYTES, 1024),
        (View("X", "shared", "x", 0, (128, 128), "bf16", 1, 128,
              "points", "dot", "retain", "cta"),
         View("C", "shared", "c", TILE_BYTES, (128, 128), "bf16", depth, 128,
              "centroids", "dot", "stream", "iteration")),
        Fragment("acc", "dot", (64, 128), "f32"),
        (Pipeline("retain", 1, "X"), Pipeline("stream", depth, "C")),
        (Barrier("x_full", "retain", "cta", "points", "dot", "publish"),
         Barrier("c_full", "stream", "cta", "centroids", "dot", "both"),
         Barrier("c_empty", "stream", "cta", "centroids", "dot", "release")),
        transfer, math, epilogue, tuple(prologue), body,
        (Op("dot", "argmin.store", ("labels",)),))


# 'both' permits the same physical rendezvous to protect a consumed prior slot.
SYNC = Op("cta", "barrier", ("x_full", "c_full"))
RELEASE = Op("cta", "barrier", ("c_empty",))
NEXT = (Op("centroids", "cp.async", ("C",), 1), Op("cta", "cp.commit"))
MMA = (Op("dot", "wgmma.fence"), Op("dot", "wgmma", ("X", "C", "acc")),
       Op("dot", "wgmma.commit"), Op("dot", "wgmma.wait"))
REDUCE = Op("dot", "reduce", ("acc", "sq"))


def expand(operations):
    table = {"wait0": (Op("cta", "cp.wait"),), "wait1": (Op("cta", "cp.wait", (), 1),),
             "prefetch": NEXT, "issue": MMA[:2], "commit": MMA[2:3], "drain": MMA[3:],
             "norms": (Op("dot", "load.norms", ("sq",)),), "reduce": (REDUCE,)}
    body = []
    for item in operations:
        if item == "sync":
            body.append(RELEASE if MMA[-1] in body else SYNC)
        else:
            require(item in table, "LEGACY", "pipeline", item, "unsupported")
            body.extend(table[item])
    return tuple(body)


def migrate(old):
    """One-way front end for the three historical schedules, independent of identity."""
    require((old["version"], old["target"], old["op"], tuple(old["shape"]), tuple(old["types"]),
             old["tile"], old["roles"], old["shared"], old["mma"]["kind"], old["mma"]["acc"]) ==
            ("0.1", "sm_90a", "euclidean_assign", SHAPE, TYPES, [128, 128, 16],
             {"copy": [0, 1], "compute": [0, 1]},
             {"x": 1, "c": 2, "align": 1024, "swizzle": 128}, "wgmma.ss", "f32")
            and old["prologue"] in ("split", "joint"),
            "LEGACY", "schedule", "outside v0.1 migration domain", "unsupported")
    body = expand(old["pipeline"])
    e, a = old["epilogue"], old["mma"]
    return assign(depth=2, x_warps=ALL, c_warps=ALL, separate_commit=old["prologue"] == "split",
                  transfer=old["transfer"], math=Math(a["kind"], (64, 128, 16), a["first"], a["predicate"]),
                  epilogue=Epilogue(**{**e, "shuffle": tuple(e["shuffle"])}), body=tuple(body))


def structural(depth):
    """Native witness. Two disjoint copy groups, both subsequently execute WGMMA."""
    prefix = (Op("cta", "cp.wait"), SYNC)
    body = prefix + MMA + (RELEASE, REDUCE) + NEXT if depth == 1 else prefix + NEXT + MMA + (REDUCE,)
    return assign(depth=depth, x_warps=ALL[:4], c_warps=ALL[4:], separate_commit=True,
                  transfer="linear_bf16", math=Math("wgmma.ss", (64, 128, 16), "overwrite", "immediate"),
                  epilogue=Epilogue("inline", "fmaf", "pair", (1, 2), "select", 0), body=body)


def tma_schedule(depth=3):
    """Fig. 3 style handoff using Hopper TMA, not the Blackwell TMEM operation."""
    p = structural(depth)
    views = tuple(replace(v, offset=v.offset+1024) for v in p.views)
    roles = (p.roles[0], Role("points", (0,)), Role("centroids", (1,)), p.roles[3])
    barriers = tuple(replace(b, effect="publish") if b.name == "c_full" else b for b in p.barriers)
    prologue = (Op("cta", "mbarrier.init", ("x_full", "c_full"), 1),
                Op("points", "tma.load", ("X", "x_full"))) + tuple(
                    Op("centroids", "tma.load", ("C", "c_full"), i) for i in range(depth-1)
                ) + (Op("dot", "mbarrier.wait", ("x_full",)),)
    body = (Op("centroids", "tma.load", ("C", "c_full"), depth-1),
            Op("dot", "mbarrier.wait", ("c_full",)), Op("dot", "fence.proxy")) + MMA + (RELEASE, REDUCE)
    return replace(p, pool=replace(p.pool, capacity=p.pool.capacity+1024), views=views,
                   roles=roles, transfer="tma2d", barriers=barriers, prologue=prologue, body=body)

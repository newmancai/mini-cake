"""Pre-NVCC, fail closed on unsupported operations. No CUDA text is accepted."""
from .ir import Program, require
from .contracts import Operand, Rotation
from .schedules import SHAPE, TYPES, ALL


def unique(items, where):
    table = {i.name: i for i in items}
    require(len(items) == len(table) and all(table), "NAME", where, "empty or duplicate identifier")
    return table


def resources(p):
    require(type(p) is Program, "TYPE", "root", "expected Program")
    require((p.version, p.target) == ("core-1", "sm_90a"), "TARGET", "target",
            "only SM90a is implemented", "unsupported")
    require(p.shape == SHAPE, "SHAPE", "contract", "fixed Assign shape", "unsupported")
    require(p.types == TYPES, "TYPE", "contract", "two BF16 operands, FP32 norms, i32 labels")
    e = p.epilogue
    require(e.shuffle in ((1, 2), (2, 1)) and e.initial_index in (0, p.shape[2]),
            "ARGMIN", "epilogue", "cover four-lane reduction and legal initial index")
    b, n, k, d = p.shape
    require(p.transfer != "tma3d", "TRANSFER", "load", "use a shape binding", "unsupported")
    return dict(check_resources(p,d), grid=(n//128,b,1), iterations=k//128)


def check_resources(p, width):
    """SM90a SW128 two-input contraction, after resolving each view's byte extent."""
    require(width in (64,128), "SLABS", "storage", "one or two SW128 slabs")
    roles = unique(p.roles, "roles")
    for name, role in roles.items():
        warps = role.warps
        require(warps and warps == tuple(sorted(set(warps))) and set(warps) <= set(ALL),
                "WARPS", name, "nonempty distinct ordered physical warps in [0,7]")
    pool = p.pool
    require(pool.space == "smem", "SPACE", pool.name, "Hopper shared memory only", "unsupported")
    require(pool.name and pool.alignment == 1024 and 0 < pool.capacity <= 227328,
            "POOL", pool.name, "1024-byte alignment and at most 227328 B dynamic SMEM")
    require(p.transfer in ("linear_vec", "linear_bf16", "slab32", "tma2d", "tma3d"), "TRANSFER", "load",
            p.transfer, "unsupported")
    math = p.math
    require((math.instruction, math.tile) == ("wgmma.ss", (64, 128, 16)),
            "INSTRUCTION", "math", "SM90a m64n128k16 SS only", "unsupported")
    frag = p.accumulator
    require(frag.owner in roles and roles[frag.owner].warps == ALL and
            frag.shape == math.tile[:2] and frag.dtype == "f32" and frag.name,
            "FRAGMENT", frag.name, "two aligned full warpgroups with FP32 m64n128")
    views = unique(p.views, "views")
    pipes = unique(p.pipelines, "pipelines")
    barriers = unique(p.barriers, "barriers")
    require(set(views) == {"X", "C"} and len(pipes) == 2 and frag.name not in views,
            "BINDINGS", "program", "expected X and C, independent pipelines, distinct accumulator")
    for name, v in views.items():
        require(v.pool == pool.name and v.source == name.lower() and
                v.shape == (128, width) and v.dtype == "bf16", "VIEW", name, "wrong physical BF16 tile")
        require(v.producer in roles and v.consumer == frag.owner, "OWNER", name, "missing producer or wrong consumer")
        w = roles[v.producer].warps
        require(len(w) in ((1,) if p.transfer in ("tma2d", "tma3d") else (4, 8)) and
                w == tuple(range(w[0], w[0] + len(w))),
                "PARTITION", name, "one TMA producer warp or 4/8 contiguous copy warps", "unsupported")
        require(v.swizzle == 128 and v.offset >= 0 and v.offset % pool.alignment == 0,
                "LAYOUT", name, "SW128, nonnegative aligned byte offset")
        require(v.pipeline in pipes and pipes[v.pipeline].buffer == name and
                pipes[v.pipeline].depth == v.stages and v.stages >= 1,
                "PIPELINE", name, "buffer, pipeline and physical stage count must agree")
        require((v.lifetime, v.stages) == ("cta", 1) if name == "X" else v.lifetime == "iteration",
                "LIFETIME", name, "X is retained for the CTA, C rotates by iteration")
    used = set()
    for b in barriers.values():
        require(b.pipeline in pipes and b.participants in roles and b.scope == "cta" and
                roles[b.participants].warps == ALL, "SCOPE", b.name, "all CTA warps must participate")
        v = views[pipes[b.pipeline].buffer]
        require((b.producer, b.consumer) == (v.producer, v.consumer), "HANDOFF", b.name,
                "barrier endpoints differ from view")
        used.update((b.producer, b.consumer, b.participants))
    require(used == roles.keys(), "ROLE", "roles", "unbound or missing role")

    tile_bytes = 128 * width * 2
    slots = {}
    for v in views.values():
        end = v.offset + tile_bytes * v.stages
        require(end <= pool.capacity, "BOUNDS", v.name, f"end {end} > pool {pool.capacity}")
        for slot in range(v.stages):
            at = v.offset + tile_bytes * slot
            for other, old in slots.items():
                require(abs(at - old) >= tile_bytes, "ALIAS", v.name, f"overlap {other}")
            slots[f"{v.name}[{slot}]"] = at
    # WGMMA uses 16-byte units. Check the actual derived commitments against SW128 packing.
    sw = views["X"].swizzle
    desc = dict(stride16=8 * sw // 16, wg_bytes=math.tile[0] * sw,
                half16=128 * sw // 16, inner16=math.tile[2] * 2 // 16)
    for v in views.values():
        Operand(v.shape[0], 128, desc["wg_bytes"], desc["half16"] * 16,
                desc["inner16"] * 16, desc["stride16"] * 16).check(v.source, width)
    return dict(threads=len(ALL) * 32, shared=pool.capacity,
                min_ctas=min(2, 227328 // pool.capacity), slots=slots, descriptor=desc,
                registers=frag.shape[0] * frag.shape[1] // 128, tile_bytes=tile_bytes,
                steps=width // math.tile[2], trace=[])


def verify(p):
    return walk(p, resources(p), p.epilogue.norm)


def walk(p, plan, norm):
    """Execute one CTA's protocol. Logical tile numbers here are always slice-local."""
    views = {v.name: v for v in p.views}
    roles = {r.name: r.warps for r in p.roles}
    barriers = {b.name: b for b in p.barriers}
    pipes = {pipe.name: pipe.buffer for pipe in p.pipelines}
    rings = {v.name: Rotation(v.stages, v.name) for v in p.views}
    copies = [0] * 8
    total = plan["iterations"]
    owner = p.accumulator.owner
    tag = p.accumulator.name
    allowed = {"cp.async", "cp.commit", "cp.wait", "barrier", "wgmma.fence", "wgmma",
               "wgmma.commit", "wgmma.wait", "load.norms", "reduce", "argmin.store"}
    async_pipe = None
    if p.transfer in ("tma2d", "tma3d"):
        from .tma import Handoff
        async_pipe = Handoff(p, plan, views, roles, barriers, pipes)
        allowed.difference_update(("cp.async", "cp.commit", "cp.wait"))
        allowed.update(async_pipe.ops)
    for phase, tile, ops in [("prologue", -1, p.prologue)] + [
            ("body", i, p.body) for i in range(total)] + [("exit", total, p.exit)]:
        state, loaded = "empty", False
        seen = set()
        for pc, op in enumerate(ops):
            kind, args, role = op.kind, op.args, op.role
            loc = f"{phase}[{tile}].op[{pc}]/{role}/{kind}"
            require(kind in allowed, "OP", loc, "unmodeled operation", "unsupported")
            require(role in roles, "ROLE", loc, "unknown role")
            if async_pipe and kind in async_pipe.ops:
                plan["trace"].append(async_pipe.step(op, phase, tile, loc))
                if kind == "tma.load":
                    seen.add(args[0])
                continue
            require(phase == "body" and kind != "argmin.store" or
                    phase == "prologue" and kind in ("cp.async", "cp.commit") or
                    phase == "exit" and kind == "argmin.store", "PHASE", loc, "wrong control region")
            if kind not in ("cp.async", "cp.wait"):
                require(op.index == 0, "INDEX", loc, "unexpected index")
            if kind not in ("cp.async", "barrier", "wgmma", "load.norms", "reduce", "argmin.store"):
                require(not args, "ARGS", loc, "unexpected operands")
            if kind.startswith("wgmma") or kind in ("load.norms", "reduce", "argmin.store"):
                require(role == owner, "OWNER", loc, "must execute on accumulator owner")
            for ring in rings.values():
                ring.at = loc
            event = dict(at=loc)
            if kind == "cp.async":
                require(len(args) == 1 and args[0] in views, "COPY", loc, "unknown view")
                name = args[0]
                v = views[name]
                require(role == v.producer, "OWNER", loc, f"{name} is written by {v.producer}")
                require(name not in seen and (op.index == 0 if phase == "prologue"
                        else name == "C" and op.index == 1), "COPY", loc, "expected initial or next tile")
                seen.add(name)
                t = 0 if phase == "prologue" else tile + 1
                if t < total:
                    rings[name].write(t)
                    for w in roles[role]:
                        copies[w] += plan["tile_bytes"] // 16 // (32 * len(roles[role]))
                    require(max(copies) <= 16, "COPY_BUDGET", loc,
                            "split this transfer group (backend supports 16 copies per thread)", "unsupported")
                    event.update(write=name, slot=t % v.stages, logical=t, epoch=t // v.stages)
                else:
                    event.update(masked=True)
            elif kind in ("cp.commit", "cp.wait"):
                require(roles[role] == ALL, "SCOPE", loc, "uniform group numbering required")
                if kind == "cp.commit":
                    for ring in rings.values():
                        ring.commit()
                    copies = [0] * 8
                else:
                    require(0 <= op.index <= 7, "WAIT", loc, "invalid keep count")
                    for ring in rings.values():
                        ring.wait(op.index)
            elif kind == "barrier":
                require(args and len(set(args)) == len(args), "BARRIER", loc, "missing or duplicate handoff")
                for handoff in args:
                    require(handoff in barriers and barriers[handoff].participants == role,
                            "BARRIER", loc, f"unknown rendezvous or participants for {handoff}")
                    bar = barriers[handoff]
                    if async_pipe:
                        async_pipe.release(bar, state, loc)
                    rings[pipes[bar.pipeline]].sync(bar.effect)
            elif kind == "wgmma.fence":
                require(state == "empty", "FENCE", loc, "unexpected fence")
                state = "fenced"
            elif kind == "wgmma":
                require(args == ("X", "C", tag), "OPERAND", loc, "wrong operand order or fragment")
                require(state == "fenced", "FENCE", loc, "missing fence before WGMMA")
                if async_pipe:
                    async_pipe.consume(tile, loc)
                else:
                    rings["X"].read(0)
                    rings["C"].read(tile)
                event.update(read=["X", "C"], slot=tile % views["C"].stages)
                state = "issued"
            elif kind == "wgmma.commit":
                require(state == "issued", "COMMIT", loc, "no pending WGMMA")
                state = "committed"
            elif kind == "wgmma.wait":
                require(state == "committed", "DRAIN", loc, "wait needs committed WGMMA")
                state = "ready"
                for r in rings.values():
                    r.drain()
            elif kind == "load.norms":
                require(not loaded and args == ("sq",) and norm == "early",
                        "NORMS", loc, "invalid explicit norm load")
                loaded = True
            elif kind == "reduce":
                require(state == "ready" and args == (tag, "sq"), "ACC_USE", loc,
                        "reduce requires drained accumulator and norms")
                require(loaded or norm == "inline", "NORMS", loc, "uninitialized norms")
                state = "reduced"
            elif kind == "argmin.store":
                require(state == "empty" and args == ("labels",), "OUTPUT", loc, "store once to labels")
                state = "stored"
            c = rings["C"]
            if async_pipe:
                event.update(readers=sorted(async_pipe.reading), acc=state)
            else:
                event.update(groups=[c.submitted, c.complete, c.published],
                             active=sorted(c.inflight), unreleased=sorted(c.reading), acc=state)
            plan["trace"].append(event)
        require(not any(copies), "COMMIT", phase, "missing cp.commit")
        if phase == "prologue":
            require(seen == {"X", "C"}, "PRIME", phase, "missing initial transfer")
        elif phase == "body":
            require(seen == {"C"} and state == "reduced", "ITERATION", phase,
                    "need next tile and exactly one reduction")
        else:
            require(state == "stored", "OUTPUT", phase, "missing argmin store")
    if async_pipe:
        async_pipe.finish(total)
    return plan

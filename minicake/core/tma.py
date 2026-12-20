"""Hopper TMA handoff analysis. One full barrier per view slot, one issuing lane per tile."""
from .ir import require


class Handoff:
    ops = {"mbarrier.init", "tma.load", "mbarrier.wait", "fence.proxy"}

    def __init__(self, p, plan, views, roles, bars, pipes):
        self.views, self.roles, self.bars, self.pipes = views, roles, bars, pipes
        self.total, self.size = plan["iterations"], plan["tile_bytes"]
        self.slots = views["C"].stages
        require(self.slots >= 2, "PIPELINE", "C", "TMA overlaps at least two slots", "unsupported")
        self.address = plan["mbarriers"] = {}
        self.pending, self.reading, self.ready = {}, set(), set()
        self.fenced, self.issued, self.consumed = set(), set(), set()
        self.owner = p.accumulator.owner

    def step(self, op, phase, tile, loc):
        kind, args = op.kind, op.args
        event = dict(at=loc)
        if kind == "mbarrier.init":
            require(not self.address and phase == "prologue" and len(self.roles[op.role]) == 8,
                    "INIT", loc, "init must be collective and executed once before TMA")
            require(op.index == 1 and len(args) == len(set(args)) == 2, "ARRIVAL", loc,
                    "one elected producer per transaction barrier for X and C")
            offset = 0
            for name in args:
                bar = self.bars.get(name)
                require(bar and bar.participants == op.role and bar.effect == "publish",
                        "HANDOFF", loc, f"invalid full edge {name}")
                depth = self.views[self.pipes[bar.pipeline]].stages
                self.address[name] = list(range(offset, offset+8*depth, 8))
                offset += 8*depth
            require(offset <= min(v.offset for v in self.views.values()), "ALIAS",
                    loc, "mbarrier storage overlaps tile data")
            event.update(offsets=self.address, init_count=1)
        elif kind == "fence.proxy":
            require(not args and op.index == 0 and op.role == self.owner and phase == "body"
                    and ("C",tile) in self.ready and tile not in self.fenced,
                    "PROXY", loc, "consumer fence after acquiring this stage")
            self.fenced.add(tile)
        elif kind == "tma.load":
            require(len(args) == 2 and args[0] in self.views and args[1] in self.address,
                    "INIT", loc, "expected view and initialized completion barrier")
            view, edge = args
            v = self.views[view]
            bar = self.bars[edge]
            require(bar.producer == op.role and bar.pipeline == v.pipeline,
                    "HANDOFF", loc, f"{view} does not use {edge} or has wrong producer")
            require((phase == "prologue" and 0 <= op.index < (1 if view=="X" else self.slots-1))
                    or (phase == "body" and view == "C" and op.index == self.slots-1),
                    "LOOKAHEAD", loc, "prime depth-1 slots, then refill the remaining slot")
            t = op.index if phase == "prologue" else tile + op.index
            slot = t % v.stages
            if t >= self.total:
                return dict(at=loc, masked=True)
            require((view,t) not in self.issued and (edge,slot) not in self.pending,
                    "OVERWRITE", loc, "second arrival on the same pending phase")
            require(view != "C" or slot not in self.reading, "REUSE", loc,
                    f"write to slot {slot} before CTA release")
            self.issued.add((view,t))
            self.pending[edge,slot] = t
            event.update(write=view, logical=t, slot=slot, barrier=self.address[edge][slot],
                         phase=(t//v.stages)&1, tx_bytes=self.size)
        else:
            require(len(args) == 1 and args[0] in self.address and op.index == 0 and op.role == self.owner,
                    "WAIT", loc, "expected a declared full edge on all consuming warps")
            edge = args[0]
            view = self.pipes[self.bars[edge].pipeline]
            require(phase == ("prologue" if view == "X" else "body"),
                    "PHASE", loc, "one X wait then one C wait per iteration")
            t = 0 if view == "X" else tile
            depth = self.views[view].stages
            slot = t % depth
            require(self.pending.get((edge,slot)) == t, "READY", loc,
                    f"{view} slot {slot} needs tile {t}, no matching TMA transaction")
            del self.pending[edge,slot]
            self.ready.add((view,t))
            event.update(acquire=view, slot=slot, barrier=self.address[edge][slot], phase=(t//depth)&1)
        return event

    def consume(self, tile, loc):
        require(("X",0) in self.ready and ("C",tile) in self.ready and tile in self.fenced,
                "READY", loc, "both operands must be acquired and fenced")
        self.reading.add(tile % self.slots)
        self.consumed.add(tile)

    def release(self, bar, state, loc):
        require(bar.effect == "release" and self.pipes[bar.pipeline] == "C"
                and state in ("ready","reduced") and self.reading, "RELEASE", loc,
                "CTA release must follow WGMMA drain")
        self.reading.clear()

    def finish(self, total):
        require(not self.pending and not self.reading and len(self.consumed) == total,
                "RETIRE", "exit", "pending transaction, live reader or missing use")

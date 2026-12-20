"""Shared contracts for native SM90a lowering and partial CUDA evidence."""
from dataclasses import dataclass
from .ir import require


def check_swizzle(row, stride, where):
    require((row, stride) == (128, 1024), "SWIZZLE", where,
            f"SW128 row/stride must be 128/1024 B, got {row}/{stride}")


@dataclass(frozen=True)
class Operand:
    rows: int
    slab_rows: int
    wg_step: int
    half_step: int
    inner_step: int
    stride: int

    def check(self, role, width=128):
        """Compare the producer's packed 64-column slabs to the consumer descriptor."""
        check_swizzle(128, self.stride, role)
        for wg in range(self.rows // 64 if role == "x" else 1):
            for k in range(width//16):
                address = wg * self.wg_step + (k // 4) * self.half_step + (k % 4) * self.inner_step
                block, row = divmod(wg * 64, self.slab_rows)
                expected = ((width//64 * block + k // 4) * self.slab_rows + row) * 128 + (k % 4) * 32
                where = f"{role}/warpgroup[{wg}]/k[{k}]"
                end = address + 63 * 128 + 32
                require(0 <= address and end <= self.rows * width * 2, "BOUNDS", where,
                        f"operand end {end} exceeds {self.rows * width * 2} bytes")
                require(address == expected, "ADDRESS", where,
                        f"consumer uses {address} B, producer placed tile at {expected} B")


class Rotation:
    """Events are per-CTA projections. Every thread executes the same commit/wait stream."""
    def __init__(self, depth, name="shared"):
        self.depth, self.name = depth, name
        self.submitted = self.complete = self.published = 0
        self.live = {}            # slot -> (logical tile, cp.async group)
        self.reading = set()      # group needs a collective release
        self.inflight = set()     # WGMMA still reads this slot
        self.at = "history"

    def write(self, tile):
        slot = tile % self.depth
        where = f"{self.at}/{self.name}/tile[{tile}]/slot[{slot}]"
        require(slot not in self.reading and slot not in self.inflight,
                "REUSE", where, "overwrite before reader drain and CTA release")
        old = self.live.get(slot)
        require(not old or old[1] <= self.published, "OVERWRITE", where,
                "overlapping unpublished transfers")
        self.live[slot] = (tile, self.submitted + 1)

    def commit(self):
        self.submitted += 1
        require(self.submitted - self.complete <= 8, "GROUP_LIMIT", self.at, "too many copy groups")

    def wait(self, keep):
        self.complete = max(self.complete, self.submitted - keep)

    def sync(self, effect="both"):
        if effect in ("publish", "both"):
            self.published = self.complete
        if effect in ("release", "both"):
            self.reading.intersection_update(self.inflight)

    def read(self, tile):
        slot = tile % self.depth
        tag, group = self.live.get(slot, (-1, -1))
        require(tag == tile and group <= self.published, "READY",
                f"{self.at}/{self.name}/tile[{tile}]/slot[{slot}]",
                f"read needs tile {tile}, slot contains {tag}, group {group}, CTA sees through {self.published}")
        self.reading.add(slot)
        self.inflight.add(slot)

    def drain(self):
        self.inflight.clear()

"""The calibrated launch ABI, integer and floating oracles, and paired timers."""

import ctypes as ct
from time import perf_counter_ns

import torch

from minicake.runtime.portfolio import inputs
from minicake_host import stream_handle

LIMIT = 4 << 20


def sample(q, seed, *, integer=False):
    b, n, k, d = q
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def tensor(m):
        size = (b, m, d)
        if integer:
            return torch.randint(
                -3, 4, size, generator=gen, device="cuda", dtype=torch.int32
            ).bfloat16()
        return torch.randn(size, generator=gen, device="cuda", dtype=torch.bfloat16)

    x, c = tensor(n), tensor(k)
    if integer and k > 1:
        c[:, -1].copy_(c[:, 0])
        x[:, 0].copy_(c[:, 0])
    return (
        x,
        c,
        x.float().square().sum(-1),
        c.float().square().sum(-1),
        torch.empty((b, n), device="cuda", dtype=torch.int32),
    )


def oracle(x, c):
    # Exact BF16 operands converted to double, independent of kernel row norms.
    y = c.double()
    sq = y.square().sum(-1)[:, None]
    parts = []
    for chunk in x.split(4096, dim=1):
        dist = torch.baddbmm(sq, chunk.double(), y.transpose(1, 2), alpha=-2)
        parts.append(dist.argmin(-1).int())
    return torch.cat(parts, dim=1)


def compare(x, c, y, exact, *, integer=False):
    if y.shape != exact.shape or y.dtype != torch.int32:
        raise AssertionError("invalid output format")
    if y.amin().item() < 0 or y.amax().item() >= c.size(1):
        raise AssertionError("invalid centroid id or missing write")
    row, point = torch.where(y != exact)
    diff = row.numel()
    if not diff:
        return dict(different=0, unacceptable=0, max_relative=0.0)
    if integer:
        raise AssertionError(f"{diff} mismatches on exact-integer tie corpus")
    values = x[row, point].double()

    def distance(index):
        return (values - c[row, index[row, point].long()].double()).square().sum(-1)

    best, got = distance(exact), distance(y)
    error = (got - best) / best.clamp_min(1.0)
    invalid = int((error > 1e-5).sum())
    if invalid or not bool(torch.isfinite(error).all()):
        raise AssertionError((diff, invalid, error.max().item()))
    return dict(different=diff, unacceptable=invalid, max_relative=error.max().item())


class FixedHost:
    def __init__(self, api, plan):
        self.plan = plan
        self._scratch = api._scratch

    def __call__(self, x, c, *, c_sq, out):
        key, ptr = inputs(x, c, c_sq, out)
        device, q = key
        plan = self.plan
        if key != plan.key:
            raise ValueError("wrong fixed device or shape")
        stream = stream_handle(device)
        f, p, need = plan.fn, plan.parts, plan.need
        if plan.tma:
            buf = self._scratch(device, stream, need) if need else None
            maps = ct.create_string_buffer(319)
            args = (
                *ptr,
                buf.data_ptr() if need else None,
                *q,
                p,
                need,
                (ct.addressof(maps) + 63) & ~63,
            )
            rc = f(*args, None, 1)
            if not rc:
                rc = f(*args, stream, 0)
        elif p == 1:
            rc = f(*ptr, *q, stream, -1, 0)
        else:
            buf = self._scratch(device, stream, need)
            rc = f(*ptr, buf.data_ptr(), *q[:3], p, need, stream, 0)
        if rc:
            raise RuntimeError(f"Assign launch failed {rc}")
        return out


class FixedAssign(FixedHost):
    def __call__(self, x, c, *, c_sq=None, out):
        if c_sq is None:
            raise ValueError("expected precomputed norms")
        return super().__call__(x, c, c_sq=c_sq, out=out)


def wall(fn, batches, repeats):
    start = perf_counter_ns()
    for j in range(repeats):
        x, c, sq, y = batches[j & 1]
        fn(x, c, c_sq=sq, out=y)
    torch.cuda.synchronize()
    return (perf_counter_ns() - start) / (1000 * repeats)


def capture(fn, count):
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    try:
        for _ in range(count):
            fn()
    finally:
        g.capture_end()
    return g


def measure(graphs, count, samples, rng):
    n = len(graphs)
    clocks = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    for e in clocks:
        e.record()
    for _ in range(2):
        for g in graphs:
            g.replay()
    times = [[] for _ in graphs]
    orders = []
    for _ in range(samples // 2):
        order = rng.sample(range(n), n)
        for seq in (order, order[::-1]):
            orders.append(seq)
            clocks[0].record()
            for j, i in enumerate(seq):
                graphs[i].replay()
                clocks[j + 1].record()
            clocks[-1].synchronize()
            for j, i in enumerate(seq):
                times[i].append(round(clocks[j].elapsed_time(clocks[j + 1]) * 1e3 / count, 6))
    return times, orders


def data(q, seed):
    sets = []
    for j in (0, 1):
        x, c, _, sq, y = sample(q, seed + j, integer=True)
        sets.append((x, c, sq, y))
    return sets


def timing(fns, batches, repeat, samples, rng):
    for op in fns:
        for x, c, sq, y in batches:
            op(x, c, c_sq=sq, out=y)
    torch.cuda.synchronize()
    order = []
    times = [[] for _ in fns]
    for _ in range(samples // 2):
        seq = rng.sample(range(len(fns)), len(fns))
        for ids in [seq, seq[::-1]]:
            order.append(ids)
            for i in ids:
                times[i].append(round(wall(fns[i], batches, repeat), 6))
    return dict(order=order, repeat=repeat, us=times)


def check_live(fns, batches, truth):
    for (x, c, sq, y), target in zip(batches, truth):
        flags = []
        for op in fns:
            y.fill_(-1)
            flags.append(torch.eq(op(x, c, c_sq=sq, out=y), target).all())
        assert all(torch.stack(flags).tolist())


def graph_trial(ops, batch, target, reps, count, rng):
    y = batch[-1]
    graphs = []
    flags = []
    for op in ops:
        y.fill_(-1)
        flags.append(torch.eq(op(), target).all())
        g = capture(op, reps)
        y.fill_(-1)
        g.replay()
        flags.append(torch.eq(y, target).all())
        graphs.append(g)
    assert all(torch.stack(flags).tolist())
    t, order = measure(graphs, reps, count, rng)
    return dict(us=t, order=order, repeat=reps)


def repeats(q):
    b, n, k, d = q
    return 2 if b * n * k * d > 16_000_000_000 else 5 if b * n * k * d > 4_000_000_000 else 12


def candidates(q):
    b, n, k, d = q
    names = ("cp", "tma2", "tma3") if d <= 128 else ("slab2", "slab3")
    return [
        f"{f}/{p}"
        for p in (1, 2, 4, 8)
        if p == 1 or p <= (k + 127) // 128 and 8 * b * n * p <= LIMIT
        for f in names
    ]


def keys_for(q):
    return candidates(q) + (["one/1"] if q[2] <= 128 else [])

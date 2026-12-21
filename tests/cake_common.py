"""Shared H200 contract used by preflight, fitting and frozen replay."""
import json
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter
import torch
from .cake_reference import SPEC, baseline

OUT = Path("results/cake")
OUT.mkdir(parents=True, exist_ok=True)
LIMIT = 4 << 20
NODE = os.environ.get("MC_RUN","runA")
CASES = SPEC["cases"]


def monitor():
    return subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,clocks.current.sm,power.draw",
        "--format=csv,noheader,nounits"], text=True).strip()


def preflight():
    status = monitor()
    uuid, busy, used, *_ = status.split(", ")
    if int(busy) > 0 or int(used) > 128:
        raise RuntimeError(f"Choose a free GPU before benchmarking: {status}")
    assert torch.cuda.device_count() == 1
    dev = torch.cuda.get_device_properties(0)
    assert "H200" in dev.name and dev.multi_processor_count == 132 and (dev.major, dev.minor) == (9, 0)
    assert str(dev.uuid) == uuid.removeprefix("GPU-")
    torch.backends.cuda.matmul.allow_tf32 = False
    return dict(node=NODE, start=status, device=dev.name, sm=dev.multi_processor_count,
                l2=dev.L2_cache_size, torch=torch.__version__, cuda=torch.version.cuda)


def sample(q, seed, *, integer=False):
    b, n, k, d = q
    gen = torch.Generator(device="cuda").manual_seed(seed)
    def tensor(m):
        size = (b, m, d)
        if integer:
            return torch.randint(-3, 4, size, generator=gen, device="cuda", dtype=torch.int32).bfloat16()
        return torch.randn(size, generator=gen, device="cuda", dtype=torch.bfloat16)
    x, c = tensor(n), tensor(k)
    if integer and k > 1:
        c[:, -1].copy_(c[:, 0])
        x[:, 0].copy_(c[:, 0])
    return x, c, x.float().square().sum(-1), c.float().square().sum(-1), torch.empty(
        (b, n), device="cuda", dtype=torch.int32)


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


if __name__ == "__main__":
    meta = preflight()
    print(meta, flush=True)
    run = baseline()
    t = perf_counter()
    rows = []
    for i, case in enumerate(CASES):
        x, c, xsq, csq, out = sample(case["q"], case["seed"], integer=True)
        out.fill_(-1)
        labels, cfg = run(x, c, xsq, csq, out=out)
        check = compare(x, c, labels, oracle(x, c), integer=True)
        rows.append(dict(shape=case["q"], seed=case["seed"], check=check, cfg=cfg))
        if i % 16 == 0:
            print(i, round(perf_counter() - t, 2), flush=True)
    meta.update(rows=rows, end=monitor(), seconds=perf_counter() - t)
    (OUT / "reference.json").write_text(json.dumps(meta))
    print("PASS pinned expert reference", len(rows))

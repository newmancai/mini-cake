"""Reproduce H200 shared-memory limits in the pinned, unmodified FlashLib comparator.

Run from a FlashLib checkout with an idle H200 visible. No Mini Cake code required.
One argument: --baseline /path/to/flash_kmeans_triton_h200.py
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import triton
from triton.runtime.errors import OutOfResources


PIN = "b451fbba737458dc235bff2af026c666e2782e05e84b530dbcf3d2e54d436596"
DEFAULT = Path("cake_exports/kmeans/benchmarks/flash_kmeans_triton_h200.py")


def case_list():
    for b in (1, 2):
        for n in ((65535, 65536, 65537) if b == 1 else (65535, 65536)):
            for k in (64, 65):
                for d in (256, 272, 496, 512):
                    yield b, n, k, d


def reference(x, c):
    centers = c.double()
    norms = centers.square().sum(-1)[:, None, :]
    labels = []
    for chunk in x.split(2048, dim=1):
        score = norms - 2 * torch.bmm(chunk.double(), centers.transpose(1, 2))
        labels.append(score.argmin(-1).int())
    return torch.cat(labels, dim=1)


def probe(module, shape, seed):
    b, n, k, d = shape
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def values(rows):
        return torch.randint(-3, 4, (b, rows, d), device="cuda", generator=rng,
                             dtype=torch.int32).bfloat16()

    x, c = values(n), values(k)
    c[:, -1].copy_(c[:, 0])
    x[:, 0].copy_(c[:, 0])
    x_sq = x.float().square().sum(-1)
    c_sq = c.float().square().sum(-1)
    out = torch.full((b, n), -1, dtype=torch.int32, device="cuda")
    config = module.h200_small_d_config(n, k, d, x.dtype)
    row = {"q": shape, "seed": seed, "config": config}
    try:
        result, actual = module.euclid_assign_triton_h200(x, c, x_sq, c_sq, out=out)
        torch.cuda.synchronize()
    except OutOfResources as exc:
        row.update(status="OutOfResources", message=str(exc))
        return row
    if config != actual:
        raise RuntimeError("Reported configuration differs from the one used")
    different = int((result != reference(x, c)).sum().item())
    row.update(status="ok" if different == 0 else "mismatch", different=different)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT)
    args = parser.parse_args()
    path = args.baseline.resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PIN:
        raise RuntimeError(f"Unexpected comparator SHA-256: {digest}")
    spec = importlib.util.spec_from_file_location("flash_kmeans_triton_h200", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    props = torch.cuda.get_device_properties(0)
    if props.name != "NVIDIA H200" or props.multi_processor_count != 132:
        raise RuntimeError("This reproducer targets a 132-SM H200")
    rows = [probe(module, q, 91430000 + i) for i, q in enumerate(case_list())]
    print(json.dumps(dict(
        gpu=props.name, sm=props.multi_processor_count, torch=torch.__version__,
        cuda=torch.version.cuda, triton=triton.__version__, source=digest,
        dtype="bfloat16", rows=rows, failed=sum(r["status"]=="OutOfResources" for r in rows),
        wrong=sum(r["status"]=="mismatch" for r in rows)), separators=(",", ":")))
    if any(r["status"] == "mismatch" for r in rows):
        raise RuntimeError("At least one completed row had a label mismatch")


if __name__ == "__main__":
    main()

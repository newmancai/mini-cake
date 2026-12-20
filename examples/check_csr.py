"""Independent CSR check for the optional weighted reduction templates."""

import torch

from minicake.ops import csr
from minicake.runtime import Session


def main():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H200":
        raise RuntimeError("Select one H200 with CUDA_VISIBLE_DEVICES")
    session = Session()
    rng = torch.Generator(device="cuda").manual_seed(92133)
    cases = ((0, 1, 2, 3, 37, 0), (128, 0, 33, 64, 1, 256, 511, 32))
    checks = 0
    for lengths in cases:
        total = sum(lengths)
        n = 257
        index = torch.randint(n, (total,), device="cuda", dtype=torch.int32, generator=rng)
        w = torch.randint(
            -3, 4, (total,), device="cuda", dtype=torch.int32, generator=rng
        ).bfloat16()
        x = torch.randint(
            -3, 4, (n, 128), device="cuda", dtype=torch.int32, generator=rng
        ).bfloat16()
        products = w.cpu().double()[:, None] * x.cpu().double()[index.cpu().long()]
        expected = torch.stack([part.sum(0) for part in products.split(lengths)]).float()
        for mode in ("direct", "packed"):
            program = csr.Program(lengths, n, mode)
            indices = index.clone()
            op = session.prepare(program, indices, w, x)
            if op.plan["prepare"] != (mode == "packed" and total >= 24 * len(lengths)):
                raise AssertionError("Wrong topology-preparation decision")
            indices[0] = n
            if not torch.equal(op().cpu(), expected):
                raise AssertionError(f"Incorrect output from {mode}")
            try:
                session.prepare(program, indices, w, x)
            except ValueError:
                checks += 1
            else:
                raise AssertionError("Out-of-range column was accepted")
    print(f"Verified {checks} CSR programs, including empty rows and immutable topology")


if __name__ == "__main__":
    main()

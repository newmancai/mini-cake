"""Read a separate, version-checked FlashLib benchmark checkout on explicit request."""

import hashlib
import json
from pathlib import Path
import types

FILES = {
    "flash_kmeans_triton_h200.py": "b451fbba737458dc235bff2af026c666e2782e05e84b530dbcf3d2e54d436596",
    "source_shape_records.json": "622ba30af41314dfc1d31f83e7dee78709cd72ff10bd6f398eb16965664858f0",
    "expected_routes.json": "12e77943b55a08124ea1b88e1c33cc76db4f685d5fc98901ad29e0e007bbc975",
}


def checked(root, name):
    path = Path(root) / "cake_exports" / "kmeans" / "benchmarks" / name
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}. See docs/reproduce.md for the revision.")
    return path, content


def public_cases(root):
    shapes = json.loads(checked(root, "source_shape_records.json")[1])
    ordering = json.loads(checked(root, "expected_routes.json")[1])
    index = {row["label"]: row["params"] for row in shapes}
    cases = []
    for row in ordering:
        label = row["shape"]
        params = index[label]
        if params["dtype"] != "bfloat16":
            raise ValueError("Unsupported public input type")
        cases.append(dict(name=label, q=tuple(params[k] for k in "BNKD"), seed=params["seed"]))
    if len(cases) != 124 or len({x["q"] for x in cases}) != 123:
        raise ValueError("Unexpected public workload")
    return cases


def comparator(root):
    # Compile precisely the bytes just checked. Avoid importing a stale .pyc file.
    path, source = checked(root, "flash_kmeans_triton_h200.py")
    module = types.ModuleType("flash_kmeans_triton_h200")
    module.__file__ = str(path.resolve())
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.euclid_assign_triton_h200

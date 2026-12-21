"""Recompute selected technical report results. No GPU, no upstream imports."""

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import geometric_mean
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def require(result, message):
    if not result:
        raise ValueError(message)


def verify_local():
    sys.path.insert(0, str(ROOT))
    from minicake import Finding, lower, verify
    from minicake.ops import assign
    from minicake_evolve.pricing import rank
    from tools.replay import cohorts, read, records
    from tools.trajectories import load_index, score, select

    q = tuple(cohorts()["main"][67][:4])
    schedule = assign.tma(3)
    cases = [
        ((1, 128, 128, 64), 1, 65, 0, "295a1e5c99"),
        ((2, 129, 1025, 128), 4, 129, 8256, "3c17856a12"),
        (q, 4, 129, 90112, "3c17856a12"),
    ]
    for shape, parts, smem, workspace, digest in cases:
        program = assign.bind(schedule, shape, parts)
        info = verify(program)
        require(info["smem_bytes"] == smem * 1024, "SMEM mismatch")
        require(info["workspace"] == workspace, "Split workspace mismatch")
        require(lower(program).digest.startswith(digest), "Module identity changed")
    ops = tuple(op for op in schedule.loop.body if op.kind != "mbarrier.wait")
    broken = replace(schedule, loop=replace(schedule.loop, body=ops))
    try:
        verify(assign.bind(broken, q, 4))
    except Finding as problem:
        require(
            problem.code == "PROXY"
            and problem.dump()["where"] == "body[0].op[1]/dot/fence.proxy",
            "Changed rejection",
        )
    else:
        raise ValueError("Missing wait was accepted")

    prices = rank(q, 132, "NVIDIA H200", mode="live")
    require([c.code for c in prices[:2]] == ["cp/8", "cp/4"], "Live ordering changed")
    require(round(prices[1].us - prices[0].us, 4) == 0.0024, "Live margin")
    require(
        rank(q, 132, "NVIDIA H200", mode="graph")[0].code == "tma3/4", "Graph ordering"
    )
    print("Three bindings, missing wait and both rankings for shape #67 verified.")

    warm = records("warm.csv", ("main", "low"))
    replication = json.loads(read("replication.json"))
    new_by_device = []
    persistent = []
    for run, expected in zip("AB", [(1148, 126, 5, 1), (1145, 127, 6, 2)]):
        rows = warm["main", run]

        def misses(label):
            return {
                int(r["index"])
                for r in rows
                if float(r["live_" + label + "_us"]) / float(r["live_best_us"]) > 1.10
            }

        old, new = misses("old"), misses("new")
        new_by_device.append(new - old)
        persistent.append(new & old)
        cells = (
            len(rows) - len(old | new),
            len(old - new),
            len(new - old),
            len(old & new),
        )
        require(cells == expected, "Unexpected paired table")
        ratios = [float(r["live_old_us"]) / float(r["live_new_us"]) for r in rows]
        print(
            f"Device {run}, stable / resolved / new / persistent {cells}, speed {geometric_mean(ratios):.6f}"
        )
        for key, count in (("old", 3810), ("new", 3810), ("all", 10841)):
            a, b = [replication[run][f"screen-{key}-{c}"] for c in ("empty", "cached")]
            require(count == a["candidates"] == b["candidates"], "Screen budget")
            print(
                f"  {key:3} {count:5}  gap={(a['gap'] - 1) * 100:.3f}%  seconds={a['seconds']:.2f}/{b['seconds']:.2f}"
            )
    both = set.intersection(*new_by_device)
    require(
        both == {43, 53, 169, 344, 1193} and set.intersection(*persistent) == {939},
        "Cross-device intersection",
    )
    for i in sorted(both):
        pair = [warm["main", r][i] for r in "AB"]
        print(
            f"New on both #{i}:",
            *[
                f"{100 * (float(r['live_new_us']) / float(r['live_best_us']) - 1):.2f}%"
                for r in pair
            ],
        )

    for doc in load_index("latest"):
        choices = [
            score(select([r for r in doc["rounds"] if r["elapsed_s"] <= s]))[0]
            for s in (30, 60, 600)
        ]
        print(doc["runner"], "30 / 60 / 600s", *(f"{q:.2%}" for q in choices))
        require(
            math.isclose(choices[-1], doc["final"]["joint"], abs_tol=1e-7),
            "Final score",
        )


def verify_upstream():
    snapshot = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))

    def fetch(item):
        repo = snapshot[item["project"]]
        rev = repo.get("nightly", repo["main"])
        url = f"https://raw.githubusercontent.com/{repo['repo']}/{rev}/{item['path']}"
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        require(
            hashlib.sha256(data).hexdigest() == item["sha256"],
            f"Digest mismatch for {url}",
        )
        return item["id"], data

    with ThreadPoolExecutor(max_workers=4) as pool:
        blobs = dict(pool.map(fetch, snapshot["files"]))
    require(len(blobs) == 12, "Missing snapshot files")
    manifest = json.loads(blobs["km_manifest"])
    routes = json.loads(blobs["km_routes"])
    require(manifest["expected_shape_count"] == len(routes) == 124, "Record count")
    require(manifest["generated_source"]["device_kernel_count"] == 30, "Kernel count")

    def index(name):
        data = json.loads(blobs[name])
        require(data["schema"] == "cake.library_export.v5", "Schema mismatch")
        require(
            data["producer_revision"] == "d28a547564d7bab2f8d5a489414db7ba1b6b63a5",
            "Producer mismatch",
        )
        pairs = {
            (m["role"], json.dumps(m["route"]["form"], sort_keys=True)): m["launch"]
            for m in data["modules"]
        }
        require(len(pairs) == len(data["modules"]), "Duplicate schedule key")
        return pairs

    cuda, cute = index("cuda"), index("cute")
    require((len(cuda), len(cute)) == (136, 124), "Module count")
    require(cute.keys() <= cuda.keys(), "Unmatched CuTe DSL entry")
    require(all(cuda[k] == v for k, v in cute.items()), "Launch disagreement")
    rest = Counter(json.loads(key[1])["kind"] for key in cuda.keys() - cute.keys())
    require(rest == {"moe_sort_coop": 9, "moe_sort_init": 3}, "Unpaired schedules")
    print("12 upstream files verified. FlashLib 30 kernels / 124 records.")
    print("MoE 136 CUDA, 124 CuTe, 124 paired with equal launch metadata.", dict(rest))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError(
            "Python assertions are required by the underlying replay tools"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        action="store_true",
        help="also fetch pinned public files from GitHub",
    )
    args = parser.parse_args()
    verify_local()
    if args.upstream:
        verify_upstream()

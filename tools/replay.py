"""Recompute ratios from numerical summaries. Optionally re-run every synthetic decision."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, median

DATA = Path(__file__).resolve().parents[1] / "data"
DIGESTS = {
    "calibration.json": "9b6560ce4b2b99354663ba65e57142d3faa5d28a6ec4c17a3a236ca5c5ad02c2",
    "cohorts.json": "72016d1ffa9d665ef9519bdad53ecb330929af3baa51fd492078be3ef45fd2bc",
    "warm.csv": "89bce51e96e52090755138d8870dcba79f74d7fc01b430671af4b78ce6b09237",
    "device.csv": "c6aa31e60f9d632aa1a4221e5caa61812c19cd17a7d6e46460938cbaa2c0c3d9",
    "public.csv": "b26db485ae30cfbc56e4c401b608e2637da895f48d1019b9e30540aa5c1c3b24",
    "replication.json": "812bcaafa9d02be91e2a1f5e6ba2930a12c1ccac4f1df63f0221d783e9c346cd",
}
SIZES = dict(main=1280, low=512, device=640, k256=192, control=192, public=124)


def read(name):
    text = (DATA / name).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected data checksum for {name}")
    return text


def key(q):
    b, n, k, d = q[:4]
    return b * ((n + 127) // 128), (k + 127) // 128, d


def cohorts():
    groups = json.loads(read("cohorts.json"))
    assert set(groups) == set(SIZES) - {"public"}
    occupied = set()
    calibration = json.loads(read("calibration.json"))
    assert len(calibration) == 5888 and sum(len(p) for _, p in calibration) == 46010
    for name, values in [("fit", [q for q, _ in calibration]), *groups.items()]:
        keys = {key(q) for q in values}
        assert len(keys) == len(values) == SIZES.get(name, 5888)
        assert not occupied.intersection(keys), name
        occupied.update(keys)
    return groups


def records(file, groups):
    result = defaultdict(list)
    for row in csv.DictReader(read(file).splitlines()):
        group = row["cohort"]
        run = row["run"]
        items = result[group, run]
        assert group in groups and run in ("A", "B")
        assert int(row["index"]) == len(items)
        for field, value in row.items():
            if field.endswith("_us") and value != "":
                assert math.isfinite(float(value)) and float(value) > 0
        items.append(row)
    for group in groups:
        for run in ("A", "B"):
            assert len(result[group, run]) == SIZES[group]
    return result


def previous(q, mode):
    from minicake import Finding
    from minicake.ops.assign.router import select
    from minicake_family.rank import rank

    if q[3] <= 128:
        name, parts, _ = select(q, 132, "NVIDIA H200", mode=mode)
        return f"{name}/{parts}"
    try:
        return rank(q, 132, "NVIDIA H200", mode=mode)[0].code
    except Finding as err:
        if err.code != "UNCALIBRATED":
            raise
        return "slab2/1"


def verify_plans(inputs, warm, device):
    from minicake_evolve.pricing import choose, rank
    from minicake_family.rank import rank as legacy

    shortlist = full = checked = 0
    gpu = (132, "NVIDIA H200")
    for group, cases in inputs.items():
        for i, values in enumerate(cases):
            q = tuple(values[:4])

            def top(mode):
                return choose(q, *gpu, mode=mode).code

            if group in ("main", "low"):
                for mode in ("live", "graph"):
                    code = top(mode)
                    old = previous(q, mode)
                    rows = rank(q, *gpu, mode=mode)
                    assert rows[0].code == code
                    pool = [r.code for r in rows]
                    for run in ("A", "B"):
                        r = warm[group, run][i]
                        assert r[mode + "_new"] == code and r[mode + "_old"] == old, (q, mode, r)
                        assert r[mode + "_best"] in pool
                    if group == "main" and mode == "graph":
                        count = min(3, len(legacy(q, *gpu, mode=mode)))
                        shortlist += count
                        full += len(rows)
                        for run in ("A", "B"):
                            assert warm[group, run][i]["screen_new"] in pool[:count]
            else:
                ref = top("cold" if q[2] <= 128 else "live")
                route = top("cold" if q[2] <= 128 else "graph")
                for run in ("A", "B"):
                    r = device[group, run][i]
                    assert (r["ref"], r["device"]) == (ref, route), (group, i, q)
            checked += 1
    assert (shortlist, full, checked) == (3810, 10841, 2816)
    print(f"Verified {checked} synthetic shapes, {shortlist}/{full} graph trials")


def ratios(rows, a, b):
    return [float(r[a]) / float(r[b]) for r in rows]


def report(check_plans=False):
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run this audit")
    inputs = cohorts()
    warm = records("warm.csv", ("main", "low"))
    cold = records("device.csv", ("device", "k256", "control", "public"))
    public = records("public.csv", ("public",))
    if check_plans:
        verify_plans(inputs, warm, cold)
    for run in ("A", "B"):
        rows = warm["main", run]
        subset = [r for r, q in zip(warm["low", run], inputs["low"]) if q[2] <= 128]
        narrow = [r for r, q in zip(rows, inputs["main"]) if q[3] <= 128]
        assert len(subset) == 384

        def show(label, values):
            print(f"{run}  {label:31} n={len(values):4}  {gm(values):.6f}x")

        show("live previous/new", ratios(rows, "live_old_us", "live_new_us"))
        for role in ("old", "new"):
            gaps = ratios(rows, f"live_{role}_us", "live_best_us")
            print(
                f"{run}  live {role} gap {(gm(gaps) - 1) * 100:.3f}%  >10% {sum(x > 1.1 for x in gaps)}"
            )
        print(
            f"{run}  median plan us "
            + " / ".join(
                f"{median(float(r[k]) for r in rows):.3f}" for k in ("plan_old_us", "plan_new_us")
            )
        )
        show("graph screen / best", ratios(rows, "screen_new_us", "graph_best_us"))
        for mode in ("live", "graph"):
            show(mode + " small K previous/new", ratios(subset, mode + "_old_us", mode + "_new_us"))
        for n in (1, 32):
            show(f"narrow {n} calls previous/new", ratios(narrow, f"call_{n}_old", f"call_{n}_new"))
        cases = public["public", run]
        for lane in ("wall_assign", "wall_raw", "wall_refresh", "span_assign"):
            show(lane + " Triton/new", ratios(cases, lane + "_triton_us", lane + "_new_us"))
        for group in ("device", "k256", "control", "public"):
            rows = cold[group, run]
            show(group + " cold ref/device", ratios(rows, "ref_us", "device_us"))
            for r in rows:
                assert bool(r["triton_us"]) == (r["failure"] == "")
                assert r["failure"] in ("", "OutOfResources")
                assert 0 <= float(r["relative_loss"]) <= 1e-5
            valid = [r for r in rows if r["triton_us"]]
            comp = ratios(valid, "triton_us", "device_us")
            show(group + " cold Triton/device", comp)
            print(
                f"   wins {sum(x > 1 for x in comp)}/{len(comp)}, resource failures {len(rows) - len(comp)}"
            )
    replication = json.loads(read("replication.json"))
    for run in ("A", "B"):
        second = replication[run]
        assert second["warm-group-main"]["rows"] == 1280
        assert second["public-timing-wall"]["rows"] == 124
        for pool in ("new", "old", "all"):
            for state in ("empty", "cached"):
                result = second[f"screen-{pool}-{state}"]
                assert result["candidates"] == (10841 if pool == "all" else 3810)
                assert result["launches"] >= result["calls"] > result["candidates"]
        print(f"{run}  release rerun live speed {second['warm-group-main']['live_speed']:.6f}x")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-plans", action="store_true", help="Run both price models on CPU")
    report(parser.parse_args().check_plans)

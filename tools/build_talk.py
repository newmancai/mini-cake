"""Refresh the offline Chinese talk using only the released CPU code and data."""

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

from minicake import Finding, verify
from minicake.ops import assign
from minicake_evolve.pricing import rank
from minicake_family.rank import rank as legacy

from .replay import cohorts, read, records

PAGE = Path(__file__).resolve().parents[1] / "docs" / "mini-cake.zh-CN.html"
DATA = re.compile(r"(// BEGIN GENERATED DATA\n).*?(// END GENERATED DATA)", re.S)


def example(shape):
    assert shape == (2, 1408, 1472, 128)
    schedule = assign.tma(3)
    fields = ("grid", "threads", "smem_bytes", "slices", "workspace", "launches")
    plans = {}
    for parts in (1, 2, 4, 8):
        info = verify(assign.bind(schedule, shape, parts))
        plans[parts] = {key: info[key] for key in fields}
    body = tuple(op for op in schedule.loop.body if op.kind != "mbarrier.wait")
    broken = replace(schedule, loop=replace(schedule.loop, body=body))
    try:
        verify(assign.bind(broken, shape, 4))
    except Finding as exc:
        assert exc.code == "PROXY"
        return {
            "plans": plans,
            "failure": exc.dump(),
            "ops": [op.kind for op in schedule.loop.body],
        }
    raise AssertionError("The invalid schedule unexpectedly passed verification")


def observation(row, mode):
    def timing(label):
        key = mode + "_" + label
        return [row[key], float(row[key + "_us"])]

    return [timing(label) for label in ("old", "new", "best")]


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )


def dataset():
    shapes = cohorts()["main"]
    timings = records("warm.csv", ("main", "low"))
    replication = json.loads(read("replication.json"))
    gpu = (132, "NVIDIA H200")
    cases = []
    tried = total = 0
    for index, item in enumerate(shapes):
        shape = tuple(item[:4])
        case = {"q": shape}
        for mode in ("live", "graph"):
            choices = rank(shape, *gpu, mode=mode)
            prices = [[choice.code, round(choice.us, 5)] for choice in choices]
            observed = [observation(timings["main", run][index], mode) for run in "AB"]
            for _, chosen, best in observed:
                assert chosen[0] == prices[0][0]
                assert best[0] in {r[0] for r in prices}
            case[mode] = {"prices": prices, "runs": observed}
        budget = min(3, len(legacy(shape, *gpu, mode="graph")))
        case["budget"] = budget
        tried += budget
        pool = case["graph"]["prices"]
        total += len(pool)
        shortlist = [name for name, _ in pool[:budget]]
        for run in "AB":
            winner = timings["main", run][index]["screen_new"]
            assert winner in shortlist
            if index == 67:
                assert len(pool) == 12 and budget == 3
                assert shortlist == ["tma3/4", "tma2/4", "tma2/8"]
                assert winner == shortlist[0]
                assert case["live"]["prices"][0][0] == "cp/8"
            elif index == 344:
                row = timings["main", run][index]
                assert row["live_new"] == "tma2/8" and row["live_best"] == "cp/8"
                assert (
                    1.20 < float(row["live_new_us"]) / float(row["live_best_us"]) < 1.21
                )
        cases.append(encode(case))
    assert (tried, total) == (3810, 10841)
    for run in "AB":
        for pool, size in (("new", tried), ("old", tried), ("all", total)):
            for cache in ("empty", "cached"):
                assert replication[run][f"screen-{pool}-{cache}"]["candidates"] == size
    sample = example(tuple(shapes[67][:4]))
    return (
        "const sample = " + encode(sample) + ";\n"
        "const repeat = " + json.dumps(replication, indent=2) + ";\n"
        "const cases = [\n" + ",\n".join(cases) + "\n];\n"
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for talk generation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail on stale embedded data"
    )
    args = parser.parse_args()
    html = PAGE.read_text(encoding="utf-8")
    data = dataset()
    refreshed, count = DATA.subn(lambda m: m[1] + data + m[2], html)
    if count != 1:
        raise ValueError("Expected a single marked data block")
    if args.check:
        if html != refreshed:
            raise SystemExit("Stale data. Run python -m tools.build_talk")
    else:
        PAGE.write_text(refreshed, encoding="utf-8", newline="\n")
    print(
        "Checked stored H200 timings and rankings for 1,280 shapes in two modes, "
        "split plans and PROXY rejection."
    )


if __name__ == "__main__":
    main()

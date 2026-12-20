"""Measure Mini Cake on one selected, idle H200. Raw JSONL output is opt-in."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median, geometric_mean
import sys
from time import perf_counter, perf_counter_ns

from tools.replay import cohorts
from .reference import comparator, public_cases


GROUPS = {
    "warm": ("main", "low"),
    "first": ("main",),
    "screen": ("main",),
    "public": ("public",),
    "device": ("device", "k256", "control", "public"),
}


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", choices=GROUPS)
    cli.add_argument("--group", help="warm: main/low, device: device/k256/control/public")
    cli.add_argument("--limit", type=int, help="Only run the first N records for a smoke test")
    cli.add_argument("--flashlib", type=Path, help="Path to the pinned FlashLib checkout")
    cli.add_argument("--output", type=Path, help="Write JSON lines to a new file")
    cli.add_argument("--pool", choices=("old", "new", "all"), help="Only for graph screening")
    cli.add_argument("--timing", choices=("wall", "span"), help="Only for the 124 public records")
    cli.add_argument(
        "--reverse", action="store_true", help="Reverse the per-shape device trial order"
    )
    opt = cli.parse_args(argv)
    allowed = GROUPS[opt.experiment]
    opt.group = opt.group or allowed[0]
    if opt.group not in allowed:
        cli.error(f"Expected group in {allowed}")
    if opt.limit is not None and opt.limit <= 0:
        cli.error("Choose a positive limit")
    if opt.group == "public" and opt.flashlib is None:
        cli.error("The public workload requires --flashlib")
    if opt.pool and opt.experiment != "screen":
        cli.error("--pool requires screen")
    if opt.timing and opt.experiment != "public":
        cli.error("--timing requires public")
    if opt.reverse and opt.experiment != "device":
        cli.error("--reverse requires device")
    if opt.flashlib and opt.experiment not in ("device", "public"):
        cli.error("--flashlib is used only by device or public")
    opt.pool = opt.pool or "new"
    opt.timing = opt.timing or "wall"
    return opt


def cases(opt):
    if opt.group == "public":
        data = public_cases(opt.flashlib)
    else:
        data = [dict(q=tuple(q[:4]), seed=q[4]) for q in cohorts()[opt.group]]
    if opt.limit and opt.limit > len(data):
        raise ValueError("Limit exceeds group size")
    return data[: opt.limit]


def screen_scores(q, pool):
    from minicake_family.rank import rank as previous
    from minicake_evolve.pricing import rank

    return (previous if pool == "old" else rank)(q, 132, "NVIDIA H200")


def decisions(q, actors, experiment, pool="new"):
    old, refit, new = actors
    if experiment == "device":
        from examples.device_plan import device_mode

        mode = device_mode(q, 132, "NVIDIA H200")
        live = new.plan(q, "live").code
        return dict(
            q=q,
            live=live,
            mode=mode,
            ref=new.plan(q, "cold" if mode == "cold" else "live").code,
            device=new.plan(q, "live" if mode == "fallback" else mode).code,
        )
    if experiment == "public":
        return dict(live=new.plan(q, "live").code)
    if experiment == "screen":
        # Freeze the order before running any candidate. Keep the score recording
        # independent of the timed host-side ranking below.
        ranked = screen_scores(q, pool)
        return {"pool": pool, "order": [s.code for s in ranked]}
    out = {}
    for mode in ("live", "graph"):
        out[mode] = {
            k: a.plan(q, mode).code for k, a in zip(("old", "refit", "new"), (old, refit, new))
        }
    return out


def run_case(opt, i, item, plan, actors, timer, ref, rng):
    from .common import FixedAssign
    from .measure import warm_case, first_case, screen_case, public_case, device_case

    old, refit, new = actors
    q, seed = item["q"], item["seed"]
    if opt.experiment == "warm":
        return warm_case(q, plan, i, old, new, refit, seed, rng)
    if opt.experiment == "first":
        return first_case(q, i, plan, [old, new], rng)
    if opt.experiment == "screen":
        start = perf_counter_ns()
        scores = screen_scores(q, opt.pool)
        rank_ns = perf_counter_ns() - start
        assert plan["pool"] == opt.pool and [s.code for s in scores] == plan["order"]
        row = screen_case(new, q, i, opt.pool, scores)
        row["rank_ns"] = rank_ns
        return row
    if opt.experiment == "public":
        return public_case(item, plan, ref, new, timer)
    return device_case(opt.group, i, plan, seed, new, ref, FixedAssign, timer, opt.reverse)


def metrics(opt, row, plan):
    if opt.experiment == "warm":
        live = list(map(median, row["live"]["us"]))
        graph = dict(zip(row["keys"], map(median, row["graph"]["us"])))
        old, refit, new = live[-3:]
        best = min(live[:-3])
        return dict(
            live_speed=old / new,
            live_refit=old / refit,
            live_old_gap=old / best,
            live_new_gap=new / best,
            graph_speed=graph[plan["graph"]["old"]] / graph[plan["graph"]["new"]],
        )
    if opt.experiment == "first":
        return {
            f"previous_over_new_{k}": median(v["us"][0]) / median(v["us"][1])
            for k, v in row["trials"].items()
        }
    if opt.experiment == "screen":
        return {}
    if opt.experiment == "public":
        field = "batch_ns" if timer_is_wall(opt) else "span_ns"
        return {
            f"triton_over_new_{k}": median(row[k]["reference"][field])
            / median(row[k]["candidate"][field])
            for k in ("assign", "raw", "refresh")
        }
    times = {k: median(v["span_ns"]) for k, v in zip(row["names"], row["times"])}
    result = dict(ref_over_device=times["ref"] / times["device"])
    if "triton" in times:
        result["triton_over_device"] = times["triton"] / times["device"]
    return result


def timer_is_wall(opt):
    return opt.experiment == "public" and opt.timing == "wall"


def main():
    opt = parse()
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled for benchmark validation")
    items = cases(opt)
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one idle H200")
    import torch
    from minicake.runtime import Session
    from minicake_host.kmeans import KMeansAssign
    from minicake_evolve.runtime import CalibratedAssign
    from .common import LIMIT
    from .activity import Activity

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one H200")
    props = torch.cuda.get_device_properties(0)
    if (props.name, props.multi_processor_count) != ("NVIDIA H200", 132):
        raise RuntimeError("These timings target a 132-SM H200")
    session = Session(limit=LIMIT)
    actors = (
        KMeansAssign(session),
        CalibratedAssign(session, enable_single=False),
        CalibratedAssign(session),
    )
    plans = [decisions(case["q"], actors, opt.experiment, opt.pool) for case in items]
    assert not session._engines and all(not a._plans for a in actors)
    fingerprint = hashlib.sha256(json.dumps([items, plans], sort_keys=True).encode()).hexdigest()
    use_span = opt.experiment == "device" or (opt.experiment == "public" and not timer_is_wall(opt))
    ref = comparator(opt.flashlib) if opt.flashlib else None
    seed = 1000131 if opt.experiment == "first" else (41021000 if opt.group == "main" else 41121000)
    rng = random.Random(seed)
    output = nullcontext(None)
    if opt.output:
        opt.output.parent.mkdir(parents=True, exist_ok=True)
        output = opt.output.open("x", encoding="utf-8")
    summary = dict(
        experiment=opt.experiment,
        group=opt.group,
        n=len(items),
        frozen=fingerprint,
        gpu=props.name,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton_enabled=bool(ref),
        failures=0,
    )
    if opt.experiment == "screen":
        summary.update(pool=opt.pool, candidates=0, calls=0, launches=0)
    if opt.experiment == "public":
        summary.update(timing=opt.timing)
    if opt.experiment == "device":
        summary.update(reverse=opt.reverse)
    scores = {}
    with (
        output as fp,
        torch.cuda.stream(torch.cuda.Stream()),
        Activity() if use_span else nullcontext() as timer,
    ):
        start = perf_counter()
        for i, (case, plan) in enumerate(zip(items, plans)):
            row = run_case(opt, i, case, plan, actors, timer, ref, rng)
            if opt.experiment == "screen":
                summary["candidates"] += len(row["keys"])
                summary["calls"] += row["calls"]
                summary["launches"] += row["launches"]
            summary["failures"] += int("failure" in row)
            for k, v in metrics(opt, row, plan).items():
                scores.setdefault(k, []).append(v)
            if fp:
                entry = dict(
                    experiment=opt.experiment, group=opt.group, index=i, plan=plan, row=row
                )
                fp.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
            if (i + 1) % 128 == 0:
                print(f"{i + 1}/{len(items)}", file=sys.stderr, flush=True)
        summary["seconds"] = perf_counter() - start
    summary["ratios"] = {k: dict(gmean=geometric_mean(v), n=len(v)) for k, v in scores.items()}
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

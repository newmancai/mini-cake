"""Score locally measured JSON lines. Never rank, select, or train on the validation timings."""

import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from .replay import cohorts, SIZES


def load(path):
    with Path(path).open(encoding="utf-8") as fp:
        items = [json.loads(line) for line in fp]
    if not items:
        raise ValueError(f"No samples in {path}")
    return items


def positive(xs, count):
    if len(xs) != count or any(not math.isfinite(x) or x <= 0 for x in xs):
        raise ValueError("Invalid timing sample count or duration")
    return median(xs)


def activity(record):
    spans = record["span_ns"]
    samples = record["activities"]
    if len(samples) != 16:
        raise ValueError("Invalid activity count")
    for rows, ns in zip(samples, spans):
        if not rows or rows[0][1] != 0 or max(r[2] for r in rows) != ns:
            raise ValueError("Invalid kernel span")
    return positive(spans, 16)


def validate_pairs(block, entries, count):
    values = block["us"]
    order = block["order"]
    if len(values) != entries or len(order) != count:
        raise ValueError("Mismatched trial or candidate count")
    for a, b in zip(order[::2], order[1::2]):
        if sorted(a) != list(range(entries)) or a != b[::-1]:
            raise ValueError("Broken forward/reverse pair")
    return [positive(row, count) for row in values]


def check_screen_order(q, entry):
    from benchmarks.run import screen_scores

    plan = entry["plan"]
    pool = plan["pool"]
    if pool not in ("old", "new", "all"):
        raise ValueError("Unknown screening pool")
    expected = [s.code for s in screen_scores(q, pool)]
    count = len(expected) if pool == "all" else min(3, len(screen_scores(q, "old")))
    if plan["order"] != expected or entry["row"]["keys"] != expected[:count]:
        raise ValueError("Screening plan differs from the offline ranking")


def score(items, screen=None, *, partial=False):
    g = items[0]["group"]
    experiment = items[0]["experiment"]
    target = SIZES[g]
    if len(items) > target or (not partial and len(items) != target):
        raise ValueError(
            f"{g} has {len(items)}/{target} records. Use --partial only for a smoke test."
        )
    inputs = cohorts()[g] if g != "public" else None
    if screen is not None and (experiment != "warm" or g != "main" or len(screen) != len(items)):
        raise ValueError("Join one matching main screening run to a warm run")
    per_row = []
    checked = set()
    for i, item in enumerate(items):
        if (item["experiment"], item["group"], item["index"]) != (experiment, g, i):
            raise ValueError("Unsorted or mixed experiment records")
        row, plan = item["row"], item["plan"]
        q = tuple(row["q"])
        if inputs and q != tuple(inputs[i][:4]):
            raise ValueError(f"Unexpected shape at {i}")
        if inputs and experiment not in ("screen", "first") and row["seed"] != inputs[i][4]:
            raise ValueError(f"Unexpected seed at {i}")
        if (q, row["seed"]) in checked:
            raise ValueError("Repeated input and seed")
        checked.add((q, row["seed"]))
        metrics = {}
        if experiment == "warm":
            keys = row["keys"]
            live = validate_pairs(row["live"], len(keys) + 3, 10)
            graph = dict(zip(keys, validate_pairs(row["graph"], len(keys), 16)))
            old, refit, new = live[-3:]
            metrics.update(
                live_speed=old / new,
                live_refit=old / refit,
                live_old_gap=old / min(live[:-3]),
                live_new_gap=new / min(live[:-3]),
                graph_speed=graph[plan["graph"]["old"]] / graph[plan["graph"]["new"]],
                new_minus_forced_us=new - live[keys.index(plan["live"]["new"])],
                plan_us=row["plan_ns"][2] / 1000,
            )
            if screen is not None:
                entry = screen[i]
                probe = entry["row"]
                if (
                    entry["experiment"],
                    entry["group"],
                    entry["index"],
                    tuple(probe["q"]),
                    probe["seed"],
                ) != ("screen", g, i, q, 39453010 + i):
                    raise ValueError("Screen index, shape or independent seed does not match")
                check_screen_order(q, entry)
                trials = validate_pairs(probe, len(probe["keys"]), 6)
                winner = probe["keys"][trials.index(min(trials))]
                if winner != probe["chosen"] or not set(probe["keys"]) <= set(keys):
                    raise ValueError("Selection or candidate pool does not match")
                metrics.update(
                    screen_gap=graph[winner] / min(graph.values()),
                    screen_count=len(trials),
                    full_count=len(keys),
                )
        elif experiment == "first":
            if row["seed"] != 64710000 + 2 * i:
                raise ValueError("Unexpected plan-miss seed")
            for n in (1, 32):
                a, b = validate_pairs(row["trials"][str(n)], 2, 6)
                metrics[f"speed_{n}"] = a / b
        elif experiment == "public":
            for key in ("assign", "raw", "refresh"):
                lane = row[key]

                def clock(record):
                    if "span_ns" in record:
                        return activity(record)
                    if record["count"] != 10:
                        raise ValueError("Expected 10 calls per batch")
                    return positive(record["batch_ns"], 16) / 10

                if any(c["unacceptable"] or c["max_relative"] > 1e-5 for c in row["checks"][key]):
                    raise ValueError("Public label comparison failed")
                metrics[key + "_speed"] = clock(lane["reference"]) / clock(lane["candidate"])
        elif experiment == "device":
            if not (len(row["names"]) == len(row["times"]) == len(row["keys"])):
                raise ValueError("Malformed device trial")
            if any(c["unacceptable"] or c["max_relative"] > 1e-5 for c in row["checks"].values()):
                raise ValueError("Device label comparison failed")
            times = {k: activity(t) for k, t in zip(row["names"], row["times"])}
            if row["keys"][:2] != [plan["ref"], plan["device"]]:
                raise ValueError("Device selection differs from plan")
            metrics.update(
                cold_speed=times["ref"] / times["device"], bind_us=row["setup_ns"] / 1000
            )
            if "triton" in times:
                metrics["triton_speed"] = times["triton"] / times["device"]
            if "failure" in row and (
                row["failure"]["error"] != "OutOfResources" or "triton" in times
            ):
                raise ValueError("Unexpected comparator failure")
        else:
            raise ValueError("Use warm with --screen to judge independent screen winners")
        per_row.append((q, metrics))

    def stats(pairs):
        result = {}
        for _, metrics in pairs:
            for k, v in metrics.items():
                result.setdefault(k, []).append(v)
        out = {}
        for key, seq in result.items():
            if key.endswith("_us"):
                out[key] = {"median": median(seq), "n": len(seq)}
            elif key.endswith("_count"):
                out[key] = sum(seq)
            else:
                out[key] = {"gmean": geometric_mean(seq), "n": len(seq)}
                if "speed" in key:
                    out[key]["wins"] = sum(x > 1 for x in seq)
                if "gap" in key:
                    out[key]["over_10pct"] = sum(x > 1.1 for x in seq)
        return out

    result = dict(
        experiment=experiment,
        group=g,
        rows=len(items),
        complete=len(items) == target,
        failures=sum("failure" in e["row"] for e in items),
        all=stats(per_row),
    )
    if g == "low":
        result["k_le_128"] = stats([(q, v) for q, v in per_row if q[2] <= 128])
    if g == "main":
        result["d_le_128"] = stats([(q, v) for q, v in per_row if q[3] <= 128])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument(
        "--screen", type=Path, help="Independently measured graph screen file to join by shape"
    )
    parser.add_argument("--partial", action="store_true", help="Allow a prefix for smoke testing")
    args = parser.parse_args()
    data = score(
        load(args.records), load(args.screen) if args.screen else None, partial=args.partial
    )
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

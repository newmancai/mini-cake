"""Check recorded search traces and replay the v0.5 selection on a CPU."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parents[1] / "trajectories"
KEYS = (
    "id",
    "study",
    "track",
    "version",
    "strategy",
    "kind",
    "runner",
    "model",
    "effort",
    "attribution",
    "project",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def close(a, b):
    assert math.isclose(a, b, abs_tol=2e-6, rel_tol=1e-8), (a, b)


def verify_trial(item):
    close(item["kernel_us"] + item["prep_us"] / 128, item["agent_us"])
    close(item["ref_us"] / item["agent_us"], item["ratio"])


def select(prefix):
    """Choose each profile by online cost only. Resolve ties by earliest round."""
    return {
        key: min((r for r in prefix if r["valid"]), key=lambda r: r[key + "_us"])
        for key in ("P", "Q")
    }


def score(winners):
    ratios = [d["ratio"] for k, r in winners.items() for d in r["retest"][k]]
    online = [r["online"][k + "_ratio"] for k, r in winners.items()]
    return geometric_mean(ratios), min(ratios + online)


def verify_real(doc):
    assert doc["reuse"] == 128 and doc["wall_limit_s"] == 600
    rows = doc["rounds"]
    for n, r in enumerate(rows, 1):
        online = r["online"]
        for key in ("P", "Q"):
            cost = r[key + "_us"]
            close(online[key + "_device"] + online[key + "_prep"] / 128, cost)
            close(online[key + "_expert"] / cost, online[key + "_ratio"])
            pair = r["retest"][key]
            assert len(pair) == 2 and {v["device"] for v in pair} == {"A", "B"}
            for item in pair:
                verify_trial(item)
        chosen = select(rows[:n])
        joint, worst = score(chosen)
        prefix = r["prefix"]
        for k, win in chosen.items():
            assert win["round"] == prefix[k]
        close(joint, prefix["best_long"])
        close(worst, prefix["min_six"])
        assert (worst >= 1) == prefix["matched"]
    summary = doc["final"]
    assert all(summary[k] == rows[-1]["prefix"][k] for k in ("P", "Q"))
    assert summary["reached"] == any(r["prefix"]["matched"] for r in rows)
    assert summary["retained"] == rows[-1]["prefix"]["matched"]
    close(summary["joint"], rows[-1]["prefix"]["best_long"])
    holdout = doc["held_out"]
    assert len(holdout) == 16 and {(q["case"], q["device"]) for q in holdout} == {
        (c, d) for c in range(5, 13) for d in "AB"
    }
    for item in holdout:
        verify_trial(item)
    close(geometric_mean(q["ratio"] for q in holdout), summary["held"])


def verify(doc, meta):
    assert doc["schema"] == 1 and doc["id"] == doc["study"] + "-" + doc["track"]
    assert all((doc[k] or "") == meta[k] for k in KEYS)
    assert doc["runner"] and doc["project"]
    is_model = doc["kind"] == "model"
    assert is_model or doc["kind"] == "algorithm"
    if is_model:
        assert doc["model"] and doc["effort"]
    else:
        assert doc["model"] is None and doc["effort"] is None
    rows = doc["rounds"]
    assert len(rows) == int(meta["rounds"]) == 8
    elapsed = tokens = 0
    for n, row in enumerate(rows, 1):
        assert row["round"] == n and row["proposal"]
        elapsed += row["wall_s"]
        close(elapsed, row["elapsed_s"])
        assert 0 <= row["cached_input_tokens"] <= row["input_tokens"]
        assert row["total_tokens"] == row["input_tokens"] + row["output_tokens"]
        tokens += row["total_tokens"]
        if not is_model:
            assert row["total_tokens"] == 0 and row["seed"] > 0
        if "feedback" in row:
            assert int(row["feedback"]["round"]) == n
            if row["feedback_kind"] == "receipt":
                assert row["proposal"] == row["feedback"]["code"]
                close(row["feedback"]["ms"], row["p50_ms"])
        else:
            assert row["feedback_kind"] == "metrics_only"
        if "cuda_sha256" in row:
            code = row.get("generated_cuda", row["proposal"])
            assert digest(code.encode("utf-8")) == row["cuda_sha256"]
    assert tokens == int(meta["tokens"])
    close(elapsed, float(meta["elapsed_s"]))
    if doc["study"] == "argmax-real":
        verify_real(doc)


def load_index(folder):
    index = ROOT / folder / "index.csv"
    with index.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    docs = []
    for meta in records:
        path = ROOT / meta["path"]
        assert path.resolve().is_relative_to(index.parent.resolve())
        raw = path.read_bytes()
        assert digest(raw) == meta["sha256"], path
        doc = json.loads(raw)
        assert path.stem == doc["id"]
        assert (folder == "latest") == (doc["version"] == "v0.5")
        verify(doc, meta)
        docs.append(doc)
    assert len(docs) == len(set(d["id"] for d in docs))
    assert {ROOT / m["path"] for m in records} == set(index.parent.rglob("*.json"))
    return docs


def compare(docs, seconds):
    print(
        "ID   runner    model / effort                 round   wall(s)   tokens   P   Q   retest"
    )
    scores = []
    for doc in docs:
        rows = [r for r in doc["rounds"] if r["elapsed_s"] <= seconds]
        name = f"{doc['track']:<4} {doc['runner']:<9} {doc['model']} / {doc['effort']}"
        if not rows:
            print(name, "  no completed round")
            continue
        wins = select(rows)
        joint, _ = score(wins)
        scores.append(joint)
        tokens = sum(r["total_tokens"] for r in rows)
        print(
            f"{name:45} {len(rows):>4} {rows[-1]['elapsed_s']:>10.3f} {tokens:>8} "
            f"{wins['P']['round']:>3} {wins['Q']['round']:>3} {joint:>8.2%}"
        )
    print(f"At {seconds:g}s: {len(scores)}/{len(docs)} available", end="")
    print(f", median {median(scores):.2%}" if scores else "")


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to verify trajectories")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-all", action="store_true", help="also audit the separate archive"
    )
    parser.add_argument(
        "--seconds", type=float, default=600, help="inclusive wall cutoff (0 to 600)"
    )
    args = parser.parse_args()
    if not 0 <= args.seconds <= 600:
        parser.error("use a finite cutoff from 0 to 600 seconds")
    active = load_index("latest")
    assert {d["track"] for d in active} == {"A", "D", "E"}
    if args.check_all:
        docs = active + load_index("archive")
        assert len({d["id"] for d in docs}) == len(docs) == 57
        assert len({d["runner"] for d in docs}) == 57
        assert Counter((d["model"], d["effort"]) for d in docs) == {
            ("gpt-6.3-astra", "high"): 27,
            ("gpt-6.3-astra", "persistent"): 18,
            (None, None): 12,
        }
        assert Counter(d["kind"] for d in docs) == {"algorithm": 12, "model": 45}
        rows = [r for doc in docs for r in doc["rounds"]]
        assert sum(not r["valid"] for r in rows) == 9
        assert sum("cuda_sha256" in r for r in rows) == 312
        assert Counter(r["feedback_kind"] for r in rows) == {
            "metrics_only": 120,
            "receipt": 192,
            "evaluator_reply": 144,
        }
        print(f"Verified {len(docs)} traces, {len(rows)} rounds and 312 CUDA digests.")
    compare(active, args.seconds)


if __name__ == "__main__":
    main()

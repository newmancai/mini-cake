"""Audit both replay passes and summarize per-shape medians. Python 3.10+, CPU only."""
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import median, geometric_mean


def review(data, save=False):
    if not __debug__:
        raise RuntimeError("Run without -O")
    shapes = list(product([128, 512, 2048], [64, 128], [128, 512]))
    profiles = ["repeat", "rotate", "mixed"]
    all_rows = []
    for name, seeds in [("replay", [8041, 8539, 9277]), ("reverse", [10859, 12101, 13963])]:
        doc = json.loads((data / (name + ".json")).read_bytes())
        assert doc["info"]["flashinfer"] == "0.7.6.post1"
        rows = doc["records"]
        expected = set(product(shapes, profiles, seeds))
        assert len(rows) == len(expected)
        for row in rows:
            shape = row["t"], row["h"], row["k"]
            expected.remove((shape, row["profile"], row["seed"]))
            assert row["bit_equal"] is True
            assert set(row["samples"]) == {"original", "modified"}
            assert ("guard" in row) == (row["profile"] == "repeat" and row["k"] == 512)
            if "guard" in row:
                assert set(row["guard"]) == {"original", "trusted", "scan"}
            for block in [row["samples"], row.get("guard", {})]:
                for seq in block.values():
                    assert len(seq) == 10 and all(0 < x and math.isfinite(x) for x in seq)
        all_rows.extend(rows)

    table = []
    for profile in profiles + ["trusted", "scan"]:
        guarded = profile in ("trusted", "scan")
        arm = profile if guarded else "modified"
        block = "guard" if guarded else "samples"
        gains = []
        for t, h, k in shapes:
            if guarded and k != 512:
                continue
            pairs = [r[block] for r in all_rows if (r["t"], r["h"], r["k"]) == (t,h,k)
                     and r["profile"] == ("repeat" if guarded else profile)]
            assert len(pairs) == 6
            v = [median(median(r[a]) for r in pairs) for a in ("original", arm)]
            wins = sum(median(r["original"]) > median(r[arm]) for r in pairs)
            ratio = v[0] / v[1]
            gains.append(ratio)
            table.append(dict(profile=profile, t=t, h=h, k=k, original_us=v[0], candidate_us=v[1],
                              speedup_pct=round(100 * (ratio - 1), 4), wins_of_six=wins))
        print(profile, "gain %", round((geometric_mean(gains)-1)*100, 3),
              "wins", sum(x > 1 for x in gains), "/", len(gains),
              "worst %", round(100 * (min(gains)-1), 3))
    primary = [r for r in table if r["k"] == 512 and r["profile"] in profiles]
    print("K512 gain %", round((geometric_mean(r["original_us"]/r["candidate_us"] for r in primary)-1)*100, 3),
          "wins out of 108", sum(r["wins_of_six"] for r in primary))
    if save:
        with (data / "replay.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    return table


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--csv"]
    root = Path(args[0]) if args else Path(__file__).resolve().parents[2] / "data/postcake"
    review(root, "--csv" in sys.argv)

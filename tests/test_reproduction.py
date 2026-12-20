"""Test the independent scorer with tiny synthetic timing examples on a CPU."""

import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from benchmarks.reference import checked
from benchmarks.run import decisions
from tools.replay import cohorts, report
from tools.score import activity, score, validate_pairs


def block(times, count):
    fwd = list(range(len(times)))
    return dict(us=[[v] * count for v in times], order=[fwd, fwd[::-1]] * (count // 2))


class ReproductionTests(unittest.TestCase):
    def test_published_summaries(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertTrue(report())
        self.assertIn("1.021578x", buf.getvalue())
        self.assertIn("1.021083x", buf.getvalue())
        self.assertIn("wins 124/124", buf.getvalue())

    def test_paired_order(self):
        b = block([1, 2, 3], 6)
        self.assertEqual(validate_pairs(b, 3, 6), [1, 2, 3])
        b["order"][1] = [2, 0, 1]
        with self.assertRaises(ValueError):
            validate_pairs(b, 3, 6)

    def test_measured_activity(self):
        t = {"span_ns": [32] * 16, "activities": [[[0, 0, 12], [1, 15, 32]] for _ in range(16)]}
        self.assertEqual(activity(t), 32)
        t["activities"][0][1][2] = 31
        with self.assertRaises(ValueError):
            activity(t)

    def test_independently_scored_screen(self):
        values = cohorts()["main"][0]
        q = tuple(values[:4])
        plan = decisions(q, (None, None, None), "screen", "new")
        keys = plan["order"]
        self.assertGreater(len(keys), 3)
        # A fast selection-set result can lose against a different validation winner.
        selection = [1, 2, 3]
        probe = dict(q=q, seed=39453010, keys=keys[:3], chosen=keys[0], **block(selection, 6))
        screen = dict(experiment="screen", group="main", index=0, plan=plan, row=probe)
        validation = [2, 1] + [3] * (len(keys) - 2)
        live = block(validation + [3, 2, 2], 10)
        row = dict(
            q=q,
            seed=values[4],
            keys=keys,
            graph=block(validation, 16),
            live=live,
            plan_ns=[10, 11, 12],
        )
        choices = dict(old=keys[2], refit=keys[0], new=keys[0])
        warm = dict(
            experiment="warm",
            group="main",
            index=0,
            plan=dict(graph=choices, live=choices),
            row=row,
        )
        scored = score([warm], [screen], partial=True)
        self.assertEqual(scored["all"]["screen_gap"]["gmean"], 2.0)
        self.assertFalse(scored["complete"])
        with self.assertRaises(ValueError):
            score([warm], [screen])
        for key, value in (("seed", values[4]), ("chosen", keys[1]), ("keys", keys[1:4])):
            other = copy.deepcopy(screen)
            other["row"][key] = value
            with self.assertRaises(ValueError):
                score([warm], [other], partial=True)

    def test_external_revision_pin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "cake_exports/kmeans/benchmarks"
            p.mkdir(parents=True)
            name = "source_shape_records.json"
            (p / name).write_text(json.dumps([]), encoding="utf-8")
            with self.assertRaises(ValueError):
                checked(root, name)


if __name__ == "__main__":
    unittest.main()

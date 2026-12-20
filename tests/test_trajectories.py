"""Guard the default cohort and the boundary between selection and evaluation."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

from tools.trajectories import compare, load_index, score, select


class TestCurrentTrajectories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.active = load_index("latest")

    def test_attribution(self):
        self.assertEqual({d["version"] for d in self.active}, {"v0.5"})
        self.assertEqual(
            {d["runner"] for d in self.active}, {"route_a", "route_d", "route_e"}
        )
        for doc in self.active:
            self.assertEqual(doc["model"], "gpt-6.3-astra")
            self.assertEqual(doc["effort"], "persistent")

    def test_online_only_and_tie(self):
        rows = [
            {"round": 1, "valid": True, "P_us": 2, "Q_us": 1},
            {"round": 2, "valid": False, "P_us": 0, "Q_us": 0},
            {"round": 3, "valid": True, "P_us": 1, "Q_us": 1},
        ]
        winners = select(rows)
        self.assertEqual(winners["P"]["round"], 3)
        self.assertEqual(winners["Q"]["round"], 1)

    def test_cutoff(self):
        trace = next(d for d in self.active if d["track"] == "D")
        early = select([r for r in trace["rounds"] if r["elapsed_s"] <= 60])
        late = select(trace["rounds"])
        self.assertEqual([early[k]["round"] for k in ("P", "Q")], [2, 1])
        self.assertEqual([late[k]["round"] for k in ("P", "Q")], [8, 7])
        self.assertAlmostEqual(score(early)[0], 0.7399, places=4)
        self.assertAlmostEqual(score(late)[0], 0.9850624881)
        text = StringIO()
        with redirect_stdout(text):
            compare(self.active, 0)
        self.assertIn("0/3 available", text.getvalue())

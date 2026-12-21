"""GPU-free tests for the public scheduler, frozen data and negative cases."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import unittest

from minicake import Finding
from minicake_evolve import eq_search, equivalence, p0, paper
from minicake_sgl.adapter import routes
from minicake_sgl.post import Post, verify
from minicake_sgl.validate import check_moe
from tests.sgl_report import aggregate, profile, read, LABELS


class Release(unittest.TestCase):
    def test_pinned(self):
        paper.model()
        for path,key in equivalence.SOURCES.items():
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),key,path)
        lock=json.loads(Path('data/assign/eq1/lock.json').read_bytes())
        self.assertEqual(lock["scope"],equivalence.scope_id())
        self.assertEqual(p0.digest(lock),eq_search.LOCK)
        with open('data/assign/eq1/candidates.csv',newline='') as f:
            rows=list(csv.DictReader(f))
        for node in ("runA","runB"):
            subset=[r for r in rows if r["node"]==node]
            self.assertEqual(len(subset),96)
            self.assertEqual(len({r["active"] for r in subset}),48)
            self.assertEqual(len({(r["active"],r["representative"]) for r in subset}),48)

    def test_routes(self):
        with self.assertRaises(Finding):
            verify(Post(32,4,2,wide=True))
        sizes={n for n,*_ in routes(read("wide"))}
        self.assertIn(1,sizes)
        self.assertNotIn(128,sizes)
        self.assertNotIn(512,sizes)
        large=read("moelarge")
        picked=check_moe(read("moe"),large)
        self.assertIn(512,picked)
        self.assertNotIn(1024,picked)
        broken=deepcopy(large)
        broken["table"]["1024"]=picked[1]
        with self.assertRaises(Finding):
            check_moe(read("moe"),broken)

    def test_service(self):
        saved=read("summary")
        for tag in LABELS:
            out=aggregate(tag,read("stock"))
            self.assertTrue(out["checks_identical"])
            for case,result in out["bench"].items():
                self.assertEqual(saved[tag]["bench"][case],result)
                self.assertEqual(result["unseen_requests"],0)
            if tag!="stock":
                for suffix,n in (("",585),("long",180)):
                    p=profile(tag+suffix)
                    self.assertEqual(saved[tag]["profile"+suffix],p)
                    self.assertEqual(p["post" if tag=="opt" else "native"]["rank_counts"],[n]*4)


if __name__=="__main__":
    unittest.main()

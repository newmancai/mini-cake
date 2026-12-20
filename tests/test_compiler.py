"""Static checks only. No CUDA driver, compiler, PyTorch or network access."""

from dataclasses import asdict, replace
import json
import math
import unittest

from minicake import Finding, lower, verify
from minicake.core.ir import Role
from minicake.core.loop import Offset
from minicake.ops import assign
from minicake_evolve.pricing import rank, choose
from minicake_evolve.single import Single, SingleTile, lower as single_lower
from minicake_family.wide import lower as wide_lower


def invalid_loops():
    plain, tma = assign.from_legacy(), assign.tma()
    bad = {}

    def reject(tag, fn):
        try:
            fn()
        except Finding as e:
            bad[tag] = e.dump()
        else:
            raise AssertionError(tag)

    q = (2, 129, 1025, 128)

    def check(s, **kw):
        verify(assign.bind(s, q, 8), **kw)

    def invalid(tag, s, **kw):
        reject(tag, lambda: check(replace(s, loop=replace(s.loop, **kw))))

    for h in (plain, tma):
        g = h.loop
        x, c = g.regions
        key = g.transfer
        invalid(key + "_alias", h, regions=(x, replace(c, start=x.start)))
        invalid(key + "_align", h, regions=(replace(x, start=Offset(0, 7)), c))
        invalid(key + "_owner", h, regions=(x, replace(c, producer=x.producer)))
        invalid(key + "_stages", h, regions=(x, replace(c, stages=1)))
        invalid(key + "_offset", h, extent=Offset(1))
        invalid(key + "_layout", h, regions=(x, replace(c, swizzle=64)))
        invalid(
            key + "_no_wait",
            h,
            body=tuple(o for o in g.body if o.kind not in ("cp.wait", "mbarrier.wait")),
        )
        invalid(key + "_no_release", h, body=tuple(o for o in g.body if o.kind != "barrier"))
        invalid(key + "_no_drain", h, body=tuple(o for o in g.body if o.kind != "wgmma.wait"))
        invalid(
            key + "_distance",
            h,
            body=tuple(
                replace(o, index=o.index + 1) if o.kind in ("cp.async", "tma.load") else o
                for o in g.body
            ),
        )
        invalid(key + "_domain", h, domain=replace(g.domain, tile=64))
    invalid("proxy", tma, body=tuple(o for o in tma.loop.body if o.kind != "fence.proxy"))
    invalid(
        "arrival",
        tma,
        prologue=tuple(
            replace(o, index=2) if o.kind == "mbarrier.init" else o for o in tma.loop.prologue
        ),
    )
    invalid(
        "reuse",
        plain,
        regions=(plain.loop.regions[0], replace(plain.loop.regions[1], stages=1)),
        pipelines=(plain.loop.pipelines[0], replace(plain.loop.pipelines[1], depth=1)),
    )
    reject(
        "odd_norm", lambda: verify(assign.bind(tma, q, 8, boundary=assign.Boundary(norms="vector")))
    )
    reject(
        "bad_output",
        lambda: verify(assign.bind(tma, q, 8, boundary=assign.Boundary(writeback="aligned"))),
    )
    reject("cost", lambda: check(tma, limit=1))
    reject("parts", lambda: verify(assign.bind(tma, (2, 1, 1, 64), 4)))
    reject("merge", lambda: verify(replace(assign.bind(tma, q, 8), merge="last")))
    reject("dtype", lambda: verify(assign.bind(tma, (1, 1, 1, 72))))
    reject("local", lambda: replace(tma.loop.domain, slot_index="global"))
    reject("fill", lambda: replace(tma, feature_tail="none"))
    return bad


def invalid_single_tile():
    h = SingleTile()
    assert SingleTile.read(json.loads(json.dumps(asdict(h)))) == h
    p = Single(h, (1, 65, 64, 112))
    bad = [replace(p, shape=(1, 7, k, 112)) for k in (0, 129, 1024)]
    bad += [
        replace(p, shape=q)
        for q in [
            (65536, 1, 1, 112),
            (1, 1, 1, 127),
            (1, 1, 1, 528),
            (1, 2**31, 1, 512),
            (1, 1, True, 112),
        ]
    ]
    bad += [
        replace(p, parts=2),
        replace(p, schedule=replace(h, issue=h.issue[:-2] + ("min",))),
        replace(p, schedule=replace(h, centers=Role("load_c", (0,)))),
        replace(p, schedule=replace(h, consumer=Role("dot", (0, 1, 2)))),
        replace(p, schedule=replace(h, centroid_buckets=(64,))),
    ]
    findings = []
    for item in bad:
        try:
            single_lower(item)
        except Finding as f:
            findings.append(f.dump())
        else:
            raise AssertionError("unchecked single-tile program")
    return findings


class CompilerTests(unittest.TestCase):
    def test_roundtrip_and_lower(self):
        for schedule in (assign.from_legacy(), assign.tma()):
            self.assertEqual(
                schedule, assign.ScheduleIR.read(json.loads(json.dumps(schedule.dump())))
            )
            for shape in ((1, 128, 128, 64), (2, 129, 1025, 128)):
                program = assign.bind(schedule, shape, 1)
                self.assertEqual(verify(program)["workspace"], 0)
                a, b = lower(program), lower(program)
                self.assertEqual(a.digest, b.digest)
                self.assertIn("wgmma", a.source)

    def test_invalid_schedules(self):
        findings = invalid_loops()
        self.assertGreaterEqual(len(findings), 30)
        self.assertEqual(len(invalid_single_tile()), 13)

    def test_candidates(self):
        for d in range(16, 513, 16):
            for k in (64, 65, 128, 129, 1025):
                q = (2, 129, k, d)
                for mode in ["graph", "live", "cold"] if k <= 128 else ["graph", "live"]:
                    opts = dict(mode=mode)
                    rows = rank(q, 132, "NVIDIA H200", **opts)
                    self.assertEqual(rows[0].code, choose(q, 132, "NVIDIA H200", **opts).code)
                    self.assertEqual([r.us for r in rows], sorted(r.us for r in rows))
                    self.assertEqual(any(r.code == "one/1" for r in rows), k <= 128)
                    for r in rows:
                        self.assertTrue(math.isfinite(r.us) and r.us > 0)
                        self.assertAlmostEqual(sum(x[1] for x in r.components), r.model_us)
                        self.assertLessEqual(r.workspace, 4 << 20)
                        self.assertEqual(r.launches, 1 if r.code.endswith("/1") else 2)
                    no_work = rank(q, 132, "NVIDIA H200", budget=0, **opts)
                    self.assertTrue(all(not r.workspace and r.launches == 1 for r in no_work))

    def test_slab_and_single(self):
        programs = rank((2, 127, 65, 272), 132, "NVIDIA H200")
        self.assertEqual(len(programs), 3)
        for row in programs:
            build = single_lower if row.code == "one/1" else wide_lower
            self.assertIn("wgmma", build(row.program).source)

    def test_out_of_bounds(self):
        q = (1, 128, 256, 64)
        for invalid in (
            (9, 97, 64, 128),
            (1, 1, 1, 257),
            (1, 1, 1, 528),
            (1, 135169, 1, 64),
            (1, 1, 8193, 128),
            (1, 131072, 8192, 128),
        ):
            with self.assertRaises(Finding):
                rank(invalid, 132, "NVIDIA H200")
        for opts in (dict(mode="cold"), dict(mode="auto"), dict(budget=-1), dict(budget=True)):
            with self.assertRaises(Finding):
                rank(q, 132, "NVIDIA H200", **opts)
        for sm, name in ((132, "NVIDIA H100"), (120, "NVIDIA H200")):
            with self.assertRaises(Finding):
                rank(q, sm, name)


if __name__ == "__main__":
    unittest.main()

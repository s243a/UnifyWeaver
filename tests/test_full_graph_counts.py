# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for examples/ptx_category_neighbours/full_graph_counts.*: every count
against descendants.py's bitsets and walks, on small graphs with cycles, diamonds,
repeated links and links to itself, at block edges, and on both committed slices;
the picks against compare.py; and the limits of the runner. Needs g++."""

import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "ptx_category_neighbours"))

import categories as C  # noqa: E402
import compare as M  # noqa: E402
import descendants as D  # noqa: E402
import full_graph_counts as F  # noqa: E402

FAST = ["--seeds", "1", "--reps", "1", "--threads", "2"]


def graph(links):
    """Child then parent, by name; each link once, as the program reads them."""
    ids = {}
    seen = dict.fromkeys((ids.setdefault(c, len(ids) + 1), ids.setdefault(p, len(ids) + 1)) for c, p in links)
    return C.Graph("test", list(ids), list(seen))


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class CountsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temp.name)
        cls.program = F.build(cls.dir / "program", ["-std=c++17", "-O2", "-fopenmp", "-Wall", "-Wextra", "-Werror"])
        cls.runs = 0

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def file(self, text):
        type(self).runs += 1
        path = self.dir / f"g{self.runs}.tsv"
        path.write_text(text, encoding="utf-8")
        return path

    def go(self, path, *options):
        counts = self.dir / f"c{self.runs}-{random.getrandbits(40)}.u32"
        p = subprocess.run([self.program, path, *FAST, "--counts", counts, *options], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        events = [json.loads(line) for line in p.stdout.splitlines()]
        self.assertEqual(events[-1]["stage"], "done")
        raw = counts.read_bytes()
        return events, list(struct.unpack(f"<{len(raw) // 4}I", raw))

    def check(self, links, *options):
        """All ways of counting inside the program must agree, or it stops; then its counts against Python's."""
        g = graph(links)
        events, counts = self.go(self.file("child\tparent\n" + "".join(f"{c}\t{p}\n" for c, p in links)), *options)
        want = D.spans(g.n, g.down)[1:]
        self.assertEqual(want, D.walked_spans(g.n, g.down)[1:])
        self.assertEqual(counts, want)
        self.assertEqual([e["wrong"] for e in events if e["stage"] in ("walks", "dense_against_mixed")
                          and e.get("wrong")], [])
        return g, events, dict(zip(g.names, counts))

    def stage(self, events, name):
        return [e for e in events if e["stage"] == name]

    def test_shapes(self):
        for small in (["--list", "1", "--bits", "64"], ["--list", "512", "--bits", "64,128"]):
            with self.subTest(small):
                _, _, n = self.check([("d", "b"), ("d", "c"), ("b", "a"), ("c", "a"), ("e", "d")], *small)    # diamond
                self.assertEqual(n, {"a": 4, "b": 2, "c": 2, "d": 1, "e": 0})
                # a cycle with ways out and in, and one with nothing below it
                _, e, n = self.check([("x", "y"), ("y", "z"), ("z", "x"), ("k", "x"), ("k", "y"), ("x", "top"),
                                      ("p", "q"), ("q", "p"), ("p", "top")], *small)
                self.assertEqual(n, {"x": 1, "y": 1, "z": 1, "k": 0, "top": 6, "p": 0, "q": 0})
                self.assertEqual((self.stage(e, "graph")[0]["loops"], self.stage(e, "graph")[0]["categories_in_loops"]), (2, 5))
                # repeated links, a link to itself, and a category that has nothing else
                _, e, n = self.check([("a", "b"), ("a", "b"), ("b", "b"), ("alone", "alone"), ("a", "b")], *small)
                self.assertEqual(n, {"a": 0, "b": 1, "alone": 0})
                self.assertEqual((self.stage(e, "read")[0]["repeated_links"], self.stage(e, "read")[0]["links_to_itself"]), (2, 2))

    def test_random_graphs(self):
        for seed in range(40):
            rng = random.Random(seed)
            n = rng.randint(2, 400)
            links = [(f"c{rng.randrange(n)}", f"c{rng.randrange(n)}") for _ in range(rng.randint(1, 3 * n))]
            if seed % 2:                                     # mostly acyclic, so deep and not one big cycle
                links = [(c, p) if rng.random() < 0.02 or int(c[1:]) > int(p[1:]) else (p, c) for c, p in links]
            with self.subTest(seed=seed):
                self.check(links, "--list", str(rng.choice((1, 5, 50))), "--bits", rng.choice(("64", "64,192", "128")))

    def test_block_edges(self):
        for n in (8191, 8192, 8193, 16384):                  # n categories in all, so the last block is short, full or 1 long
            links = [("mid", "top")] + [(f"c{i}", "mid" if i % 3 else "top") for i in range(n - 2)] + [("c1", "c4"), ("c4", "c7")]
            with self.subTest(n=n):
                g, e, named = self.check(links, "--bits", "8192", "--list", "2")
                self.assertEqual((g.n, named["top"]), (n, n - 1))
                self.assertEqual(self.stage(e, "time")[0]["blocks"], -(-n // 8192))
        ring = [(f"r{i}", f"r{(i + 1) % 200}") for i in range(200)] + [("under", "r0"), ("r7", "over")]
        self.assertEqual(self.check(ring, "--bits", "64", "--list", "3")[2]["over"], 201)   # a cycle over several blocks

    def test_slices(self):
        for name, several, other in (("wide_enwiki", 5482, 1205), ("wide_simplewiki", 5513, 1090)):
            with self.subTest(name):
                g = C.load(name)
                events, counts = self.go(REPO / "data" / "benchmark" / name / "category_parent.tsv", "--list", "64")
                span = [0] + counts
                self.assertEqual(span, D.spans(g.n, g.down))
                self.assertEqual(sum(e["wrong"] for e in self.stage(events, "walks")), 0)
                picks = self.stage(events, "picks_by_children")[0]
                by_size, by_span = (M.chosen(g, 32, o) for o in ([0] + [g.size.get(v, 0) for v in range(1, g.n + 1)], span))
                self.assertEqual(picks["other_pick"], sum(by_size[x] != by_span[x] for x in by_span))
                self.assertEqual((picks["with_several"], picks["other_pick"], picks["with_an_eligible_parent"]),
                                 (several, other, len(by_span)))                            # DESCENDANTS.md's numbers
                self.assertEqual(self.stage(events, "hll_parts")[0]["same_sums"], "yes")
                error = {e["method"]: e["rms_error_on_large"] for e in self.stage(events, "sketch")}
                self.assertLess(error["hll"], 0.035)
                self.assertLess(error["kmv"], 0.09)
                self.assertEqual(error["hll"], error["lists_then_hll"])

    def test_sketches_against_python(self):
        """The first seed's estimates, worked out again from each category's own set of descendants."""
        mask = (1 << 64) - 1

        def hashed(v):
            x = (v + 0x9E3779B97F4A7C15) & mask
            x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & mask
            x = (x ^ x >> 27) * 0x94D049BB133111EB & mask
            return x ^ x >> 31

        def hll(below, m=64, p=6):
            reg = [0] * m
            for h in map(hashed, below):
                rest = (h << p) & mask
                reg[h >> 64 - p] = max(reg[h >> 64 - p], min(51, 65 - rest.bit_length() if rest else 51))
            e, z = 0.7213 / (1 + 1.079 / m) * m * m / sum(2.0 ** -r for r in reg), reg.count(0)
            return m * math.log(m / z) if e <= 2.5 * m and z else e

        def kmv(below, k=20):
            least = sorted(map(hashed, below))[:k]
            return (k - 1) / (least[-1] / 2 ** 64) if len(least) == k else len(least)

        rng = random.Random(2)
        links = [(f"c{i}", f"c{rng.randrange(max(0, i - 40), i)}") for i in range(1, 700) for _ in (0, 1)]
        links += [("c3", "c9"), ("c600", "c650"), ("c50", "c55")]                # some cycles
        out = self.dir / "estimates"
        g, _, _ = self.check(links, "--list", "10", "--regs", "64", "--part", "16", "--k", "20", "--estimates", str(out))
        for v in range(1, g.n + 1):
            below = [w - 1 for w in D.walk(v, g.down) - D.walk(v, g.up)]
            for name, want in (("hll", hll(below)), ("kmv", kmv(below)),
                               ("lists_then_hll", len(below) if len(below) <= 10 else None)):
                got = struct.unpack_from("<d", Path(f"{out}.{name}").read_bytes(), 8 * (v - 1))[0]
                if want is not None:
                    self.assertAlmostEqual(got, want, delta=1e-9 * max(1, want), msg=f"{name} {v}")

    def test_sketches_that_hold_everything(self):
        rng = random.Random(5)
        links = [(f"c{i}", f"c{rng.randrange(max(1, i - 30), i + 1) - 1}") for i in range(1, 900) for _ in (0, 1)]
        _, events, _ = self.check(links, "--k", "2000", "--list", "20")
        kmv = [e for e in self.stage(events, "sketch") if e["method"] == "kmv"][0]
        self.assertEqual((kmv["other_pick"], kmv["rms_error_on_large"]), (0, 0))

    def test_bad_files(self):
        for text in ("parent\tchild\na\tb\n", "child\tparent\na\n", "child\tparent\na\tb\tc\n", "child\tparent\n\tb\n",
                     "child\tparent\n\n", "child\tparent\n", ""):
            with self.subTest(text):
                self.assertEqual(subprocess.run([self.program, self.file(text)], capture_output=True).returncode, 2)
        path, there = self.file("child\tparent\r\na\tb\r\nc\tb"), self.dir / "there"      # no last newline, CRLF: fine
        self.assertEqual(self.go(path)[1], [0, 2, 0])
        there.write_text("mine")
        self.assertEqual(subprocess.run([self.program, path, *FAST, "--counts", there], capture_output=True).returncode, 2)
        self.assertEqual(there.read_text(), "mine")

    def test_watch(self):
        code, why, _ = F.watched(["sleep", "30"], self.dir / "w1", 1, 0.3)
        self.assertTrue(code and "seconds" in why)
        code, why, _ = F.watched([sys.executable, "-c", "x = bytearray(400_000_000)\nwhile 1: pass"], self.dir / "w2", 0.2, 20)
        self.assertTrue(code and "memory" in why)
        code, why, _ = F.watched([sys.executable, "-c", "import sys; sys.exit('no')"], self.dir / "w3", 1, 20)
        self.assertEqual((code, why), (1, "no"))

    def test_run_and_refuse(self):
        path, out = self.file("child\tparent\na\tb\nc\tb\nb\td\n"), self.dir / "out"
        size, head = path.stat().st_size, F.git("rev-parse", "HEAD")
        say = lambda **kw: ["run", str(path), "--out", str(kw.get("out", out)), "--commit", kw.get("commit", head),  # noqa: E731
                            "--bytes", str(kw.get("bytes", size)), "--memory-gb", str(kw.get("gb", 0.5)), "--max-load", "1000"]
        for bad in ({"commit": "0" * 40}, {"bytes": size + 1}, {"gb": 1e6}, {"out": self.dir}):
            with self.subTest(bad), self.assertRaisesRegex(SystemExit, "not started"):
                F.main(say(**bad))
        self.assertFalse(out.exists())
        if F.git("status", "--porcelain", "--", str(F.HERE)):
            self.skipTest("the example's files are changed, so a run refuses")
        self.assertEqual(F.main(say() + ["--", *FAST]), 0)
        receipt = json.loads((out / "receipt.json").read_text())
        self.assertEqual((receipt["exit"], receipt["stopped"], receipt["graph_unchanged"]), (0, None, True))
        self.assertEqual((out / "counts.u32").read_bytes(), struct.pack("<4I", 0, 2, 0, 3))
        self.assertEqual(F.main(["report", str(out / "log.jsonl")]), 0)


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for parent_ballot.py of examples/ptx_category_neighbours: which categories are drawn, what a judge
gets to see, what stops a score, and the score by hand."""

import contextlib
import hashlib
import io
import json
import math
import random
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours")]

import categories as C  # noqa: E402
import descendants as D  # noqa: E402
import full_graph_loops as F  # noqa: E402
import numpy as np  # noqa: E402
import parent_ballot as P  # noqa: E402

CONTROL, NEW = P.ARMS[1], P.ARMS[0]


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


def made_up(n):
    return [{"category": f"c_{i}", NEW: f"few_{i}", CONTROL: f"control_{i}", "admin": i % 10 == 0, "nested": i % 4 == 0}
            for i in range(n)]


class Drawn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = C.load(P.DATA)
        cls.other = set(C.load(P.OTHER).names)
        cls.rows, cls.why = P.pool(cls.g, cls.other)

    def test_pool_by_plain_walks(self):
        g = self.g
        # the pinned count, and of 837 every fifth is worked out again
        self.assertEqual((len(self.rows), self.why["in the pool"], sum(self.why.values())), (837, 837, 11_562))
        on_cycle = {v for comp in D.components(g.n, g.down) if len(comp) > 1 for v in comp}
        for x, few, control in self.rows[::5]:
            fits = D.eligible(g, 32, x)
            below = {p: len(D.walk(p, g.down) - D.walk(p, g.up)) for p in fits}
            self.assertEqual(few, min(fits, key=lambda p: below[p]))
            self.assertEqual(control, min(fits, key=lambda p: g.size[p]))
            self.assertNotEqual(few, control)
            self.assertFalse(x in on_cycle or g.names[x - 1] in self.other or g.names[x - 1] in P.SHOWN)

    def test_draw(self):
        drawn = P.draw(self.rows)
        self.assertEqual(drawn, P.draw(self.rows))
        self.assertEqual(len({v for row in drawn for v in row}), 3 * P.DRAWN)
        self.assertNotEqual(drawn, P.draw(self.rows, seed=1))
        self.assertLessEqual({tuple(r) for r in drawn}, {tuple(r) for r in self.rows})

    def test_near(self):
        g, drawn = self.g, P.draw(self.rows, 60)
        close = P.near(g, drawn)
        for i, a in enumerate(drawn):
            for j, b in enumerate(drawn):
                linked = any(v in g.up.get(w, ()) or w in g.up.get(v, ()) for v in a for w in b)
                shared = any(p in g.up.get(w, ()) and g.size[p] <= 32 for v in a for p in g.up.get(v, ()) for w in b)
                self.assertEqual(bool(close[i, j]), i == j or linked or shared)
        self.assertGreater(close.sum(), len(drawn))


class Ballot(unittest.TestCase):
    def key(self, n=300, near=None):
        files, key = P.make(made_up(n), "How.\n")
        key["near"] = near or [[i] for i in range(n)]
        return files, key

    def said(self, key, names):
        """Answers from ``names(judge, i, second)``, which says an arm, same or unsure."""
        out = {}
        for judge, numbers in key["numbers"].items():
            out[judge] = {}
            for number, (i, second, a) in numbers.items():
                s = names(judge, i, second)
                out[judge][number] = s if s not in P.ARMS else "a" if s == a else "b"
        return out

    def test_what_a_judge_gets(self):
        files, key = self.key()
        self.assertEqual(files, self.key()[0])
        orders = []
        for judge in P.B.JUDGES:
            asked, order, places = Counter(), [], {}
            for name in sorted(f for f in files if f.startswith(judge)):
                lines = re.findall(r"^(\d{3})  (.*) \| A: (.*) \| B: (.*)$", files[name], re.M)
                self.assertEqual(len(lines), files[name].count("\n") - 2)
                self.assertLessEqual(len(lines), 42)
                mine = []
                for number, x, a, b in lines:
                    i, second, arm = key["numbers"][judge][number]
                    self.assertEqual((x, a, b), (f"c {i}", f"{ {NEW: 'few', CONTROL: 'control'}[arm]} {i}",
                                                 f"{ {NEW: 'control', CONTROL: 'few'}[arm]} {i}"))
                    mine.append(i)
                    places[i, second] = arm
                self.assertEqual(len(set(mine)), len(mine))                         # both copies never in one packet
                asked.update(mine)
                order += mine
            self.assertEqual({i for i, k in asked.items() if k == 2}, set(key["repeats"]))
            self.assertEqual((len(asked), len(key["repeats"])), (300, 20))
            self.assertEqual(sum(places[i, False] == NEW for i in range(300)), 150)
            self.assertTrue(all(places[i, True] != places[i, False] for i in key["repeats"]))
            orders.append((order, places))
        self.assertNotEqual(orders[0][0], orders[1][0])
        self.assertNotEqual(orders[0][1], orders[1][1])

    def test_score_by_hand(self):
        key = self.key()[1]

        def names(judge, i, second):
            if i < 140:
                return NEW
            if i < 200:
                return CONTROL
            first = judge == "claude"
            return {0: NEW if first else CONTROL, 1: "same", 2: NEW if first else "same", 3: "unsure" if first else NEW,
                    4: "same"}[i % 5]
        t = P.tally(key, self.said(key, names))
        self.assertEqual([t[k] for k in ("won", "lost", "opposite", "one says same", "both say same", "unsure", "decided")],
                         [140, 60, 20, 20, 40, 20, 200])
        self.assertEqual((t["wins_needed"], t["verdict"]), (115, "the parent with the fewest descendants tells more"))
        self.assertAlmostEqual(t["power_at_60_percent"], 0.79, 2)
        self.assertAlmostEqual(t["lead_needed"], 1.96 * math.sqrt(200))
        self.assertAlmostEqual(t["judges"]["agreement"], 0.8)
        self.assertEqual(t["judges"]["same_again"], {"claude": 20, "gemini": 20})
        self.assertEqual(t["votes"], {NEW: 280 + 40 + 20, CONTROL: 120 + 20})
        self.assertEqual(sum(t["only_described"]["a housekeeping title"].values()), 30)
        self.assertEqual(sum(t["only_described"]["one parent is below the other"].values()), 75)
        other = P.tally(key, self.said(key, lambda j, i, s: {NEW: CONTROL, CONTROL: NEW}.get(names(j, i, s), names(j, i, s))))
        self.assertEqual(other["verdict"], "the parent with the fewest children tells more")

    def test_a_judge_who_always_says_a_is_no_judge(self):
        key = self.key()[1]
        said = {j: {n: "a" for n in numbers} for j, numbers in key["numbers"].items()}
        t = P.tally(key, said)
        self.assertEqual(t["judges"]["same_again"], {"claude": 0, "gemini": 0})     # the second copy is turned round
        self.assertEqual(t["verdict"], "can't be judged this way")
        self.assertEqual(t["judges"]["places"]["claude"]["a"], 300)

    def test_verdicts(self):
        def verdict(won, lost, near=None, agree=1.0):
            n = won + lost + 40
            key = self.key(n, near)[1]
            apart = round((1 - agree) * n)

            def names(judge, i, second):
                if i >= won + lost:
                    return "same" if i < n - apart or judge == "claude" else NEW
                return NEW if i < won else CONTROL
            return P.tally(key, self.said(key, names))["verdict"]
        self.assertEqual(verdict(110, 100), "no difference shown")
        self.assertEqual(verdict(60, 39), "inconclusive: too few categories decided")
        self.assertEqual(verdict(120, 80), "the parent with the fewest descendants tells more")
        together = [[j for j in range(240) if j // 20 == i // 20] for i in range(240)]
        self.assertEqual(verdict(120, 80, together), "inconclusive: the sign test and the check on near categories disagree")

    def test_lead_needed(self):
        won = [1] * 30 + [0] * 20
        self.assertAlmostEqual(P.lead_needed(won, np.eye(50, dtype=bool)), 1.96 * math.sqrt(50))
        pairs = np.eye(50, dtype=bool)
        for i in range(0, 50, 2):
            pairs[i, i + 1] = pairs[i + 1, i] = True
        self.assertAlmostEqual(P.lead_needed(won, pairs), 1.96 * math.sqrt(100))    # each two go the same way
        mixed = [k % 2 for k in range(50)]
        self.assertAlmostEqual(P.lead_needed(mixed, pairs), 1.96 * math.sqrt(50))   # never less than if apart

    def test_from_make_to_score(self):
        with tempfile.TemporaryDirectory() as folder:
            ballot, result = Path(folder) / "ballot", Path(folder) / "result.json"
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731

            def call(*args, status=""):
                with mock.patch.object(F, "git", lambda first, *_: {"rev-parse": "abc", "status": status}[first]):
                    quiet(P.main, [str(x) for x in args])

            def stops(*args, **how):
                with self.assertRaises((SystemExit, OSError), msg=args):
                    call(*args, **how)
            stops("make", ballot, status=" M x")
            with mock.patch.object(P, "EXAMPLES", {"Physics_journals"} | {P.C.load(P.DATA).names[x - 1] for x, _, _ in P.draw(
                    P.pool(P.C.load(P.DATA), set(P.C.load(P.OTHER).names))[0], 1)}):
                stops("make", ballot)
            self.assertFalse(ballot.exists())
            call("make", ballot)
            stops("make", ballot)
            frozen = json.loads((ballot / "frozen.json").read_text())
            self.assertEqual((frozen["rehearsal"], frozen["drawn"], frozen["commit"], len(frozen["files"])), (False, 300, "abc", 17))
            pin = ["pin", ballot, "--frozen", sha(ballot / "frozen.json")]
            stops(*pin)
            packets = list(ballot.glob("*_*.txt"))
            for p in packets:
                self.assertNotRegex(p.read_text().split("nothing else.")[1], r"descendants|children|\d{4,} \(")
                numbers = re.findall(r"^(\d{3})  ", p.read_text(), re.M)
                p.with_name(p.stem + ".answers.txt").write_text("".join(f"{n} {random.Random(n).choice('ab')}\n" for n in numbers))
            stops(*pin)
            (ballot / "judges.json").write_text(json.dumps({"claude": "one", "gemini": "two"}))
            bad = packets[0].with_name(packets[0].stem + ".answers.txt")
            text = bad.read_text()
            bad.write_text(text.replace(" a", " yes", 1))
            stops(*pin)
            bad.write_text(text)
            call(*pin)

            def score(frozen=pin[-1], answers=sha(ballot / "answers.json")):
                return ["score", ballot, "--frozen", frozen, "--answers", answers, "--out", result]
            stops(*score(frozen="0"))
            stops(*score(answers="0"))
            for path in (packets[0], bad, ballot / "key.json", ballot / "judges.json"):
                before = path.read_text()
                path.write_text(before.replace(" a", " b", 1) if path is bad else before + " ")
                stops(*score())
                path.write_text(before)
            self.assertFalse(result.exists())
            call(*score())
            self.assertEqual(json.loads(result.read_text())["verdict"], "can't be judged this way")
            stops(*score())


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT OR Apache-2.0
"""Part 1 of the late-doer test: the pinned plan, known answers on made-up states, what is refused, and the one real start."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "late_doer"))

import late_plan as Q  # noqa: E402
import shape_plan as P  # noqa: E402
if torch is not None:
    import late_run as N  # noqa: E402
    import shape_surface as F  # noqa: E402
    T, learn, KEY = N.T, F.learn, "main number, (D - C) - (B - A), nested"

    def QUICK():
        return learn(seeds=1, steps=3)


def setUpModule():
    """The gate on the shapes sentences is slow and has its own tests, so it is asked once. No sentence of list two is ever made."""
    with redirect_stdout(io.StringIO()):
        got = P.V.five()
    made = Q.L.sentences

    def one_only(part, *a):
        if part != "one":
            raise AssertionError("a sentence of list two")
        return made(part, *a)
    for where, name, new in ((P.V, "five", lambda: got), (Q.L, "sentences", one_only)):
        p = mock.patch.object(where, name, new)
        p.start()
        unittest.addModuleCleanup(p.stop)


def quiet(f, *args):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return f(list(args))


class Plan(unittest.TestCase):
    def test_the_pinned_plan(self):
        p = Q.check()
        self.assertEqual((p["list one"]["sentences"], p["list one"]["questions"], p["families marked by a reader"]), (1792, 6400, []))
        self.assertEqual((p["numbers"]["fails"], p["numbers"]["low"], p["numbers"]["high"]), (0.65, [4, 5, 6], [8, 9, 10]))

    def test_a_change_is_refused(self):
        with mock.patch.object(Q, "FAILS", 0.7), self.assertRaisesRegex(ValueError, "numbers"):
            Q.check()
        with mock.patch.object(Q, "PLAN_SHA", "0"), self.assertRaisesRegex(ValueError, "pinned"):
            Q.check()
        fewer = Q.L.sentences("one")[1:]
        with mock.patch.object(Q.L, "sentences", lambda part: fewer), self.assertRaisesRegex(ValueError, "frozen"):
            Q.rows()

    def test_a_list_that_was_stopped_gives_nothing(self):
        with mock.patch.object(Q.V, "verdict", lambda said, part: (["awkward"], [])), self.assertRaisesRegex(SystemExit, "stopped"):
            Q.marked()

    def test_the_limits(self):
        self.assertEqual([Q.verdict(x) for x in (0.1, 0.65, 0.6501, 0.7999, 0.8, 1)], ["fails"] * 2 + ["unclear"] * 2 + ["holds"] * 2)

    def test_the_gate_is_shut_or_whole(self):
        entry = json.loads((Q.HERE / "late_gate.json").read_text())
        self.assertEqual(set(entry), {"one"})
        if entry["one"] is not None:
            self.assertEqual(set(entry["one"]), {"approved", "reviewed", "commit"})


def shares(**low):
    """(cell, 4 families, layer): 0.95 in every cell but those given."""
    c = np.full((7, 4, 13), 0.95)
    for k, v in low.items():
        c["ABCDEFG".index(k)] = v
    return c


@unittest.skipIf(torch is None, "needs torch")
class Rule(unittest.TestCase):
    def test_the_square_by_hand(self):
        c = shares()
        for k, v in zip("ABCD", (0.9, 0.8, 0.7, 0.2)):
            c["ABCD".index(k)] = v
        c[3, 2] = 0.5                                                                    # one family's D
        np.testing.assert_allclose(N.square(c)[:, 0], [-0.4, -0.4, -0.1, -0.4])
        got = N.four(N.square(c)[:, 0])
        self.assertEqual((got["each family"], got["mean"]), ([-0.4, -0.4, -0.1, -0.4], -0.325))

    def test_every_line_of_the_table(self):
        def clues(first=None, **low):
            c = shares(**low)
            f = c.copy()
            if first is not None:
                f[3] = first
            return list(N.clues(c, f)["clues"])
        bad = dict(D=0.4, E=0.4, F=0.4, G=0.4)
        self.assertEqual(clues(**bad), ["D fails, and A, B and C hold"])
        self.assertEqual(clues(**bad, C=0.5), ["C fails too"])
        self.assertEqual(clues(**bad, B=0.5), ["B fails too"])
        self.assertEqual(clues(**bad, B=0.5, C=0.6), ["C fails too", "B fails too"])
        self.assertEqual(clues(**bad, C=0.7), [])                                        # unclear is neither
        for k in "EFG":
            self.assertEqual(clues(**{x: v for x, v in bad.items() if x != k}), ["D fails, and A, B and C hold", f"{k} holds"])
        self.assertEqual(clues(D=0.4, E=0.4, F=0.4, first=0.9), ["D fails, and A, B and C hold"])       # G needs D to fail for the first person too

    def test_if_d_does_not_fail_nothing_is_read(self):
        for d in (0.66, 0.95):
            got = N.clues(shares(D=d, B=0.3, C=0.3), shares(D=0.1))
            self.assertEqual((got["D fails again"], got["clues"]), (False, {}))
            self.assertIn("stop", got["what now"])

    def test_a_cell_without_a_number_stops(self):
        with self.assertRaisesRegex(ValueError, "no number"):
            N.clues(shares(E=np.nan), shares())


@unittest.skipIf(torch is None, "needs torch")
class KnownAnswers(unittest.TestCase):
    """One seed, trained on the made-up states of the development sentences, asked about list one."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rows = Q.rows()
        for where, name, new in ((P, "SEEDS", (0,)), (F, "learn", QUICK)):
            p = mock.patch.object(where, name, new)
            p.start()
            cls.addClassCleanup(p.stop)
        with redirect_stdout(io.StringIO()):
            sents = P.sentences("develop", True)
        H = T.made_up(sents, width=80)
        with tempfile.TemporaryDirectory() as w:
            cls.trained = T.train({k: T.Rows(sents, H, k) for k in ("train", "select")}, w, "s", {"lr": 0.005, "limit": 40, "patience": 40}, lambda s: None)

    def go(self, world="late and apart", change=lambda H: H, rows=None):
        rows, real = rows or self.rows, T.made_up
        with mock.patch.object(T, "made_up", lambda s, w: real(s, w, width=80)):
            H = change(N.made_up(self.rows, world))
        part = T.Rows([s for _, s in rows], H, "one")
        with tempfile.TemporaryDirectory() as w:
            return N.report(rows, part, T.score(part, "one", w, "s", self.trained), self.trained)

    def test_the_planted_failures_are_found(self):
        for world, main, clues in (("late and apart", -0.4, ["D fails, and A, B and C hold"]), ("late", 0, ["C fails too"]),
                                   ("the one who", -0.4, ["D fails, and A, B and C hold", "E holds", "F holds"])):
            got = self.go(world)["all families"]
            self.assertEqual(list(got["clues"]), clues, world)
            self.assertAlmostEqual(got[KEY]["layers 8 to 10"]["mean"], main, delta=0.1)
            by = got["share right by who is asked, shape, cell, family and layer"]
            for c, fs in by["all"]["nested"].items():                                    # layer 0: one half for the two shapes together
                for f, x in fs.items():
                    self.assertAlmostEqual(x[0] + by["all"]["side"][c][f][0], 1, places=4)
            self.assertEqual((set(by["all"]["nested"]), set(by["first person"]["nested"])), (set("ABCDEF"), set("ABCDEFG")))
            self.assertGreater(min(np.mean(x[8:11]) for c in by["all"]["side"].values() for x in c.values()), 0.8)

    def test_no_failure_means_stop(self):
        got = self.go("all hold")["all families"]
        self.assertEqual((got["D fails again"], got["clues"]), (False, {}))

    def test_the_second_count(self):
        self.assertIn("the same", self.go()["without families marked by a reader"])
        with mock.patch.object(Q, "marked", lambda: [2]):
            got = self.go()
            self.assertEqual((got["without families marked by a reader"]["families"], got["the two counts"]), ([1, 3, 4], "agree"))
        with mock.patch.object(Q, "marked", lambda: [1, 2, 3, 4]):
            self.assertIn("can't be made", self.go()["without families marked by a reader"])

    def test_broken_pairing_stops(self):
        i = next(i for i, (_, s) in enumerate(self.rows) if s.shape == "nested")
        w, s = self.rows[i]
        other = self.rows[:i] + [(w, replace(s, partner=P.S.SHAPES["side"]))] + self.rows[i + 1:]       # a twin with the same answer twice
        with self.assertRaisesRegex(ValueError, "one half"):
            self.go(rows=other)
        with self.assertRaisesRegex(ValueError, "twin is missing"):
            self.go(rows=self.rows[:i] + self.rows[i + 1:])
        with self.assertRaisesRegex(ValueError, "missing"):
            N.table(np.zeros((13, len(self.rows) - 1, 4)), self.rows[1:])

    def test_layer_0_must_be_one_half(self):
        def change(H):
            H[5, 0, 0] += 1
            return H
        with self.assertRaisesRegex(ValueError, "layer 0"):
            self.go(change=change)
        with self.assertRaisesRegex(ValueError, "layer 0"):
            self.go(change=lambda H: np.roll(H, 1, 2))                                   # layers in another order

    def test_the_controls_see_no_people(self):
        got = N.without_bert(self.trained[T.SURFACE][1], self.rows)
        self.assertEqual((set(got), len(got["strong"]["all"]["nested"]), len(got["simple"]["first person"]["side"])), ({"simple", "strong"}, 24, 28))
        w, s = next(x for x in self.rows if x[0].cell == "A")
        with self.assertRaisesRegex(ValueError, "people"):
            N.without_bert(self.trained[T.SURFACE][1], [(w, s), (w, replace(s, words=("today", *s.words[1:])))])


@unittest.skipIf(torch is None, "needs torch")
class TheOnlyWayIn(unittest.TestCase):
    def setUp(self):
        try:
            self.model, self.tok, _ = T.R.random_model(False)
        except ImportError:
            self.skipTest("needs transformers")
        self.seqs, self.at = Q.inputs(Q.rows(), lambda t: self.tok(t, add_special_tokens=False)["input_ids"])
        self.planned = Q.check()["list one"]

    def test_nothing_but_list_one(self):
        """List two's own inputs, a mixture, a changed piece, another order, a part: the model is never called."""
        L = Q.L
        two = [L.sentence(p, w, s, o) for p in L.load() if p.split == "two" for w in L.LISTS["two"] for s in L.S.SHAPES for o in range(4)]
        seqs2, at2 = P.inputs(two)
        changed = [list(s) for s in self.seqs]
        changed[7][3] += 1
        model = mock.Mock(side_effect=AssertionError("read"))
        for seqs, at in ((seqs2, at2), (self.seqs + seqs2, self.at + at2), (self.seqs[:-1] + seqs2[:1], self.at[:-1] + at2[:1]), (changed, self.at),
                         (self.seqs[::-1], self.at[::-1]), (self.seqs[:64], self.at[:64])):
            with self.assertRaisesRegex(ValueError, "nothing else"):
                N.read(model, seqs, at, self.planned)
        self.assertEqual(model.mock_calls, [])

    def test_the_layers_come_in_their_order(self):
        N.in_order(self.model, self.seqs[:2])
        real = self.model.forward
        for bad in (lambda h: (h[0], h[2], h[1], *h[3:]), lambda h: h[:-1], lambda h: (*h[:-1], h[-2]), lambda h: h[::-1]):
            def other(*a, bad=bad, **k):
                return SimpleNamespace(hidden_states=bad(real(*a, **k).hidden_states))
            with mock.patch.object(self.model, "forward", other), self.assertRaisesRegex(ValueError, "order|same state"):
                N.in_order(self.model, self.seqs[:2])


@unittest.skipIf(torch is None, "needs torch")
class RealStart(unittest.TestCase):
    """The real run's path with a tiny random BERT in the pinned model's place and folders of its own."""

    @classmethod
    def setUpClass(cls):
        try:
            tiny = T.R.random_model(False)
        except ImportError:
            raise unittest.SkipTest("needs transformers")
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.root, plan, fit = Path(t.name), Q.check(), T.C.fit
        cls.report = cls.root / "approved.json"
        for where, name, new in ((T, "REAL", cls.root / "shapes"), (T.R, "real_model", lambda: tiny), (T.R, "commit", lambda play: None if play else "a" * 40),
                                 (T.R, "before_start", lambda folder, enforce: {}), (F, "learn", QUICK), (Q, "check", lambda: plan), (Q, "DEVELOPED", cls.report),
                                 (T.C, "fit", lambda *a, **k: fit(*a, **{**k, "limit": 2})), (P.V, "gate_of", lambda s: cls.shapes[s])):
            p = mock.patch.object(where, name, new)
            p.start()
            cls.addClassCleanup(p.stop)
        cls.shapes = {"develop": {"reviewed": "dot"}}
        with mock.patch.object(T, "git", lambda *a: ""):
            assert quiet(T.main, "develop", "--real") == 0
        text = T.places("develop")["out"].read_bytes()
        cls.report.write_bytes(text)
        cls.sha = hashlib.sha256(text).hexdigest()
        cls.shapes["held"] = {"approved": "John", "development_sha256": cls.sha, "commit": "a" * 40}

    def setUp(self):
        self.home = self.root / self.id()
        self.changed, self.entry, self.read, states = "examples/late_doer/late_gate.json", {"approved": "John", "reviewed": "dot", "commit": "b" * 40}, [], T.R.states
        self.stop = False

        def spy(model, seqs, at):
            self.read.append(P.sha([seqs, at]))
            if self.stop:
                raise T.R.Stopped("planted")
            return states(model, seqs, at)
        for where, name, new in ((N, "REAL", self.home), (N, "gate", lambda: self.entry), (T.R, "states", spy), (Q, "DEVELOPED_SHA", self.sha),
                                 (T, "git", lambda *a: self.changed if a[0] == "diff" else "")):
            p = mock.patch.object(where, name, new)
            p.start()
            self.addCleanup(p.stop)

    @contextlib.contextmanager
    def refused(self, why, error=SystemExit):
        with self.assertRaisesRegex(error, why):
            yield
        self.assertEqual(self.read, [])
        self.assertFalse((self.home / "bert_began_to_read.json").exists())

    def go(self):
        return quiet(N.main, "--real")

    def test_once_from_start_to_outcome(self):
        with mock.patch.object(T.C, "fit", side_effect=AssertionError("trained")), mock.patch.object(F, "learn", side_effect=AssertionError("trained")):
            self.assertEqual(self.go(), 0)
        self.assertEqual(self.read, [Q.check()["list one"]["inputs_sha256"]])
        file = lambda k: hashlib.sha256(N.places()[k].read_bytes()).hexdigest()  # noqa: E731
        end, out = (json.loads(N.places()[k].read_text()) for k in ("outcome", "out"))
        self.assertEqual((end["ended"], end["report"], end["receipt"], end["bert began to read"], len(end["scored"])),
                         ("finished", file("out"), file("receipt"), file("began"), 12))
        self.assertEqual((out["receipt"]["development_sha256"], out["receipt"]["gate"], out["rehearsal"]), (self.sha, self.entry, False))
        self.assertEqual(set(out["beside"]["each seed"]), {"0", "1", "2"})
        self.assertIn("late_doer/late_run.py", out["receipt"]["code_sha256"])
        with self.assertRaisesRegex(SystemExit, "at most once"):
            self.go()
        self.assertEqual(len(self.read), 1)

    def test_a_stop_after_the_mark_ends_it(self):
        self.stop = True
        self.assertEqual(self.go(), 3)
        end = json.loads(N.places()["outcome"].read_text())
        self.assertEqual((end["ended"], end["why"], end["report"], end["scored"]), ("stopped", "Stopped: planted", None, []))
        self.assertEqual(len(end["bert began to read"]), 64)
        self.stop = False
        with self.assertRaisesRegex(SystemExit, "at most once"):
            self.go()
        self.assertEqual(len(self.read), 1)

    def test_who_may_start(self):
        entry, self.entry = self.entry, None
        with self.refused("John's yes"):
            self.go()
        self.entry = entry
        for changed in ("", "examples/late_doer/late_gate.json\nexamples/late_doer/late_run.py", "examples/late_doer/late_plan.py"):
            self.changed = changed
            with self.refused("reviewed code"):
                self.go()
        self.assertFalse(self.home.exists())

    def test_a_busy_machine_uses_nothing_up(self):
        with mock.patch.object(T.R, "before_start", side_effect=T.R.Stopped("busy")):
            self.assertEqual(self.go(), 3)
        self.assertEqual((self.home.exists(), self.read), (False, []))

    def test_another_readout_is_refused(self):
        at = T.R.file_of(T.places("develop")["work"], "partner, seed 0", "fit")
        was = at.read_bytes()
        self.addCleanup(at.write_bytes, was)
        at.write_bytes(T.R.file_of(at.parent, "partner, seed 1", "fit").read_bytes())
        with self.refused("not the one", ValueError):
            self.go()

    def test_controls_that_answer_otherwise_are_refused(self):
        with mock.patch.object(T, "text_only", lambda *a: {"simple": 0}), self.refused("again", ValueError):
            self.go()

    def test_another_development_report_is_refused(self):
        with mock.patch.object(Q, "DEVELOPED_SHA", "0"), self.refused("of the plan", ValueError):
            self.go()

    def test_the_development_code_is_still_here(self):
        """Every file that the one real development run used is unchanged, so its readouts mean what they meant."""
        was = json.loads((P.HERE / "results" / "shape_development_v1.json").read_text())["receipt"]["code_sha256"]
        self.assertEqual({f: hashlib.sha256((P.HERE.parent / f).read_bytes()).hexdigest() for f in was}, was)

    def test_what_is_refused_at_once(self):
        for args in ((), ("--real", "--tiny"), ("--real", "--work", "x"), ("--real", "--limit", "2"), ("--made-up",), ("--tiny", "--work", "/tmp/none_w")):
            with self.refused(""):
                quiet(N.main, *args)


if __name__ == "__main__":
    unittest.main()

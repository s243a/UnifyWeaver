# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer test's run: the pinned plan, known answers on made-up states, both stages end to end, and the gates."""

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "sentence_shape_transfer"))

import shape_plan as P  # noqa: E402
import shape_pool as S  # noqa: E402
import shape_review as V  # noqa: E402
if torch is not None:
    import shape_run as T  # noqa: E402
    import shape_surface as F  # noqa: E402

if torch is not None:
    learn = F.learn

    def QUICK():
        return learn(seeds=1, steps=3)
HELD = ["equative restrictive", "question", "cleft", "perception", "complement"]


def setUpModule():
    """The readers' gate is slow and has its own tests, so it is asked once."""
    with redirect_stdout(io.StringIO()):
        got = V.five()
    patch = mock.patch.object(V, "five", lambda: got)
    patch.start()
    unittest.addModuleCleanup(patch.stop)


class Plan(unittest.TestCase):
    def test_the_pinned_plan(self):
        p = P.check()
        self.assertEqual({k: v["sentences"] for k, v in p["stages"].items()},
                         {"develop": {"train": 1024, "select": 256, "develop": 256}, "held": {"held": 960, "hidden": 960}})
        self.assertEqual((p["stages"]["held"]["kinds"], len(p["fits"])), (HELD, 12))

    def test_a_changed_rule_is_refused(self):
        for name, value, why in (("LR", 0.01, "numbers"), ("HIGH", (9, 10, 11), "numbers"), ("RULES", {}, "rules")):
            with mock.patch.object(P, name, value), self.assertRaisesRegex(ValueError, why):
                P.check()

    def test_the_development_stage_holds_nothing_held_out(self):
        sents = P.sentences("develop", True)
        held = [p for p in S.load() if p.split == "held"]
        self.assertFalse({s.kind for s in sents} & set(HELD) or {s.verb for s in sents} & {p.verb for p in held})
        self.assertFalse({s.family for s in sents} & {p.sid for p in held})

    def test_a_shut_stage_gives_no_sentence(self):
        for shut, other in (("develop", "held"), ("held", "develop")):
            with mock.patch.object(V, "gate_of", lambda stage: None if stage == shut else {"x": "y"}):       # noqa: B023
                self.assertRaises(SystemExit, P.sentences, shut)
                self.assertTrue(P.sentences(other))

    def test_the_file_opens_no_held_stage_without_its_development_report(self):
        gate = V.gate_of("held")
        if gate is not None:
            report = P.HERE / "results" / "shape_development_v1.json"
            self.assertEqual(hashlib.sha256(report.read_bytes()).hexdigest(), gate["development_sha256"])


@unittest.skipIf(torch is None, "needs torch")
class KnownAnswers(unittest.TestCase):
    """Every rule on made-up states, with one seed, fewer sets and fewer epochs."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        some = {p.sid for split, n in (("train", 16), ("select", 4), ("develop", 4), ("held", 24)) for p in [p for p in S.load() if p.split == split][:n]}
        cls.fit, cls.held = ([s for s in P.sentences(stage, True) if s.family in some] for stage in P.STAGES)

    def go(self, world):
        with mock.patch.object(P, "SEEDS", (0,)), tempfile.TemporaryDirectory() as w, \
                mock.patch.object(F, "learn", QUICK):
            H = T.made_up(self.fit, world, width=80)
            rows = {k: T.Rows(self.fit, H, k) for k in P.STAGES["develop"]}
            got = T.train(rows, w, "stamp", {"lr": 0.005, "limit": 40, "patience": 40}, lambda s: None)
            T.fix_roster(w, "stamp", got)
            G = T.made_up(self.held, world, width=80)
            new = {k: T.Rows(self.held, G, k) for k in P.STAGES["held"]}
            scores = {k: T.score(r, k, w, "stamp", got) for k, r in new.items()}
            return T.report(new["held"], scores["held"], got, 200, "develop"), \
                T.hidden_report(new["held"], new["hidden"], scores["held"], scores["hidden"])

    def test_carried_over_by_the_high_layers_only(self):
        r, hidden = self.go("high")
        self.assertEqual((r["the rule"]["part 1"], r["the rule"]["part 2"]), (True, True))
        self.assertIn("both hold", T.outcome(r["the rule"]))
        self.assertAlmostEqual(r["the rule"]["low"], 0.5, delta=0.05)
        self.assertGreater(r["the rule"]["high, 95% interval"][1], 0.75)
        by = r["share right by layer"]
        self.assertEqual([by[a][0] for a in P.ARMS if a != "role"], [0.5] * 3)
        self.assertLess(by["only the asker in context"][9], 0.6)                         # the mark takes both states
        self.assertAlmostEqual(by["role"][4], by["role"][9], delta=0.06)
        self.assertEqual(set(r["beside the rule"]["without one kind"]), set(HELD))
        self.assertEqual(len(r["beside the rule"]["without one verb"]), 8)
        self.assertEqual({k: v["kinds"] for k, v in r["beside the rule"]["by who does it"].items()},
                         {"first and third": HELD[2:], "second and fourth": HELD[:2]})
        h = hidden["partner"]
        self.assertEqual({k: h[k]["hidden"][0] for k in T.MATCHED}, dict.fromkeys(T.MATCHED, 0.5))
        self.assertAlmostEqual((h["partner"]["hidden"][0] + h["other candidate"]["hidden"][0]) / 2, 0.5, places=4)
        self.assertGreater(h["a candidate"]["hidden"][9], 0.75)

    def test_carried_over_by_every_layer_or_by_none(self):
        for world, parts in (("everywhere", (False, True)), ("nowhere", (False, False))):
            r = self.go(world)[0]["the rule"]
            self.assertEqual((r["part 1"], r["part 2"]), parts, world)


@unittest.skipIf(torch is None, "needs torch")
class Pieces(unittest.TestCase):
    def test_the_questions(self):
        for s in P.sentences("held", True)[::97]:
            for x, right, wrong in F.asks(s):
                self.assertEqual(s.partner[x], right)
                self.assertEqual({right, wrong}, {y for y in range(4) if (y in s.doers) != (x in s.doers)})
            self.assertEqual(sorted(T.hidden_part(s, x) for x in range(4)) if s.hidden >= 0 else sorted(T.ROLES), sorted(T.ROLES))

    def test_the_weights_of_the_means(self):
        """Each set counts alike, and a missing sentence is refused."""
        sents = [s for s in P.sentences("held", True) if s.hidden < 0]
        kinds, sets = HELD, sorted({s.family for s in sents})
        v = np.array([[[kinds.index(s.kind) + 10 * sets.index(s.family) + x - 1.5 for x in range(4)] for s in sents]], dtype=float)
        np.testing.assert_allclose(T.cells(v, sents, kinds, sets)[..., 0], np.arange(5)[:, None] + 10 * np.arange(24))
        with self.assertRaisesRegex(ValueError, "missing"):
            T.cells(v[:, 1:], sents[1:], kinds, sets)

    def test_layer_0_twin_by_twin(self):
        """Errors that cancel over orders, sets or questions are caught, and so is a pair of ties that isn't one."""
        for stage, want in (("held", lambda s: s.hidden < 0), ("held", lambda s: s.hidden >= 0), ("develop", lambda s: s.split == "develop")):
            sents = [s for s in P.sentences(stage, True) if want(s)]
            side, nested = T.twins(sents)
            self.assertTrue(all(sents[i].people == sents[j].people and sents[i].at == sents[j].at for i, j in zip(side, nested)))
            m = np.random.default_rng(0).normal(size=(len(sents), 4))
            m[nested] = -m[side]
            T.check_layer0(m, (side, nested), "x")
            for other in (side[1], side[9]):                                                 # another order, and another set or kind
                bad = m.copy()                                                               # one twin twice right, another twice wrong
                bad[[side[0], nested[0]], 0], bad[[other, nested[side.index(other)]], 0] = 1, -1
                self.assertEqual((bad > 0).mean(), 0.5)
                with self.assertRaisesRegex(ValueError, "one half"):
                    T.check_layer0(bad, (side, nested), "x")
            with self.assertRaisesRegex(ValueError, "one half"):
                T.check_layer0(0 * m, (side, nested), "x")
            tiny = m.copy()
            tiny[[side[0], nested[0]], 2] = 1e-7                                             # within the tolerance, but both count as right
            with self.assertRaisesRegex(ValueError, "one half"):
                T.check_layer0(tiny, (side, nested), "x")
            tiny[[side[0], nested[0]], 2] = 0                                                # a true tie is one half twice
            T.check_layer0(tiny, (side, nested), "x")
            for bad in (np.nan, np.inf):
                tiny[side[0], 2] = bad
                with self.assertRaisesRegex(ValueError, "finite"):
                    T.check_layer0(tiny, (side, nested), "x")
            with self.assertRaisesRegex(ValueError, "twin"):
                T.twins(sents[1:])

    def test_a_margin_that_is_not_a_number_never_becomes_a_score(self):
        sents = [s for s in P.sentences("held", True) if s.hidden >= 0 and s.family == min(p.sid for p in S.load() if p.split == "held")]
        rows = T.Rows(sents, T.made_up(sents, width=80), "hidden")
        prm = {f"{w}|{k}": v.numpy() for w in ("own", "one") for k, v in T.R.start(P.ARMS["partner"], P.LAYERS, 80, 1, 0).items()}
        base = {**prm, "T": np.ones(P.LAYERS), "mean": np.zeros((P.LAYERS, 1, 80), np.float32), "sd": np.ones((P.LAYERS, 1, 80), np.float32)}
        with mock.patch.object(P, "fits", lambda: [("partner, seed 0", "partner", 0)]), tempfile.TemporaryDirectory() as w:
            T.score(rows, "hidden", w, "s", {"partner, seed 0": ({}, base)})
            for which in ("own", "one"):
                bad = {k: v.copy() for k, v in base.items()}
                bad[f"{which}|ask"][5, 0, 0] = np.nan                                        # one layer, one number
                with self.assertRaisesRegex(ValueError, f"{which}, hidden is not finite"):
                    T.score(rows, "hidden", tempfile.mkdtemp(dir=w), "s", {"partner, seed 0": ({}, bad)})
            # a score file whose layer 0 was made one-sided, under a correct digest
            at, stamp = T.R.file_of(w, "partner, seed 0, hidden", "score"), P.sha(["s", "hidden", T.R.Pr.digest_arrays(base)])
            _, got = T.R.keep(at, stamp, None)
            for which in ("own", "one"):
                at.unlink()
                other = {k: v.copy() for k, v in got.items()}
                other[which][0, 0, 0] = 1 - other[which][0, 0, 0]
                T.R.keep(at, stamp, lambda: ({}, other))                                     # noqa: B023
                with self.assertRaisesRegex(ValueError, f"one half: partner, seed 0, {which}"):
                    T.score(rows, "hidden", w, "s", {"partner, seed 0": ({}, base)})

    def test_all_four_outcomes(self):
        g = np.random.default_rng(0).normal(size=(5, 24)) * .01
        said = []
        for low, high in ((.5, .8), (.8, .8), (.1, .45), (.5, .5)):
            c = np.full((5, 24, 13), 0.5)
            c[..., list(P.LOW)], c[..., list(P.HIGH)] = (low + g)[..., None], (high + g[::-1])[..., None]
            said.append(T.outcome(T.rule(c)).split(":")[0])
        self.assertEqual(said, ["both hold", "only part 2", "only part 1", "neither"])

    def test_surface_controls_learn_their_own_shapes_only(self):
        with mock.patch.object(F, "shapes", lambda use, real=F.shapes: {"fit": real}[use](use)):
            learned = F.learn(seeds=1, steps=250)                                            # it asks for no other shape
        before = {k: v.copy() for k, v in learned.items()}
        got = F.apply(learned, "develop")
        self.assertTrue(all(np.array_equal(v, learned[k]) for k, v in before.items()))
        fit = [k for k in got["simple"] if S.EVERY[k[0]].use == "fit"]
        self.assertEqual({got["simple"][k] for k in fit}, {1.0})
        self.assertGreater(np.mean([got["strong"][k] for k in fit]), 0.9)
        self.assertEqual({got["role from places"]["all four places"][k] for k in fit}, {1.0})
        self.assertEqual({k[0] for k in got["simple"]} & set(HELD), set())

    def test_a_tie_counts_one_half_everywhere(self):
        m = [1.0, 0.0, -1.0, 1e-17]
        self.assertEqual(F.credit(m).tolist(), [1, .5, 0, .5])
        self.assertEqual(T.R.credit(torch.tensor(m[:3])).tolist(), [1, .5, 0])


@unittest.skipIf(torch is None, "needs torch")
class Run(unittest.TestCase):
    def go(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return T.main(list(args))

    def test_both_stages_from_receipt_to_report(self):
        """Two epochs, so the scores mean nothing: every file, and every refusal."""
        small = T.made_up
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "made_up", lambda s, w: small(s, w, width=80)), \
                mock.patch.object(F, "learn", QUICK):
            a = ("--made-up", "--limit", "2")
            dev = ("develop", *a, "--work", f"{d}/w1", "--states", f"{d}/S.npy")
            held = ("held", *a, "--work", f"{d}/w2", "--from", f"{d}/w1", "--developed", f"{d}/dev.json")
            self.assertEqual(self.go(*dev, "--out", f"{d}/dev.json"), 0)
            self.assertEqual(self.go(*held, "--out", f"{d}/held.json"), 0)
            one, two = (json.loads(Path(f"{d}/{n}.json").read_text()) for n in ("dev", "held"))
            self.assertEqual((one["kinds"], two["kinds"], len(one["fits"])), (["noun", "conditional"], HELD, 12))
            self.assertNotIn("outcome", one)
            self.assertEqual(two["without BERT"]["shapes of"], "develop")                # a rehearsal leaves the held shapes alone
            self.assertIn("shape_surface.py", " ".join(one["receipt"]["code_sha256"]))
            self.assertEqual(len(two["receipt"]["development_sha256"]), 64)
            with self.assertRaises(SystemExit):                                          # never written over
                self.go(*held, "--resume", "--out", f"{d}/held.json")
            with self.assertRaises(SystemExit):                                          # an old work folder needs --resume
                self.go(*held, "--out", f"{d}/b.json")
            again = tuple(f"{d}/w3" if x == f"{d}/w2" else x for x in held)
            other = json.loads(Path(f"{d}/dev.json").read_text())
            other["receipt"]["libraries"] = {"torch": "0"}
            Path(f"{d}/other.json").write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "another libraries"):
                self.go(*(f"{d}/other.json" if x == f"{d}/dev.json" else x for x in again), "--resume", "--out", f"{d}/b.json")
            fit = next(Path(f"{d}/w1").glob("partner*.fit.npz"))
            shutil.copy(next(Path(f"{d}/w1").glob("only_the_asker*.fit.npz")), fit)      # another readout in its place
            with self.assertRaisesRegex(ValueError, "not the one"):
                self.go(*again, "--resume", "--out", f"{d}/b.json")
            fit.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                self.go(*again, "--resume", "--out", f"{d}/b.json")
            with self.assertRaisesRegex(ValueError, "after the roster"):
                self.go(*dev, "--resume", "--out", f"{d}/b.json")
            H = np.load(f"{d}/S.npy")
            H[0, 1, 1, 0] += 1
            np.save(f"{d}/S.npy", H)
            with self.assertRaisesRegex(ValueError, "changed"):
                self.go(*dev, "--resume", "--out", f"{d}/b.json")
            left = json.loads(Path(f"{d}/w1/incomplete.json").read_text())
            self.assertEqual((len(left["trained"]), left["roster"], len(left["scored"])), (12, True, 12))

    def test_what_is_refused_at_once(self):
        rehearsal = ("--made-up", "--work", "/tmp/none_w", "--out", "/tmp/none_o")
        for args in (("develop",), ("develop", "--work", "x", "--out", "y"), ("develop", "--real", "--made-up"), ("develop", "--real", "--work", "x"),
                     ("held", "--real", "--developed", "x"), ("held", "--real", "--from", "x"), ("develop", "--real", "--limit", "3"),
                     ("develop", "--real", "--states", "s.npy"), ("develop", "--real", "--out", "y"), ("held", *rehearsal),
                     ("held", *rehearsal, "--from", "x"), ("develop", *rehearsal, "--from", "x"), ("develop", *rehearsal, "--tiny"),
                     ("develop", *rehearsal, "--states", "s")):
            with self.assertRaises(SystemExit):
                self.go(*args)

    def test_states_are_looked_at_again(self):
        H = np.ones((2, 4, P.LAYERS, 4), dtype=np.float32)
        seqs, at = [[1, 7, 8, 9, 10, 2]] * 2, [[1, 2, 3, 4]] * 2
        self.assertEqual(T.check_states(H, seqs, at, 4), {"states": 8, "different at layer 0": 4})
        for bad, why in ((H.astype(np.float64), "type"), (H[:1], "shape")):
            with self.assertRaisesRegex(ValueError, why):
                T.check_states(bad, seqs, at, 4)
        H[1, 2, 0, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, "layer 0"):
            T.check_states(H, seqs, at, 4)

    def test_a_random_bert_reads_every_input(self):
        """The tokenizer agrees with the word pieces, [MASK] included, and the states are those of the four people."""
        try:
            model, tok, _ = T.R.random_model(False)
        except ImportError:
            self.skipTest("needs transformers")
        sents = P.sentences("held", True)[::41]
        seqs, at = P.inputs(sents, lambda t: tok(t, add_special_tokens=False)["input_ids"])
        self.assertTrue(any(s.hidden >= 0 for s in sents))
        H, _ = T.R.states(model, seqs, at, batch=16)
        T.check_states(H, seqs, at, 32)
        for i in (0, len(sents) - 1):
            self.assertEqual(tuple(tok.convert_ids_to_tokens([seqs[i][p] for p in at[i]])), sents[i].people)


@unittest.skipIf(torch is None, "needs torch")
class RealGates(unittest.TestCase):
    """The real run's path with a tiny random BERT in the pinned model's place, two epochs, and a folder of its own."""

    def setUp(self):
        try:
            tiny = T.R.random_model(False)
        except ImportError:
            self.skipTest("needs transformers")
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.home, self.gates, self.read, self.at = Path(t.name) / "run", {"develop": None, "held": None}, [], "a" * 40
        fit, states = T.C.fit, T.R.states

        def spy(model, seqs, at):
            self.read.append(P.sha([seqs, at]))
            if self.stop:
                raise T.R.Stopped("planted")
            return states(model, seqs, at)
        self.stop, self.tracked = False, True
        for where, name, new in ((T, "REAL", self.home), (T, "DEVELOPED", Path(t.name) / "approved.json"), (V, "gate_of", lambda s: self.gates[s]),
                                 (T.R, "real_model", lambda: tiny), (T.R, "commit", lambda play: None if play else self.at), (T.R, "states", spy),
                                 (T.R, "before_start", lambda folder, enforce: {}), (F, "learn", QUICK),
                                 (T.C, "fit", lambda *a, **k: fit(*a, **{**k, "limit": 2})),
                                 (T, "git", lambda *a: "" if self.tracked or a[0] != "ls-files" else None)):
            p = mock.patch.object(where, name, new)
            p.start()
            self.addCleanup(p.stop)
        self.inputs = {k: v["inputs_sha256"] for k, v in P.check()["stages"].items()}

    def go(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return T.main([*args])

    @contextlib.contextmanager
    def refused(self, why, error=SystemExit):
        n = len(self.read)
        with self.assertRaisesRegex(error, why):
            yield
        self.assertEqual(len(self.read), n)                                                  # BERT read nothing

    def test_both_gates(self):
        with self.refused("develop stage is shut"):
            self.go("develop", "--real")
        self.gates["develop"] = {"reviewed": "dot"}
        with self.refused("held stage is shut"):
            self.go("held", "--real")
        self.assertFalse(self.home.exists())
        self.assertEqual(self.go("develop", "--real"), 0)
        self.assertEqual(self.read, [self.inputs["develop"]])                                # the development inputs, once, and no held one
        with self.refused("isn't started twice"):
            self.go("develop", "--real")
        with self.refused("needs John's word"):
            self.go("develop", "--real", "--resume")
        report = T.places("develop")["out"]
        text = report.read_bytes()
        was = json.loads(text)
        self.assertEqual(was["receipt"]["places"]["states"], str(self.home / "develop" / "states.npy"))
        with self.refused("held stage is shut"):                                             # a finished development run opens nothing
            self.go("held", "--real")

        def held(sha=None, commit=None, text=text):
            T.DEVELOPED.write_bytes(text)
            self.gates["held"] = {"approved": "John", "development_sha256": sha or hashlib.sha256(text).hexdigest(), "commit": commit or self.at}
            return self.go("held", "--real")
        with self.refused("approved", ValueError):
            held(sha="0" * 64)
        with self.refused("approved", ValueError):
            held(commit="b" * 40)
        self.tracked = False
        with self.refused("part of this checkout", ValueError):
            held()
        self.tracked = True
        for change in (lambda r: r["receipt"].update(stage="held"), lambda r: r["receipt"].update(inputs_sha256=self.inputs["held"]),
                       lambda r: r.update(H_sha256="0"), lambda r: r["roster"]["fits"].pop("partner, seed 0"), lambda r: r.update(receipt_sha256="0")):
            other = json.loads(text)
            change(other)
            with self.refused("fit together", ValueError):
                held(text=json.dumps(other).encode())
        other = json.loads(text)
        other["roster"]["fits"]["partner, seed 0"] = "0"
        with self.refused("not the one in the development report", ValueError):
            held(text=json.dumps(other).encode())
        self.assertFalse(T.places("held")["receipt"].exists())
        with mock.patch.object(F, "apply", wraps=F.apply) as used, mock.patch.object(F, "learn", side_effect=AssertionError("trained")), \
                mock.patch.object(T.C, "fit", side_effect=AssertionError("trained")), \
                mock.patch.object(F, "shapes", lambda use, real=F.shapes: real("develop" if use == "held" else use)):       # leave the held shapes alone
            self.assertEqual(held(), 0)
        self.assertEqual([c.args[1] for c in used.call_args_list], ["held"])                 # the real held stage reports the surface controls
        self.assertEqual(self.read, [self.inputs["develop"], self.inputs["held"]])
        with self.refused("isn't started twice"):
            self.go("held", "--real")

    def test_the_committed_development_report(self):
        """The report of the one real run fits together, and the held stage would take it only on an approval that names it."""
        path = T.HERE / "results" / "shape_development_v1.json"
        sha, plan = hashlib.sha256(path.read_bytes()).hexdigest(), P.check()
        self.assertEqual(sha, "0e0a17966b29a2eaaa8e1c6edfecdee98d2b12d813b673b375c91453df414e0c")
        was = json.loads(path.read_text())
        now = was["receipt"]
        self.assertEqual((now["plan_sha256"], now["commit"], was["rules"]), (P.PLAN_SHA, "ad649b5c80b99b36c91eb9e02693547266f8ec64", P.RULES))
        here = T.HERE.parent
        self.assertEqual({f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in now["code_sha256"]}, now["code_sha256"])
        self.gates["held"] = {"approved": "John", "development_sha256": sha, "commit": now["commit"]}
        self.assertEqual(T.development(path, False, now, plan)[1], sha)
        self.gates["held"]["development_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "approved"):
            T.development(path, False, now, plan)

    def test_the_committed_held_report(self):
        """The one held-out run: what it rested on, its rule read again from its own table, and its fixed outcome."""
        path = T.HERE / "results" / "shape_held_v1.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), "0cdbf36738a8e82b2c72a9fb2da3c13bd8ea7d82349814d9aa23f7df97daf7c4")
        was, held = json.loads(path.read_text()), P.check()["stages"]["held"]
        now, before = was["receipt"], json.loads((T.HERE / "results" / "shape_development_v1.json").read_text())["receipt"]
        self.assertEqual((was["receipt_sha256"], now["stage"], now["inputs_sha256"]), (P.sha(now), "held", held["inputs_sha256"]))
        gate = json.loads((T.HERE / "shape_gate.json").read_text())["held"]
        self.assertEqual((now["gate"], now["development_sha256"]), (gate, gate["development_sha256"]))
        for k in ("plan_sha256", "code_sha256", "libraries", "model", "settings", "threads"):
            self.assertEqual(now[k], before[k], k)
        c = np.array([[was["share right by shape and layer"]["partner"][k][s] for s in S.SHAPES] for k in HELD]).mean(1)
        low, high = T.band(c, P.LOW), T.band(c, P.HIGH)
        rule = was["the rule"]
        self.assertAlmostEqual(low.mean(), rule["low"], 4)
        self.assertAlmostEqual(high.mean(), rule["high, 95% interval"][0], 4)
        self.assertAlmostEqual((high - low).mean(), rule["gain, 95% interval"][0], 4)
        self.assertEqual((rule["part 1"], rule["part 2"], was["outcome"]), (False, True, T.outcome(rule)))

    def test_after_a_stop(self):
        self.gates["develop"] = {"reviewed": "dot"}
        self.stop = True
        self.assertEqual(self.go("develop", "--real"), 3)
        self.stop = False
        for resume in (None, "0" * 64):
            self.gates["develop"] = {"reviewed": "dot", **({"resume": resume} if resume else {})}
            with self.refused("isn't started twice"):
                self.go("develop", "--real")
            with self.refused("needs John's word"):
                self.go("develop", "--real", "--resume")
        receipt = json.loads(T.places("develop")["receipt"].read_text())
        self.gates["develop"]["resume"], self.at = T.attempt("develop"), "c" * 40             # the gate's change is a new commit
        self.stop = True
        self.assertEqual(self.go("develop", "--real", "--resume"), 3)                        # one more attempt, which stops too
        self.stop = False
        with self.refused("needs John's word"):                                              # and has used up the approval
            self.go("develop", "--real", "--resume")
        self.gates["develop"]["resume"] = T.attempt("develop")
        self.assertEqual(self.go("develop", "--real", "--resume"), 0)
        self.assertEqual(json.loads(T.places("develop")["out"].read_text())["receipt"], receipt)
        self.assertEqual(sorted(p.name for p in (self.home / "develop").glob("bert*")), [f"bert_began_to_read{n}.json" for n in ("", "_2", "_3")])
        self.gates["develop"]["resume"] = T.attempt("develop")
        with self.refused("finished"):
            self.go("develop", "--real", "--resume")

    def test_a_busy_machine_uses_nothing_up(self):
        self.gates["develop"] = {"reviewed": "dot"}
        with mock.patch.object(T.R, "before_start", side_effect=T.R.Stopped("busy")):
            self.assertEqual(self.go("develop", "--real"), 3)
        self.assertEqual((self.home.exists(), self.read), (False, []))


if __name__ == "__main__":
    unittest.main()

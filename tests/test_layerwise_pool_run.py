# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The development run's plan and runner, on made-up states and a random tiny BERT."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "layerwise_word_sense"))

try:
    import numpy as np
    import dev_pool as P
    import export_layers as X
    import lens as Ln
    import masking as M
    import metrics as Me
    import pool_plan as Pl
    import pool_run as Pr
except ImportError as e:
    raise unittest.SkipTest(f"needs numpy: {e}")
try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    TORCH = True
except ImportError:
    TORCH = False


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.man = Pl.locked()

    def test_the_pins_refuse_a_changed_plan_or_freeze(self):
        for name in ("PLAN_SHA", "FREEZE_SHA"):
            with mock.patch.object(Pl, name, "0" * 64), self.assertRaisesRegex(ValueError, "not the pinned"):
                Pl.locked()

    def test_every_family_is_scored_once_and_never_by_a_model_that_saw_it(self):
        fids = {f.fid for f in self.plan.families}
        scored = []
        for role in self.plan.role:
            self.assertEqual(set(role), fids)
            scored += [f for f, x in role.items() if x == "score"]
            for w in P.SENSES:
                mine = [x for f, x in role.items() if f.split("/")[0] == w]
                self.assertEqual(mine.count("pick"), 1)
                self.assertGreaterEqual(mine.count("train"), 2)
        self.assertEqual(sorted(scored), sorted(fids))
        for f in Pl.fits():
            rows, _ = Pl.training(self.plan, f)
            self.assertEqual({self.plan.role[f.fold][r.family] for r in rows}, {"train"})

    def test_a_word_with_four_families_is_dealt_two_one_one(self):
        for role in self.plan.role:
            mine = [x for f, x in role.items() if f.startswith("cool/")]
            self.assertEqual(sorted(mine), ["pick", "score", "train", "train"])
        with self.assertRaisesRegex(ValueError, "fewer families"):
            Pl.roles([f for f in self.plan.families if f.word == "cool"][:3], 0)

    def test_folds_do_not_depend_on_the_order_of_the_families(self):
        self.assertEqual(Pl.roles(self.plan.families[::-1], 1), Pl.roles(self.plan.families, 1))

    def test_the_encoded_inputs_keep_families_apart_and_pairs_together(self):
        part = {}
        size = {r.rid: sum(p) for r, p in ((r, self.plan.pieces[r.rid]) for r in self.plan.row.values())}
        for (rid, h), s, p in zip(self.man["keys"], self.man["sequences"], self.man["parts"]):
            if len(h) < size[rid] - 1:            # some context is left
                part.setdefault(tuple(s), set()).add(p)
        self.assertEqual(max(len(v) for v in part.values()), 1)
        at = {(r, tuple(h)): i for i, (r, h) in enumerate(self.man["keys"])}
        for pairs in self.plan.pairs.values():
            self.assertEqual(len(pairs), len(self.plan.families))
            for a, b in pairs:
                self.assertNotEqual(a[0], b[0])
                self.assertEqual(self.man["sequences"][at[a]], self.man["sequences"][at[b]])
                self.assertEqual(self.man["positions"][at[a]], self.man["positions"][at[b]])

    def test_the_manifest_refuses_a_pair_that_is_not_one_input(self):
        a, b = self.plan.families[0].rows
        keys = [(a.rid, ()), (b.rid, ())]
        with self.assertRaisesRegex(ValueError, "should be one input"):
            X.manifest(Pl.ListedTokenizer(), [a, b], {a.rid: a.family, b.rid: b.family}, keys, identical=[tuple(keys)])

    def test_admissible_words_need_agreement_and_a_real_restriction(self):
        r = self.plan.families[0].rows[0]
        i = Pl.R.item_id("blank", Pl.R.show(r, target=False))
        say = lambda *ws: {i: {"fits": list(ws)}}  # noqa: E731
        two = lambda a, b: Pl.admissible(r, (say(*a), say(*b)))  # noqa: E731
        self.assertEqual(two(["cool", "great"], ["great", "cool"]), ("cool", "great"))
        self.assertIsNone(two(["great"], ["cool", "great"]))                          # original not in both
        self.assertIsNone(two(["cool", "a", "b"], ["cool", "c", "d"]))                # little overlap
        many = ["cool", *"abcdefgh"]
        self.assertIsNone(two(many, many))                                            # almost anything fits
        for r in (*self.plan.sense, *self.plan.near):
            if r.admissible is not None:
                self.assertIn(r.word, r.admissible)

    def test_banks_hold_distinct_masks_and_other_words_are_never_hidden(self):
        for r in self.plan.row.values():
            b = self.plan.banks.get(r.rid)
            if b is None:
                self.assertIn("@", r.rid)
                continue
            for c in ("C3", "C4"):
                self.assertEqual(len({m.hidden for m in b[c]}), len(b[c]))
            self.assertEqual("C2" in b, "@" not in r.rid)

    def test_an_epoch_is_the_same_whatever_the_order_of_the_rows(self):
        rows, _ = Pl.training(self.plan, Pl.Fit("mixed", 0, 0, 50))
        a = M.bank_epoch(rows, self.plan.banks, M.MIXTURE, 0, 7)
        b = M.bank_epoch(rows[::-1], self.plan.banks, M.MIXTURE, 0, 7)
        self.assertEqual({m.rid: m for m in a}, {m.rid: m for m in b})
        self.assertNotEqual(a, M.bank_epoch(rows, self.plan.banks, M.MIXTURE, 1, 7))

    def test_a_small_bank_is_not_filled_by_repeats(self):
        r = M.Row("s", ("a", "b", "c", "d"), 0, "a", None, "s", (), ((1, 3),))
        self.assertEqual(len(M.bank(r, [1] * 4, 0, 8)["C3"]), 3)


class Doubt(unittest.TestCase):
    """The uncertainty arm flattens verified pairs only."""

    def test_unknown_rows_get_no_sense_loss_in_any_arm(self):
        plan = Pl.build()
        dic = Pr.build_dictionary(plan, lambda w: np.random.default_rng(int(Pl.order(w)[:8], 16)).normal(size=12))
        r = plan.sense[0]
        unknown = next(x.mask for x in plan.score["sense"]["C3", 0.5] if not x.mask.clue_visible)
        bare = plan.banks[r.rid]["C6"][0]
        ok = {bare.key}
        T = Ln.targets(dic, [plan.row[unknown.rid], r], [unknown, bare], uniform=ok)
        self.assertEqual(T.sense_on.tolist(), [False, True])
        self.assertEqual(sorted(T.sense[1][T.sense[1] > 0].tolist()), [0.5, 0.5])
        self.assertFalse(Ln.targets(dic, [r], [bare]).sense_on.any())
        whole = plan.banks[r.rid]["C1"][0]
        with self.assertRaisesRegex(ValueError, "verified pair"):
            Ln.targets(dic, [r], [whole], uniform={whole.key})

    def test_excess_is_zero_at_even_odds_and_needs_one_distribution(self):
        plan = Pl.build()
        ts = plan.score["sense"]["C6", None]
        p = 0.9
        first = {}
        s = {}
        for x in ts:
            gold = p if first.setdefault(x.row.family, x.row.rid) == x.row.rid else 1 - p
            s[x.key] = np.array([-math.log(0.5), -math.log(gold)])
        with mock.patch.object(Pr, "merge", lambda *a: s):
            ex = Pr.doubt(plan, {}, "mixed", 0, "C6")
        np.testing.assert_allclose(ex[:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(ex[:, 1], -0.5 * math.log(p * (1 - p)) - math.log(2))
        s[ts[0].key] = np.array([0.1, 0.1])
        with mock.patch.object(Pr, "merge", lambda *a: s), self.assertRaisesRegex(ValueError, "two distributions"):
            Pr.doubt(plan, {}, "mixed", 0, "C6")


class Sizing(unittest.TestCase):
    def test_the_formula_and_its_floor(self):
        flat = Pr.sizing(np.tile([0.0, 0.001], 60), 0.05)
        self.assertEqual((flat["sd_used"], flat["families_needed"]), (0.1, 42))
        wide = Pr.sizing(np.random.default_rng(0).normal(0.3, 0.2, 108), 0.05)
        self.assertGreater(wide["sd_upper_80"], wide["sd"])
        self.assertEqual(wide["families_needed"], math.ceil((3.24 * max(wide["sd_upper_80"], 0.1) / 0.05) ** 2))
        self.assertEqual(Pr.sizing(np.random.default_rng(0).normal(-9, 0.2, 108), 0.05)["sd_upper_80"], wide["sd_upper_80"])

    def test_patience_stops_a_fit_and_keeps_its_best_epoch(self):
        import synthetic as Sy
        dic = Sy.dictionary()
        rows, pc = Sy.corpus(2, 0, "a")
        ms = [M.verify(r, p, M.apply(r, p, "C1", None)) for r, p in zip(rows, pc)]
        H = Sy.World(dic).states(rows, ms).transpose(1, 0, 2)
        T = Ln.targets(dic, rows, ms)
        run = lambda **k: Ln.Lens(dic, 4, 30, tau=0.1)  # noqa: E731
        a = run()
        a.fit(lambda t: (H, T), [(1.0, -H, T)], epochs=200, patience=5)      # picking data that gets worse
        self.assertEqual(a.last_epoch, a.best_epoch + 5)
        b = run()
        b.fit(lambda t: (H, T), [(1.0, -H, T)], epochs=a.last_epoch)
        self.assertEqual(b.best_epoch, a.best_epoch)
        for k in a.params:
            np.testing.assert_array_equal(a.params[k], b.params[k])


class Run(unittest.TestCase):
    """The whole run on made-up states, with very short fits."""

    @classmethod
    def setUpClass(cls):
        cls.plan, cls.man = Pl.locked()
        H, dic = Pr.made_up(cls.plan, cls.man, dim=16, hdim=20, n_layers=3)
        cls.data = Pr.Data(cls.plan, cls.man, H, dic, limit=4, patience=2, rank=4)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.got = Pr.run_fits(cls.data, cls.tmp.name, "s", log=lambda s: None)
        cls.out = Pr.report(cls.data, cls.got, delta=0.05, draws=50)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_report_is_complete_and_finite(self):
        json.dumps(self.out, allow_nan=False)
        self.assertEqual(set(self.out["fits"]), {f.name for f in Pl.fits()})
        self.assertGreater(self.out["exact_halves_checked"], 0)
        self.assertEqual(self.out["sizing"]["halves"]["partial"].keys(), self.out["sizing"]["halves"]["intact"].keys())
        self.assertTrue(self.out["whole_sentences_by_word"]["cool"]["very_few"])
        self.assertFalse(self.out["sizing"]["usable"] and self.out["stopping"]["not_settled"])

    def test_controls_know_nothing_where_the_inputs_are_the_same(self):
        self.assertEqual(self.out["controls"]["C6"]["position_length_and_mask"], 0.5)
        self.assertEqual(set(self.out["controls"]["C6"]["raw_states"]), {0.5})
        self.assertEqual(self.out["controls"]["C1"]["raw_states"][0], 0.5)

    def test_finished_fits_are_reused_and_a_changed_or_foreign_one_is_refused(self):
        with mock.patch.object(Pr, "fit", side_effect=AssertionError("fitted again")):
            again = Pr.run_fits(self.data, self.tmp.name, "s", log=lambda s: None)
        self.assertEqual(again.keys(), self.got.keys())
        with self.assertRaisesRegex(ValueError, "another run"):
            Pr.run_fits(self.data, self.tmp.name, "other", fits=Pl.fits()[:1])

    def test_a_missing_fit_or_score_stops_the_report(self):
        some = dict(self.got)
        some.pop("uniform-f0-s0")
        with self.assertRaisesRegex(ValueError, "not every planned fit"):
            Pr.report(self.data, some, delta=0.05)
        rec, arrays = self.got["mixed-f1-s0"]
        for change, what in ((lambda a: a[:, :-1], "tests but scores"), (lambda a: np.where(a == a, np.nan, a), "not finite")):
            bad = dict(self.got, **{"mixed-f1-s0": (rec, {**arrays, "sense|C5|None|joint": change(arrays["sense|C5|None|joint"])})})
            with self.assertRaisesRegex(ValueError, what):
                Pr.h1_differences(self.plan, bad, 0)

    def test_the_differences_are_the_locked_rules_own(self):
        """h1_decision, given the same scores, finds the same two means."""
        man = M.h1_manifest(self.plan.score["sense"], delta=0.05, layers=[1, 2], n_layers=3)
        arm = {}
        for a in ("mixed", "intact"):
            arm[a] = {}
            for c, cell in man["cells"].items():
                s = Pr.merge(self.plan, self.got, a, 1, "sense", c, 0.15 if c in ("C3", "C4") else None, "joint")
                arm[a][c] = {tuple(k): s[tuple(k)] for k, _, _ in cell}
        want = Me.h1_decision(man, arm["mixed"], arm["intact"], locked=man["sha256"], draws=20)
        d, _ = Pr.h1_differences(self.plan, self.got, 1)
        for half in ("intact", "partial"):
            self.assertAlmostEqual(float(d[half].mean()), want[half]["diff"], places=12)

    def test_the_same_fit_twice_is_the_same(self):
        f = Pl.Fit("mixed", 0, 0, 50, Pl.RANK)
        _, a = Pr.fit(self.data, f)
        for k, v in self.got[f.name][1].items():
            np.testing.assert_array_equal(a[k], v)

    def test_a_dictionary_that_breaks_the_temperature_rule_stops_the_run(self):
        with self.assertRaisesRegex(SystemExit, "temperature rule"):
            Pr.gate_tau(Pr.build_dictionary(self.plan, lambda w: 5 + np.random.default_rng(int(Pl.order(w)[:8], 16)).normal(size=8)))

    def test_the_real_run_needs_delta_and_states(self):
        for args in (["--work", "w", "--out", "o"], ["--work", "w", "--out", "o", "--delta", "0.05"],
                     ["--work", "w", "--out", "o", "--delta", "0.05", "--states", "s", "--limit", "5"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                Pr.main(args)


@unittest.skipUnless(TORCH, "needs torch and transformers")
class Tiny(unittest.TestCase):
    """The real exporter and tokenizer code, with random weights."""

    def test_the_real_tokenizer_gives_the_pinned_manifest_and_layer_0_is_exact(self):
        model, tok = Pr.tiny(None)
        plan, man = Pl.locked(tok)
        fam = plan.families[0]
        keep = [i for i, p in enumerate(man["parts"]) if p == fam.fid]
        small = {k: [man[k][i] for i in keep] for k in ("sequences", "positions")}
        H = X.layer_states(model, tok.pad_token_id, small)
        at = {(r, tuple(h)): i for i, (r, h) in enumerate(man["keys"])}
        where = {i: n for n, i in enumerate(keep)}
        a, b = next(p for p in plan.pairs["differing"] if p[0][0].startswith(fam.fid + "/"))
        np.testing.assert_array_equal(H[where[at[a]]], H[where[at[b]]])
        r1, r2 = fam.rows
        np.testing.assert_array_equal(H[where[at[r1.rid, ()]], 0], H[where[at[r2.rid, ()]], 0])
        self.assertGreater(np.abs(H[where[at[r1.rid, ()]], -1] - H[where[at[r2.rid, ()]], -1]).max(), 0)

    def test_layer_0_that_depends_on_the_context_is_refused(self):
        H = np.ones((2, 2, 3), np.float32)
        H[1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "layer 0 differs"):
            X.one_layer0([((1, 5, 2), 1), ((9, 5, 2), 1)], H)


if __name__ == "__main__":
    unittest.main()

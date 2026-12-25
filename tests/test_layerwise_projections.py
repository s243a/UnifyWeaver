# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Layer-wise projections into one dictionary (``examples/layerwise_word_sense``).

Made-up data only. The six input conditions and the evidence rule; exact
agreement with the finished experiments' head (loss, gradients and a whole
training run) when only that part is switched on; finite-difference gradients of
every dictionary; the four scores and the identity that joins them; the primary
decision rule; a planted world whose right answers are known; and (with torch +
transformers) a 13-layer-style export from a tiny random-weight BERT.

Usage (from repo root; numpy; torch + transformers optional):
  python3 -m unittest tests.test_layerwise_projections -v
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "layerwise_word_sense"))
sys.path.insert(0, str(ROOT / "examples" / "masked_sense_mapping"))

import dictionary as D  # noqa: E402
import export_layers as X  # noqa: E402
import geometry as G  # noqa: E402
import head as Hd  # noqa: E402
import lens as Ln  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import synthetic as Sy  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def row(**k):
    d = dict(rid="r", words=("so", "the", "band", "was", "totally", "sick", "last", "night", "."), target=5,
             word="sick", sense="great", family="f", clue_sets=((2,), (6, 7)), phrases=((6, 8),),
             admissible=("sick", "old"))
    return M.Row(**{**d, **k})


PIECES = (1, 1, 1, 1, 2, 1, 1, 3, 1)   # "totally" is pieces 4-5, "night" is 8-10, the target is piece 6
TPOS = 6


class Masking(unittest.TestCase):
    def go(self, c, seed=0, r=None, rate=M.RATE):
        return M.apply(M.check_row(r or row()), PIECES, c, np.random.default_rng(seed), rate)

    def test_shares(self):
        self.assertAlmostEqual(sum(M.MIXTURE.values()), 1.0)
        self.assertEqual([M.MIXTURE[c] for c in M.CONDITIONS], [.5, .15, .1, .1, .1, .05])
        rng = np.random.default_rng(0)
        n = Counter(M.draw(M.MIXTURE, rng) for _ in range(20000))
        for c, p in M.MIXTURE.items():
            self.assertAlmostEqual(n[c] / 20000, p, delta=0.012)
        with self.assertRaises(ValueError):
            M.draw({"C1": 0.5}, rng)

    def test_what_each_condition_hides(self):
        self.assertEqual(self.go("C1").hidden, ())
        self.assertEqual(self.go("C2").hidden, (TPOS,))
        self.assertEqual(self.go("C6").hidden, tuple(p for p in range(12) if p != TPOS))
        self.assertEqual(self.go("C5").hidden, (7, 8, 9, 10))
        words = [range(sum(PIECES[:i]), sum(PIECES[:i + 1])) for i in range(9)]
        for s in range(200):
            for rate in M.TEST_RATES:
                t, w = self.go("C3", s, rate=rate), self.go("C4", s, rate=rate)
                self.assertEqual(len(t.hidden), M.n_to_mask(11, rate))
                self.assertNotIn(TPOS, t.hidden + w.hidden)
                self.assertGreaterEqual(len(w.hidden), M.n_to_mask(11, rate))
                for ps in words:   # a word is hidden whole or not at all
                    self.assertIn(len(set(ps) & set(w.hidden)), (0, len(ps)))

    def test_a_phrase_with_the_target_hides_only_the_rest(self):
        self.assertEqual(self.go("C5", r=row(phrases=((4, 7),))).hidden, (4, 5, 7))

    def test_evidence_rule(self):
        self.assertTrue(self.go("C2").sense_loss)                    # the context still holds a clue
        self.assertTrue(self.go("C5").clue_visible)                  # "band" is left
        gone = self.go("C5", r=row(clue_sets=((6, 7),)))             # the only clue pair is hidden
        self.assertEqual((gone.word_loss, gone.sense_loss), (True, False))
        part = M.apply(row(clue_sets=((6, 7),)), PIECES, "C5", np.random.default_rng(0))
        self.assertFalse(part.clue_visible)
        c6 = self.go("C6")
        self.assertEqual((c6.word_loss, c6.sense_loss), (True, False))
        none = row(clue_sets=())                                     # no marked clue: only C1 trains the sense
        self.assertTrue(self.go("C1", r=none).sense_loss)
        self.assertFalse(self.go("C2", r=none).sense_loss)
        for s in range(100):   # one hidden piece of a clue word is enough to lose it
            m = self.go("C3", s, r=row(clue_sets=((7,),)))
            self.assertEqual(m.clue_visible, not set(m.hidden) & {8, 9, 10})

    def test_masked_target_trains_the_word_only_with_an_admissible_set(self):
        self.assertTrue(self.go("C2").word_loss)
        self.assertFalse(self.go("C2", r=row(admissible=None)).word_loss)
        self.assertTrue(self.go("C3", r=row(admissible=None)).word_loss)

    def test_plain_word_rows_never_train_a_sense(self):
        for c in M.CONDITIONS:
            self.assertFalse(self.go(c, r=row(sense=None)).sense_loss)

    def test_bad_rows_are_refused(self):
        for k in (dict(target=2), dict(clue_sets=((5,),)), dict(clue_sets=((),)), dict(clue_sets=((9,),)),
                  dict(phrases=((3, 4),)), dict(admissible=("old",)),
                  dict(words=("sick",) * 9, target=0)):
            with self.assertRaises(ValueError, msg=str(k)):
                M.check_row(row(**k))
        with self.assertRaises(ValueError):
            M.apply(row(), (1,) * 5 + (2,) + (1,) * 3, "C1", np.random.default_rng(0))
        with self.assertRaises(ValueError):
            self.go("C5", r=row(phrases=()))

    def test_schedule_is_fixed_by_seed_epoch_and_row(self):
        rows, pc = Sy.corpus(2, 0, "tr")
        a, b = M.epoch(rows, pc, M.MIXTURE, 5, 3), M.epoch(rows, pc, M.MIXTURE, 5, 3)
        self.assertEqual(a, b)
        self.assertEqual(a[:7], M.epoch(rows[:7], pc[:7], M.MIXTURE, 5, 3))
        self.assertNotEqual(a, M.epoch(rows, pc, M.MIXTURE, 5, 4))
        self.assertEqual({m.condition for m in M.epoch(rows, pc, M.INTACT, 5, 3)}, {"C1"})
        t = M.fixed_tests(rows, pc, 9)
        self.assertEqual(t, M.fixed_tests(rows, pc, 9))
        self.assertEqual({k for k in t if k[1] is not None}, {(c, r) for c in ("C3", "C4") for r in M.TEST_RATES})

    def test_equal_inputs_share_one_forward_pass(self):
        r = row(phrases=((6, 8),))
        a = M.apply(r, PIECES, "C5", np.random.default_rng(0))
        b = M.Masked("r", "C4", a.hidden, True, True, True)
        self.assertEqual(M.variants([a, b, self.go("C1")]), [a.key, ("r", ())])


def random_batch(dic, n=14, L=3, H=9, seed=0, mix=True):
    """Random states and random but legal targets covering every loss switch."""
    rng = np.random.default_rng(seed)
    multi = [w for w, i in dic.by_word.items() if len(i) > 1]
    single = [w for w, i in dic.by_word.items() if len(i) == 1]
    rows, masks = [], []
    for i in range(n):
        plain = mix and single and i % 4 == 3
        w = str(rng.choice(single if plain else multi))
        s = None if plain else dic.entries[int(rng.choice(dic.by_word[w]))].sense
        c = str(rng.choice(["C1", "C2", "C3"])) if mix else "C2"
        adm = (w, str(rng.choice([x for x in dic.words if x != w]))) if mix and len(dic.words) > 1 else None
        rows.append(M.Row(f"r{i}", (w, "a", "b"), 0, w, s, f"f{i}", admissible=adm))
        masks.append(M.Masked(f"r{i}", c, (), mix, s is not None and (not mix or i % 5 != 0), True))
    return rng.normal(size=(L, n, H)), Ln.targets(dic, rows, masks), rows, masks


def senses_only(kind):
    """A dictionary holding just the inventory's senses, as in the finished runs."""
    ents = [D.Entry(w, s, c) for w, ss in Sy.SENSES.items() for s, c in ss]
    return D.Dictionary(ents, Sy.lexicon(), Sy.ANCHORS, kind)


class SameHeadAsPartA(unittest.TestCase):
    """With one layer, C2 only, no word loss and only the inventory's senses in the
    dictionary, this is masked_sense_mapping/head.py."""
    ARMS = {"halfway": "halfway", "word": "word", "anchor": "anchor", "learned": "rotation_free",
            "untied_sense": "free_shared"}

    def setUp(self):
        self.inv = Hd.Inventory([Hd.Sense(w, s, c) for w, ss in Sy.SENSES.items() for s, c in ss], Sy.ANCHORS)
        rng = np.random.default_rng(4)
        pick = rng.integers(len(self.inv.senses), size=50)
        self.words = [self.inv.senses[i].word for i in pick]
        self.names = [self.inv.senses[i].name for i in pick]
        centre = rng.normal(size=(len(self.inv.senses), 11))
        self.H = centre[pick] + rng.normal(size=(50, 11))

    def pair(self, arm):
        kind = self.ARMS[arm]
        dic = senses_only(kind)
        h = Hd.Head(self.inv, Sy.lexicon(), arm, 11, tau=0.1, seed=0)
        m = Ln.Lens(dic, 1, 11, tau=0.1, seed=0)
        rows = [M.Row(str(i), (w, "a"), 0, w, s, str(i)) for i, (w, s) in enumerate(zip(self.words, self.names))]
        masks = [M.Masked(str(i), "C2", (0,), False, True, True) for i in range(50)]
        return h, m, (lambda a, b: (self.H[None, a:b], Ln.targets(dic, rows[a:b], masks[a:b])))

    def test_same_start_loss_and_gradients(self):
        for arm in self.ARMS:
            h, m, cut = self.pair(arm)
            np.testing.assert_array_equal(h.params["W"], m.params["W"][0])
            np.testing.assert_allclose(h.keys(), m.keys(), atol=1e-12)
            lh, gh = h.loss_and_grads(h.params, self.H, self.words, h._labels(self.words, self.names))
            lm, gm = m.loss_and_grads(m.params, *cut(0, 50))
            self.assertAlmostEqual(lh, float(lm[0]), places=12, msg=arm)
            np.testing.assert_allclose(gh["W"], gm["W"][0], atol=1e-12)
            np.testing.assert_allclose(gh["b"], gm["b"][0], atol=1e-12)
            for k in ("phi", ):
                if k in gh:
                    np.testing.assert_allclose(gh[k], gm[k], atol=1e-12)

    def test_same_training_run(self):
        for arm in ("halfway", "learned"):
            h, m, cut = self.pair(arm)
            h.fit(self.H[:35], self.words[:35], self.names[:35], self.H[35:], self.words[35:], self.names[35:],
                  epochs=60, lr=0.05)
            m.fit(lambda t: cut(0, 35), cut(35, 50), epochs=60, lr=0.05)
            self.assertEqual(h.best_epoch, m.best_epoch)
            np.testing.assert_allclose(h.params["W"], m.params["W"][0], atol=1e-8)
            np.testing.assert_allclose(h.keys(), m.keys(), atol=1e-8)


class LensTest(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(1)
        for kind in D.KINDS:
            for rank in (None, 4):
                dic = Sy.dictionary(kind)
                m = Ln.Lens(dic, 3, 9, tau=0.2, seed=2, rank=rank)
                H, T, _, _ = random_batch(dic)
                prm = {k: v + 0.05 * rng.normal(size=v.shape) for k, v in m.params.items()}
                _, g = m.loss_and_grads(prm, H, T)
                self.assertEqual(set(g), set(prm))
                for k, v in prm.items():
                    for _ in range(6):
                        ix = tuple(int(rng.integers(s)) for s in v.shape)
                        lo, hi = {**prm, k: v.copy()}, {**prm, k: v.copy()}
                        lo[k][ix] -= 1e-5
                        hi[k][ix] += 1e-5
                        num = (m.loss_and_grads(hi, H, T, grads=False)[0].sum()
                               - m.loss_and_grads(lo, H, T, grads=False)[0].sum()) / 2e-5
                        self.assertAlmostEqual(g[k][ix], num, places=5, msg=f"{kind} {rank} {k} {ix}")

    def test_word_and_sense_terms_add_up_to_the_joint(self):
        dic = Sy.dictionary()
        m = Ln.Lens(dic, 2, 9, tau=0.1, seed=0)
        rows = [M.Row(str(i), (e.word, "a"), 0, e.word, e.sense, str(i))
                for i, e in enumerate(dic.entries) if e.sense is not None]
        masks = [M.Masked(r.rid, "C1", (), True, True, True) for r in rows]
        H = np.random.default_rng(0).normal(size=(2, len(rows), 9))
        loss, _ = m.loss_and_grads(m.params, H, Ln.targets(dic, rows, masks))
        # Direct: every entry's score carries -log(senses of its word).
        Z = m.queries(H) @ m.keys().T / 0.1 - np.log(dic.n_senses)
        logp = Z - np.log(np.exp(Z).sum(-1, keepdims=True))
        gold = [dic.index[f"{r.word}/{r.sense}"] for r in rows]
        np.testing.assert_allclose(loss, -logp[:, np.arange(len(rows)), gold].mean(1), atol=1e-12)

    def test_layers_do_not_touch_each_other_under_a_fixed_dictionary(self):
        dic = Sy.dictionary()
        m = Ln.Lens(dic, 3, 9, seed=0)
        H, T, _, _ = random_batch(dic)
        _, g = m.loss_and_grads(m.params, H, T)
        H2 = H.copy()
        H2[1] += 1.0
        _, g2 = m.loss_and_grads(m.params, H2, T)
        np.testing.assert_array_equal(g["W"][[0, 2]], g2["W"][[0, 2]])
        self.assertGreater(np.abs(g["W"][1] - g2["W"][1]).max(), 1e-6)

    def test_shared_numbers_get_the_sum_over_layers(self):
        for kind, k in (("additive", "rho"), ("rotation_free", "phi"), ("rotation_inside", "psi")):
            dic = Sy.dictionary(kind)
            m = Ln.Lens(dic, 3, 9, seed=0)
            H, T, _, _ = random_batch(dic)
            _, g = m.loss_and_grads(m.params, H, T)
            per = m.scalar_gradients(H, T)[k]
            self.assertEqual(per.shape, (3, 3))
            np.testing.assert_allclose(per.sum(0), g[k], atol=1e-12)

    def test_rows_without_evidence(self):
        dic = Sy.dictionary()
        r = [M.Row("a", ("sick", "x"), 0, "sick", "great", "f")]
        k = [M.Masked("a", "C6", (1,), True, False, False)]
        off, uni = Ln.targets(dic, r, k), Ln.targets(dic, r, k, no_evidence="uniform")
        self.assertFalse(off.sense_on[0])
        self.assertTrue(uni.sense_on[0])
        np.testing.assert_allclose(uni.sense[0, dic.by_word["sick"]], [0.5, 0.5])
        with self.assertRaises(ValueError):
            Ln.targets(dic, r, [M.Masked("b", "C6", (1,), True, False, False)])

    def test_masked_target_accepts_every_admissible_word(self):
        dic = Sy.dictionary()
        r = M.Row("a", ("sick", "x"), 0, "sick", "great", "f", admissible=("sick", "w1"))
        t2 = Ln.targets(dic, [r], [M.Masked("a", "C2", (0,), True, True, True)])
        t1 = Ln.targets(dic, [r], [M.Masked("a", "C1", (), True, True, True)])
        self.assertEqual(set(np.flatnonzero(t2.accept[0])), set(dic.by_word["sick"] + dic.by_word["w1"]))
        self.assertEqual(set(np.flatnonzero(t1.accept[0])), set(dic.by_word["sick"]))

    def test_refusals(self):
        dic = Sy.dictionary()
        m = Ln.Lens(dic, 2, 9)
        with self.assertRaises(G.Refused):
            m.project({**m.params, "W": m.params["W"] * 0}, np.ones((2, 1, 9)))
        with self.assertRaises(ValueError):
            m.queries(np.ones((3, 1, 9)))
        with self.assertRaises(G.Refused):
            Ln.Lens(dic, 2, 9, tau=0.0)
        with self.assertRaises(KeyError):
            Ln.Store([("a", ())], np.zeros((1, 2, 9))).get([M.Masked("a", "C2", (0,), True, True, True)])


class Metrics(unittest.TestCase):
    def test_joint_is_word_times_sense_ties_included(self):
        rng = np.random.default_rng(0)
        for kind in ("halfway", "word", "anchor"):   # word and anchor have identical entries
            dic = Sy.dictionary(kind)
            K = dic.keys({})
            multi = [e for e in dic.entries if e.sense is not None]
            pick = [multi[int(i)] for i in rng.integers(len(multi), size=400)]
            Q = np.stack([K[dic.index[e.eid]] for e in pick]) + rng.normal(size=(400, K.shape[1])) * 0.15
            Q[:60] = K[[dic.index[e.eid] for e in pick[:60]]]   # exact hits, so exact ties
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
            s = Me.score_rows(dic, Q, K, [e.word for e in pick], [e.sense for e in pick], 0.05)
            np.testing.assert_allclose(s["joint"], s["word"] * s["sense"], atol=1e-12)
            self.assertTrue(np.all(s["joint"] <= s["word"] + 1e-12))
            if kind == "halfway":
                np.testing.assert_array_equal(s["joint"][:60], 1.0)
                np.testing.assert_allclose(s["margin_norm"][:60], 1.0, atol=1e-5)
                self.assertTrue(0 < s["joint"].mean() < 1)
            if kind == "word":
                np.testing.assert_array_equal(s["sense"], 0.5)
                self.assertTrue(np.all(np.isnan(s["margin_norm"])))
            if kind == "anchor":   # sick/great is awesome, so the word is a coin toss at best
                i = next(j for j in range(60) if pick[j].eid == "sick/great")
                self.assertAlmostEqual(s["word"][i], 1 / 4)   # great x 2, excellent, awesome

    def test_plain_words_have_no_sense_score(self):
        dic = Sy.dictionary()
        K = dic.keys({})
        s = Me.score_rows(dic, K[[dic.index["w1"]]], K, ["w1"], [None], 0.05)
        self.assertEqual((s["word"][0], s["joint"][0]), (1.0, 1.0))
        self.assertTrue(np.isnan(s["sense"][0]) and np.isnan(s["margin_deg"][0]))
        with self.assertRaises(KeyError):
            Me.score_rows(dic, K[:1], K, ["nowhere"], [None], 0.05)

    def test_sense_count_correction(self):
        # Between a two-sense word and a plain one, equally near: the plain total loses only by the count.
        lex = {"a": np.array([1.0, 0, 0]), "v": np.array([1.0, 0.02, 0]), "p": np.array([0, 0, 1.0])}
        dic = D.Dictionary([D.Entry("a", "s", None), D.Entry("a", "t", "c"), D.Entry("p", None, None)],
                           lex, {"c": "v"}, "halfway")
        q = np.array([[1.0, 0.005, 1.0]])
        q /= np.linalg.norm(q)
        s = Me.score_rows(dic, q, dic.keys({}), ["a"], ["s"], 0.5)
        self.assertEqual(s["word_total_raw"][0], 1.0)
        Z = np.exp(q @ dic.keys({}).T / 0.5)[0]
        self.assertEqual(s["word_total"][0], float(Z[:2].mean() > Z[2]))

    def test_family_means_weigh_masks_then_sentences_then_conditions(self):
        v = np.array([[1.0, 0.0, 0.0, 1.0]])
        fm = Me.family_means(v, ["a", "a", "a", "b"], ["f", "f", "f", "f"])
        self.assertAlmostEqual(fm["f"][0], (1 / 3 + 1) / 2)
        part, left = Me.partial_family_means({"C3": {"f": np.array([1.0]), "g": np.array([1.0])},
                                              "C4": {"f": np.array([0.0]), "g": np.array([0.0])},
                                              "C5": {"f": np.array([0.5])}})
        self.assertAlmostEqual(part["f"][0], 0.5)
        self.assertEqual(left, ["g"])

    def h1(self, d_c1, d_part, **k):
        rng = np.random.default_rng(0)
        fams = [f"f{i}" for i in range(150)]
        base = {f: np.array([0.0, 0.7, 0.7]) for f in fams}
        up = lambda d: {f: base[f] + np.array([9.0, d, d]) + 0.1 * rng.normal(size=3) for f in fams}  # noqa: E731
        a = dict(delta=0.05, layers=[1, 2], expected=fams, draws=2000)
        return Me.h1_decision(up(d_c1), base, up(d_part), base, **{**a, **k})

    def test_primary_rule_needs_both_halves_and_every_family(self):
        self.assertTrue(self.h1(0.0, 0.1)["supported"])
        self.assertFalse(self.h1(-0.1, 0.1)["supported"])   # loses too much on intact sentences
        self.assertFalse(self.h1(0.0, 0.0)["supported"])    # no gain on masked ones
        r = self.h1(0.0, 0.1, expected=[f"f{i}" for i in range(151)])
        self.assertIsNone(r["supported"])
        self.assertEqual(r["intact"]["missing"], ["f150"])
        with self.assertRaises(ValueError):
            self.h1(0.0, 0.1, delta=0.0)

    def test_simultaneous_band_is_wider_than_one_layer(self):
        d = np.random.default_rng(0).normal(size=(80, 12))
        b = Me.simultaneous_band(d, draws=2000)
        _, lo, _, _ = Me.paired_bootstrap(d, draws=2000)
        self.assertGreater(b["critical"], 2.3)
        self.assertTrue(np.all(b["low"] < lo))

    def test_simple_baseline_uses_only_what_it_is_given(self):
        rng = np.random.default_rng(0)
        X_ = Me.simple_features(rng.integers(6, 14, 200), rng.integers(0, 6, 200), np.zeros(200))
        s = ["great" if x[1] > 0.5 else "ill" for x in X_]   # here the sense follows sentence length
        got = Me.simple_baseline(X_[:120], ["sick"] * 120, s[:120], X_[120:], ["sick"] * 80, s[120:])
        self.assertGreater(got.mean(), 0.8)
        r = rng.choice(["great", "ill"], 200).tolist()       # and here it follows nothing
        got = Me.simple_baseline(X_[:120], ["sick"] * 120, r[:120], X_[120:], ["sick"] * 80, r[120:])
        self.assertLess(abs(got.mean() - 0.5), 0.17)


class PlantedWorld(unittest.TestCase):
    """The pipeline end to end where the right answers are known."""

    @classmethod
    def setUpClass(cls):
        dic = Sy.dictionary()
        cls.world = Sy.World(dic)
        cls.dic = dic
        tr, tp = Sy.corpus(6, 1, "train")
        va, vp = Sy.corpus(2, 2, "val")
        cls.te, cls.tep = Sy.corpus(8, 3, "test", words=("w1", "w2"))
        cls.tests = M.fixed_tests(cls.te, cls.tep, 0, n_draws=2)
        va1 = [M.apply(r, p, "C1", None) for r, p in zip(va, vp)]
        cls.fit = {}
        for arm, mix in (("mixed", M.MIXTURE), ("intact", M.INTACT)):
            sched = [M.epoch(tr, tp, mix, 0, t) for t in range(1, 81)]
            masks = {m.key: m for e in sched for m in e}
            store = Ln.Store(list(masks), cls.world.states(tr, list(masks.values())))
            model = Ln.Lens(dic, 4, 30, tau=0.05, seed=0)
            sel = (cls.world.states(va, va1).transpose(1, 0, 2), Ln.targets(dic, va, va1))
            model.fit(lambda t: (store.get(sched[t - 1]), Ln.targets(dic, tr, sched[t - 1])), sel,
                      epochs=80, lr=0.05)
            cls.fit[arm] = model

    def score(self, arm, key, keep=lambda r, m: True):
        got = [(self.te[i], m) for i, m in self.tests[key] if keep(self.te[i], m)]
        H = self.world.states([r for r, _ in {r.rid: (r, 0) for r, _ in got}.values()], [m for _, m in got])
        return Me.score_layers(self.fit[arm], H.transpose(1, 0, 2), [r.word for r, _ in got],
                               [r.sense for r, _ in got])

    def test_word_everywhere_sense_only_above_layer_zero(self):
        s = self.score("mixed", ("C1", None), lambda r, m: r.sense is not None)
        self.assertTrue(np.all(s["word"].mean(1) > 0.9), s["word"].mean(1))
        self.assertLess(abs(s["sense"][0].mean() - 0.5), 0.12)
        self.assertGreater(s["sense"][-1].mean(), 0.95)
        np.testing.assert_allclose(s["joint"], s["word"] * s["sense"], atol=1e-12)

    def test_masked_context_leaves_the_word_but_no_sense(self):
        s = self.score("mixed", ("C6", None), lambda r, m: r.sense is not None)
        self.assertGreater(s["word"][-1].mean(), 0.9)
        self.assertLess(abs(s["sense"][-1].mean() - 0.5), 0.12)

    def test_masked_target_leaves_the_sense(self):
        s = self.score("mixed", ("C2", None), lambda r, m: r.sense is not None)
        self.assertGreater(s["sense"][-1].mean(), 0.9)

    def test_unseen_words_need_more_trained_words_than_dimensions(self):
        """Naming a word that was never trained needs a projection that the trained
        words pin down: 10 words cannot do it in 24 dimensions, 60 can."""
        others = tuple(f"w{i}" for i in range(80))
        dic = Sy.dictionary(others=others)
        world = Sy.World(dic, n_layers=1, seed=1)

        def make(ws, k, tag):
            rows = [M.Row(f"{tag}{w}/{j}", (w, "a", "b"), 0, w, None, f"{tag}{w}") for w in ws for j in range(k)]
            masks = [M.apply(r, [1, 1, 1], "C1", None) for r in rows]
            return world.states(rows, masks).transpose(1, 0, 2), Ln.targets(dic, rows, masks), rows

        got = {}
        for n in (10, 60):
            m = Ln.Lens(dic, 1, 30, tau=0.05, seed=0)
            train, val = make(others[:n], 6, "t")[:2], make(others[:n], 2, "v")[:2]
            m.fit(lambda t: train, val, epochs=120, lr=0.05)
            for part, ws in (("seen", others[:10]), ("unseen", others[70:])):
                H, _, rows = make(ws, 6, "e")
                got[n, part] = Me.score_layers(m, H, [r.word for r in rows], [None] * len(rows))["word"].mean()
        self.assertGreater(got[10, "seen"], 0.95)
        self.assertLess(got[10, "unseen"], 0.3)
        self.assertGreater(got[60, "unseen"], 0.8)

    def test_primary_rule_runs_on_real_shapes(self):
        fam = {}
        for arm in self.fit:
            for name in ("C1", "C3", "C4", "C5"):
                key = (name, None if name in ("C1", "C5") else 0.15)
                keep = lambda r, m: r.sense is not None and m.clue_visible  # noqa: E731
                got = [self.te[i] for i, m in self.tests[key] if keep(self.te[i], m)]
                s = self.score(arm, key, keep)
                fam[arm, name] = Me.family_means(s["joint"], [r.rid for r in got], [r.family for r in got])
        part = {a: Me.partial_family_means({c: fam[a, c] for c in Me.PARTIAL})[0] for a in self.fit}
        exp = sorted(part["mixed"])
        r = Me.h1_decision(fam["mixed", "C1"], fam["intact", "C1"], part["mixed"], part["intact"],
                           delta=0.05, layers=[1, 2, 3], expected=exp, draws=500)
        self.assertIn(r["supported"], (True, False))
        self.assertTrue(r["intact"]["available"] and r["partial"]["available"])


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers")
class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import locked_run as L
        cls.rows = [M.check_row(M.Row("a", tuple("that band was so sick last night .".split()), 4, "sick", "great", "a")),
                    M.check_row(M.Row("b", tuple("he got sick on the boat .".split()), 2, "sick", "ill", "b"))]
        cls.model, cls.tok = L.tiny_bert([r.text for r in cls.rows], hidden=16, layers=3)
        cls.keys = [("a", ()), ("b", ()), ("a", (4,)), ("a", (0, 1, 2, 3, 5, 6, 7)), ("b", (2,)), ("b", (0, 5))]
        cls.H, cls.seqs = X.layer_states(cls.model, cls.tok, cls.rows, cls.keys, batch_size=2)

    def test_every_layer_at_the_target(self):
        self.assertEqual(self.H.shape, (6, 4, 16))
        self.assertEqual(len(set(self.seqs)), 6)
        ids = self.tok(self.rows[1].text, return_tensors="pt")
        with torch.no_grad():
            hs = self.model(**ids, output_hidden_states=True).hidden_states
        for l in range(4):
            np.testing.assert_allclose(self.H[1, l], hs[l][0, 3].numpy(), atol=1e-5)

    def test_batching_and_padding_do_not_matter(self):
        H, seqs = X.layer_states(self.model, self.tok, self.rows, self.keys, batch_size=6)
        np.testing.assert_allclose(H, self.H, atol=1e-5)
        self.assertEqual(seqs, self.seqs)

    def test_layer_zero_sees_no_context(self):
        np.testing.assert_allclose(self.H[0, 0], self.H[3, 0], atol=1e-6)    # context masked or not
        self.assertGreater(np.abs(self.H[0, 3] - self.H[3, 3]).max(), 1e-4)
        self.assertGreater(np.abs(self.H[0, 0] - self.H[2, 0]).max(), 1e-4)  # target masked

    def test_round_trip_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            X.save(p, self.keys, self.H, self.seqs, {"model": "tiny"})
            keys, H, meta = X.load(p, model="tiny")
            self.assertEqual(keys, self.keys)
            np.testing.assert_array_equal(H, self.H)
            with self.assertRaises(ValueError):
                X.load(p, model="bert-base-uncased")
        with self.assertRaises(ValueError):
            X.layer_states(self.model, self.tok, self.rows, [("a", (99,))])
        with self.assertRaises(ValueError):
            X.tokenize(self.tok, M.Row("c", ("zzz", "sick"), 1, "sick", "ill", "c"))


if __name__ == "__main__":
    unittest.main()

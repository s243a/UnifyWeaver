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

import json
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
import layer_pilot as Lp  # noqa: E402
import head as Hd  # noqa: E402
import lens as Ln  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import replicate_v1 as Rp  # noqa: E402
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

    def test_masks_depend_on_the_row_and_not_on_its_place(self):
        rows, pc = Sy.corpus(2, 0, "tr")
        a = M.epoch(rows, pc, M.MIXTURE, 5, 3)
        self.assertEqual(a, M.epoch(rows, pc, M.MIXTURE, 5, 3))
        self.assertNotEqual(a, M.epoch(rows, pc, M.MIXTURE, 5, 4))
        self.assertNotEqual(a, M.epoch(rows, pc, M.MIXTURE, 6, 3))
        self.assertEqual({m.condition for m in M.epoch(rows, pc, M.INTACT, 5, 3)}, {"C1"})
        new = M.Row(**{**rows[0].__dict__, "rid": "inserted"})
        order = np.random.default_rng(0).permutation(len(rows))
        for rs, ps in (([rows[i] for i in order], [pc[i] for i in order]), ([new] + rows, [pc[0]] + pc)):
            by = {m.rid: m for m in M.epoch(rs, ps, M.MIXTURE, 5, 3)}
            self.assertEqual([by[r.rid] for r in rows], a)
            t, u = M.fixed_tests(rows, pc, 9), M.fixed_tests(rs, ps, 9)
            for k in t:
                got = {x.key: x.mask for x in u[k]}
                self.assertEqual([got[x.key] for x in t[k]], [x.mask for x in t[k]])
        self.assertEqual({k for k in t if k[1] is not None}, {(c, q) for c in ("C3", "C4") for q in M.TEST_RATES})

    def test_mismatched_inputs_are_refused(self):
        rows, pc = Sy.corpus(1, 0, "tr")
        for rs, ps in ((rows, pc[:-1]), (rows + rows[:1], pc + pc[:1]), (rows, pc[:-1] + [pc[-1] + [1]])):
            with self.assertRaises(ValueError):
                M.epoch(rs, ps, M.MIXTURE, 0, 1)
            with self.assertRaises(ValueError):
                M.fixed_tests(rs, ps, 0)

    def test_a_mask_record_must_match_its_hidden_pieces(self):
        r = row(clue_sets=((7,),))
        good = M.Masked("r", "C3", (9,), True, False, False)   # the middle piece of the clue word
        self.assertEqual(M.verify(r, PIECES, good), good)
        for k in (dict(clue_visible=True), dict(sense_loss=True), dict(word_loss=False), dict(rid="q"),
                  dict(hidden=(6,)), dict(hidden=(9, 9)), dict(hidden=(40,)), dict(hidden=())):
            with self.assertRaises(ValueError, msg=str(k)):
                M.verify(r, PIECES, M.Masked(**{**good.__dict__, **k}))

    def test_selection_is_half_intact_and_half_partly_masked(self):
        rows, pc = Sy.corpus(2, 0, "val")
        b = M.selection_blocks(rows, pc, 0)
        self.assertEqual([w for w, _ in b], [0.5] + [0.5 / 3] * 3)
        self.assertAlmostEqual(sum(w for w, _ in M.selection_blocks(rows, pc, 0, pool_c3_c4=True)), 1.0)
        for _, ts in b[1:]:
            self.assertTrue(all(x.mask.clue_visible for x in ts if x.row.sense))
        test = {x.mask.key for x in M.fixed_tests(rows, pc, 0)[("C3", 0.15)]}
        self.assertNotEqual({x.mask.key for x in b[1][1]} | {x.mask.key for x in b[2][1]}, test)

    def test_two_phrase_marks_with_one_mask_count_once(self):
        r = row(phrases=((3, 5), (2, 4), (6, 8), (6, 8)))      # the third and fourth hide the same pieces
        same = row(rid="s", phrases=((4, 6), (4, 6)))
        self.assertEqual(len(M.phrase_masks(r, PIECES)), 3)
        t = M.fixed_tests([r, same], [PIECES] * 2, 0)
        got = [x.mask.hidden for x in t["C5", None]]
        self.assertEqual((len(got), len(set(got))), (4, 4))
        self.assertEqual(len({x.key for x in t["C5", None]}), 4)
        c5 = M.inventory([r, same], [PIECES] * 2, t)["cells"]["C5"]
        self.assertEqual((c5["phrase_marks"], c5["marks_that_repeat_a_mask"]), (6, 2))
        self.assertEqual(c5["phrases_around_the_target"],
                         sum(a <= x.target < b for x in (r, same) for a, b in x.phrases))

    def test_inventory_shows_when_two_conditions_are_one(self):
        rows, _ = Sy.corpus(2, 0, "x")
        one = [[1] * len(r.words) for r in rows]
        tests = M.fixed_tests(rows, one, 0)
        inv = M.inventory(rows, one, tests, [M.epoch(rows, one, M.MIXTURE, 0, t) for t in range(3)])
        self.assertEqual(inv["cells"]["C4@0.15"]["could_be_c3_share"], 1.0)
        two = [[1] + [3] * (len(r.words) - 1) for r in rows]   # every context word in three pieces
        inv2 = M.inventory(rows, two, M.fixed_tests(rows, two, 0))
        self.assertLess(inv2["cells"]["C4@0.15"]["could_be_c3_share"], 1.0)
        self.assertEqual(inv["cells"]["C6"]["clue_kept"], 0)
        self.assertGreater(inv["distinct_row_masks"]["training"], len(rows))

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
            m.fit(lambda t: cut(0, 35), [(1.0, *cut(35, 50))], epochs=60, lr=0.05)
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

    def test_single_precision_gives_the_same_loss_and_gradients(self):
        for kind in ("halfway", "rotation_free", "free_per_layer"):
            dic = Sy.dictionary(kind)
            H, T, _, _ = random_batch(dic)
            a, b = Ln.Lens(dic, 3, 9), Ln.Lens(dic, 3, 9, dtype=np.float32)
            (la, ga), (lb, gb) = a.loss_and_grads(a.params, H, T), b.loss_and_grads(b.params, H, T)
            np.testing.assert_allclose(la, lb, rtol=1e-4)
            for k in ga:
                self.assertEqual(gb[k].dtype, np.float32)
                np.testing.assert_allclose(ga[k], gb[k], atol=1e-3 * max(1e-3, np.abs(ga[k]).max()))

    def test_key_exposure_counts_pushes_without_positives(self):
        dic = Sy.dictionary("free_shared")
        rows = [M.Row("a", ("sick", "x"), 0, "sick", "great", "f"), M.Row("b", ("w1", "x"), 0, "w1", None, "g")]
        masks = [M.Masked("a", "C1", (), True, True, False), M.Masked("b", "C1", (), True, False, False)]
        e = Ln.key_exposure(dic, [Ln.targets(dic, rows, masks)])
        self.assertEqual(e["sick/great"], {"toward": 1, "away_only": 1})
        self.assertEqual(e["cool/chilly"], {"toward": 0, "away_only": 2})   # never trained, still pushed
        m = Ln.Lens(dic, 1, 9, seed=0)
        _, g = m.loss_and_grads(m.params, np.random.default_rng(0).normal(size=(1, 2, 9)), Ln.targets(dic, rows, masks))
        self.assertGreater(np.abs(g["R"][list(dic.sense_rows).index(dic.index["cool/chilly"])]).max(), 0)

    def test_refusals(self):
        dic = Sy.dictionary()
        m = Ln.Lens(dic, 2, 9)
        H, T, rows, masks = random_batch(dic, L=2)
        with self.assertRaises(ValueError):
            m.loss_and_grads(m.params, H[:, :-1], T)
        with self.assertRaises(ValueError):
            Ln.targets(dic, rows, masks[:-1])
        for w in ((0.5,), (0.7, 0.7), ()):
            with self.assertRaises(ValueError):
                m.fit(lambda t: (H, T), [(x, H, T) for x in w], epochs=1)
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

    def test_family_means_weigh_masks_then_sentences(self):
        cell = [[["a", "C3", .15, d], "f", []] for d in range(3)] + [[["b", "C3", .15, 0], "f", []]]
        got = {("a", "C3", .15, 0): [1.0], ("a", "C3", .15, 1): [0.0], ("a", "C3", .15, 2): [0.0],
               ("b", "C3", .15, 0): [1.0]}
        self.assertAlmostEqual(Me.locked_family_scores(cell, got, n_layers=1)["f"][0], (1 / 3 + 1) / 2)
        less, more = dict(got), {**got, ("c", "C3", .15, 0): [1.0]}
        less.popitem()
        nan = {**got, ("b", "C3", .15, 0): [np.nan]}
        for bad in (less, more, nan):
            with self.assertRaises(ValueError):
                Me.locked_family_scores(cell, bad, n_layers=1)
        with self.assertRaises(ValueError):
            Me.locked_family_scores(cell, got, n_layers=2)
        with self.assertRaises(ValueError):
            Me.locked_family_scores(cell + cell[:1], got, n_layers=1)

    def test_collect_refuses_a_wrong_count_or_a_repeat(self):
        rows, pc = Sy.corpus(1, 0, "x")
        ts = M.fixed_tests(rows, pc, 0)["C1", None]
        self.assertEqual(len(Me.collect(ts, np.zeros((3, len(ts))))), len(ts))
        for t, v in ((ts, np.zeros((3, len(ts) - 1))), (ts[:2] + ts[:1], np.zeros((3, 3))), (ts, np.zeros(len(ts)))):
            with self.assertRaises(ValueError):
                Me.collect(t, v)

    def h1_case(self, pool=False, **k):
        """150 families; f149 has no clue left in C5, so it is ineligible up front."""
        rows = [row(rid=f"r{i}", family=f"f{i}", clue_sets=(((2,), (6, 7)) if i < 149 else ((6, 7),)))
                for i in range(150)]
        return M.h1_manifest(M.fixed_tests(rows, [PIECES] * 150, 0), pool_c3_c4=pool,
                             **{**dict(delta=0.05, layers=[1, 2], n_layers=3), **k})

    def scores(self, man, d, seed=0):
        """Joint credit per locked key for a mixed arm that is d better per condition."""
        rng, mixed, intact = np.random.default_rng(seed), {}, {}
        for c, cell in man["cells"].items():
            intact[c] = {tuple(k): np.array([0.0, 0.4, 0.4]) for k, _, _ in cell}
            mixed[c] = {k: np.clip(v + np.array([1.0, d[c], d[c]]) + 0.05 * rng.normal(size=3), 0, 1) for k, v in intact[c].items()}
        return mixed, intact

    def test_primary_rule_needs_both_halves(self):
        man = self.h1_case()
        self.assertEqual((len(man["families"]), man["ineligible"]), (149, ["f149"]))
        run = lambda c1, p: Me.h1_decision(  # noqa: E731
            man, *self.scores(man, {"C1": c1, "C3": p, "C4": p, "C5": p}), locked=man["sha256"], draws=2000)
        self.assertTrue(run(0.0, 0.1)["supported"])
        self.assertFalse(run(-0.1, 0.1)["supported"])   # loses too much on intact sentences
        self.assertFalse(run(0.0, 0.0)["supported"])    # no gain on masked ones
        for k in (dict(delta=0.0), dict(layers=[]), dict(layers=[1, 1]), dict(layers=[3])):
            with self.assertRaises(ValueError):
                self.h1_case(**k)

    def test_primary_rule_refuses_anything_but_the_locked_tests(self):
        man = self.h1_case()
        a = dict(locked=man["sha256"], draws=100)
        d = {"C1": 0.0, "C3": 0.1, "C4": 0.1, "C5": 0.1}
        mixed, intact = self.scores(man, d)
        gone = {**mixed, "C3": dict(list(mixed["C3"].items())[1:])}
        with self.assertRaises(ValueError):
            Me.h1_decision(man, gone, intact, **a)
        with self.assertRaises(ValueError):
            Me.h1_decision(man, mixed, {k: v for k, v in intact.items() if k != "C5"}, **a)
        for change in ({"families": man["families"][:-1]}, {"weights": {"C3": 1.0, "C4": 0.0, "C5": 0.0}},
                       {"layers": [2]}, {"delta": 0.5}):
            with self.assertRaises(ValueError):
                Me.h1_decision({**man, **change}, mixed, intact, **a)
        other = self.h1_case(layers=[2])             # agrees with its own digest, but was not locked
        with self.assertRaises(ValueError):
            Me.h1_decision(other, mixed, intact, **a)
        k = next(iter(mixed["C1"]))
        for v in (np.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                Me.h1_decision(man, {**mixed, "C1": {**mixed["C1"], k: np.array([v, 0.5, 0.5])}}, intact, **a)

    def test_pooled_conditions_share_one_weight(self):
        d = {"C1": 0.0, "C3": 0.4, "C4": 0.4, "C5": 0.0}
        got = [Me.h1_decision(m, *self.scores(m, d), locked=m["sha256"], draws=200)["partial"]["diff"]
               for m in (self.h1_case(), self.h1_case(pool=True))]
        self.assertAlmostEqual(got[0], 0.8 / 3, delta=0.02)
        self.assertAlmostEqual(got[1], 0.2, delta=0.02)

    def test_simultaneous_band_is_wider_than_one_layer(self):
        d = np.random.default_rng(0).normal(size=(80, 12))
        b = Me.simultaneous_band(d, draws=2000)
        _, lo, _, _ = Me.paired_bootstrap(d, draws=2000)
        self.assertGreater(b["critical"], 2.3)
        self.assertTrue(np.all(b["low"] < lo))

    def test_simple_baseline_finds_a_shortcut_and_only_a_shortcut(self):
        rng = np.random.default_rng(0)
        n, p = rng.integers(8, 14, 300), rng.integers(0, 6, 300)
        hid = [sorted(rng.choice([q for q in range(k) if q != t], 2, replace=False)) for k, t in zip(n, p)]
        X_ = Me.shortcut_features(n, p, hid)
        rules = {"length": [k > 10 for k in n], "pattern": [t + 1 in h for t, h in zip(p, hid)],
                 "nothing": rng.random(300) < 0.5}
        for name, y in rules.items():
            s = ["great" if v else "ill" for v in y]
            got = Me.simple_baseline(X_[:200], ["sick"] * 200, s[:200], X_[200:], ["sick"] * 100, s[200:]).mean()
            if name == "nothing":
                self.assertLess(abs(got - 0.5), 0.17)
            else:
                self.assertGreater(got, 0.9, name)
        with self.assertRaises(ValueError):
            Me.shortcut_features(n, p, hid[:-1])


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
        cls.fit = {}
        for arm, mix in (("mixed", M.MIXTURE), ("intact", M.INTACT)):
            sched = [M.epoch(tr, tp, mix, 0, t) for t in range(1, 81)]
            masks = {m.key: m for e in sched for m in e}
            store = Ln.Store(list(masks), cls.world.states(tr, list(masks.values())))
            model = Ln.Lens(dic, 4, 30, tau=0.05, seed=0)
            sel = [(w, cls.world.states(va, [x.mask for x in ts]).transpose(1, 0, 2),
                    Ln.targets(dic, [x.row for x in ts], [x.mask for x in ts]))
                   for w, ts in M.selection_blocks(va, vp, 0)]
            model.fit(lambda t: (store.get(sched[t - 1]), Ln.targets(dic, tr, sched[t - 1])), sel,
                      epochs=80, lr=0.05)
            cls.fit[arm] = model

    def score(self, arm, ts):
        rows = list({x.row.rid: x.row for x in ts}.values())
        H = self.world.states(rows, [x.mask for x in ts]).transpose(1, 0, 2)
        return Me.score_layers(self.fit[arm], H, [x.row.word for x in ts], [x.row.sense for x in ts])

    def senses(self, *key):
        return [x for x in self.tests[key] if x.row.sense is not None]

    def test_word_everywhere_sense_only_above_layer_zero(self):
        s = self.score("mixed", self.senses("C1", None))
        self.assertTrue(np.all(s["word"].mean(1) > 0.9), s["word"].mean(1))
        self.assertLess(abs(s["sense"][0].mean() - 0.5), 0.12)
        self.assertGreater(s["sense"][-1].mean(), 0.95)
        np.testing.assert_allclose(s["joint"], s["word"] * s["sense"], atol=1e-12)

    def test_masked_context_leaves_the_word_but_no_sense(self):
        s = self.score("mixed", self.senses("C6", None))
        self.assertGreater(s["word"][-1].mean(), 0.9)
        self.assertLess(abs(s["sense"][-1].mean() - 0.5), 0.12)

    def test_masked_target_leaves_the_sense(self):
        s = self.score("mixed", self.senses("C2", None))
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
            m.fit(lambda t: train, [(1.0, *val)], epochs=120, lr=0.05)
            for part, ws in (("seen", others[:10]), ("unseen", others[70:])):
                H, _, rows = make(ws, 6, "e")
                got[n, part] = Me.score_layers(m, H, [r.word for r in rows], [None] * len(rows))["word"].mean()
        self.assertGreater(got[10, "seen"], 0.95)
        self.assertLess(got[10, "unseen"], 0.3)
        self.assertGreater(got[60, "unseen"], 0.8)

    def test_primary_rule_on_locked_tests(self):
        a = dict(delta=0.05, layers=[1, 2, 3], n_layers=4)
        man = M.h1_manifest(self.tests, **a)
        self.assertEqual(man, M.h1_manifest(M.fixed_tests(self.te[::-1], self.tep[::-1], 0, n_draws=2), **a))
        locked = {c: {tuple(k) for k, _, _ in v} for c, v in man["cells"].items()}
        got = {}
        for arm in self.fit:
            got[arm] = {}
            for c in locked:
                ts = [x for x in self.tests[c, None if c in ("C1", "C5") else 0.15] if x.key in locked[c]]
                got[arm][c] = Me.collect(ts, self.score(arm, ts)["joint"])
        r = Me.h1_decision(man, got["mixed"], got["intact"], locked=man["sha256"], draws=500)
        self.assertIn(r["supported"], (True, False))
        self.assertEqual(r["families"], len(man["families"]))
        same = Me.h1_decision(man, got["mixed"], got["mixed"], locked=man["sha256"], draws=500)
        self.assertEqual((same["partial"]["diff"], same["supported"]), (0.0, False))


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers")
class LayerPilot(unittest.TestCase):
    """layer_pilot.py on a tiny random BERT: the whole path, two short fits."""
    @classmethod
    def setUpClass(cls):
        texts = [s[1] for s in Lp.sentences()] + sorted(Lp.W.OTHER_WORDS) + sorted(Lp.DC.all_words())
        cls.model, cls.tok = Lp.L.tiny_bert(texts, hidden=16, layers=1)
        cls.rows, cls.parts, cls.plain = Lp.build_rows(cls.tok)
        pieces = [X.tokenize(cls.tok, r)[1] for r in cls.rows]
        cls.inputs = Lp.every_input(cls.rows, pieces)
        cls.man = X.manifest(cls.tok, cls.rows, cls.parts, M.variants([m for v in cls.inputs.values() for m in v]))
        cls.store = Lp.Store(cls.man, X.layer_states(cls.model, cls.tok.pad_token_id, cls.man, batch_size=256))

    def test_rows_keep_to_the_fixed_rules(self):
        by = {}
        for r in self.rows:
            by.setdefault(self.parts[r.rid], []).append(r)
        self.assertEqual({p: sum(r.sense is not None for r in v) for p, v in by.items()},
                         {"train": 297, "val": 108, "test": 108, "crossed": 192})
        self.assertTrue(all(r.sense is not None for r in by["crossed"]))
        for p in ("train", "val"):
            words = Counter(r.word for r in by[p] if r.sense is None and "/" in r.rid[3:])
            self.assertFalse([w for w in words if Lp.held_out(w)])
            self.assertLessEqual(max(words.values()), Lp.CAP)
        self.assertGreater(len({r.word for r in by["test"]} - {r.word for r in by["train"]}), 50)
        hidden = {m.rid for m in self.inputs["C2"]}
        self.assertEqual(hidden, {r.rid for r in self.rows if r.sense is not None})

    def test_whole_run(self):
        E = self.model.get_input_embeddings().weight.detach().numpy()
        arms = {k: v for k, v in Lp.ARMS.items() if k in ("halfway/intact", "halfway/mixed")}
        out = Lp.run(self.tok, E, self.store, self.rows, self.parts, self.plain, arms=arms, epochs=2, draws=50,
                     log=lambda s: None)
        json.dumps(out, allow_nan=False)
        self.assertEqual(set(out["arms"]), set(arms))
        for rec in out["arms"].values():
            c = rec["cells"]["crossed_v4/C1/sense words"]
            self.assertEqual((c["rows"], c["joint"]["families"], len(c["joint"]["mean"])), (192, 48, 2))
            for w, s, j in zip(c["word"]["mean"], c["sense"]["mean"], c["joint"]["mean"]):
                self.assertLessEqual(j, min(w, s) + 1e-9)
        self.assertIn("corpus_v2/C2/sense words/sense", out["mixed_minus_intact"])
        self.assertEqual(len(out["controls"]), 6)

    def test_raw_centroids_find_a_planted_sense(self):
        rng = np.random.default_rng(0)
        c = {"a": rng.normal(size=(2, 8)), "b": rng.normal(size=(2, 8))}
        s = ["a", "b"] * 20
        H = np.stack([c[x] for x in s], axis=1) + 0.1 * rng.normal(size=(2, 40, 8))
        got = Lp.raw_centroids(H[:, :30], ["w"] * 30, s[:30], H[:, 30:], ["w"] * 10, s[30:])
        self.assertEqual(got.mean(), 1.0)


class Replication(unittest.TestCase):
    """replicate_v1.py on small made-up states: short fits, one support size."""
    @classmethod
    def setUpClass(cls):
        cls.states, cls.lex, cls.fz, cls.rk = Rp.made_up(dim=40)
        cls.kw = dict(fz=cls.fz, rk=cls.rk, ks=(2,), epochs=25,
                      bootstrap={"draws": 200, "seed": 1})
        cls.old = Rp.L.run(cls.states, cls.lex, **cls.kw)
        cls.new = Rp.run_new(cls.states, cls.lex, **cls.kw)

    def test_new_head_gives_the_old_report(self):
        r = Rp.result(self.old, self.new)
        self.assertTrue(r["reproduced"], r["different"][:3])
        self.assertGreater(r["values_compared"], 5000)
        self.assertLess(r["largest_accepted_or_seen_difference"], 1e-9)
        self.assertIs(Rp.L.Hd.Head, Hd.Head)            # the old head is back in place

    def test_one_epoch_less_is_not_a_reproduction(self):
        other = Rp.run_new(self.states, self.lex, **{**self.kw, "epochs": 24})
        self.assertFalse(Rp.result(self.old, other)["reproduced"])

    def test_the_old_loss_never_runs(self):
        inv = Rp.L.inventory()
        for arm in Rp.KIND:
            h = Rp.LensHead(inv, self.lex, arm, 40, tau=0.1, seed=0)
            with self.assertRaises(RuntimeError):
                h.loss_and_grads(h.params, None, None, None)
            np.testing.assert_allclose(h.keys(), Hd.Head(inv, self.lex, arm, 40).keys(), atol=1e-12)

    def test_concept_keys_gradient(self):
        inv = Rp.L.inventory()
        dic = Rp.LensHead(inv, self.lex, "untied_concept", 40, tau=0.1, seed=0).lens.dic
        rng = np.random.default_rng(0)
        R = dic.init(1)["R"] + 0.05 * rng.normal(size=dic.init(1)["R"].shape)
        A = rng.normal(size=(len(dic), 40))             # loss = sum(A * keys)
        g = dic.back({"R": R}, dic.keys({"R": R}), A)["R"]
        for _ in range(8):
            ix = tuple(int(rng.integers(n)) for n in R.shape)
            lo, hi = R.copy(), R.copy()
            lo[ix] -= 1e-6
            hi[ix] += 1e-6
            num = (np.sum(A * dic.keys({"R": hi})) - np.sum(A * dic.keys({"R": lo}))) / 2e-6
            self.assertAlmostEqual(g[ix], num, places=5)

    def test_comparison_accepts_rounding_and_nothing_else(self):
        want = {"a": [1, 0.5, None], "b": {"c": "win", "d": True}}
        same = lambda got: not Rp.compare(want, got)[0]  # noqa: E731
        self.assertTrue(same({"a": [1, 0.5 + 1e-8, None], "b": {"c": "win", "d": True}}))
        for got in ({"a": [1, 0.51, None], "b": want["b"]}, {"a": [2, 0.5, None], "b": want["b"]},
                    {"a": [1, 0.5, 0.0], "b": want["b"]}, {"a": [1, 0.5], "b": want["b"]},
                    {"a": want["a"], "b": {"c": "tie", "d": True}}, {"a": want["a"], "b": {"c": "win", "d": 1}},
                    {"a": want["a"]}, {"a": [1, float("nan"), None], "b": want["b"]}):
            self.assertFalse(same(got), got)

    def test_features_must_come_from_the_pinned_export(self):
        import export_features as Xf
        items = [Rp.L.Item(t, w) for t, w in Rp.L.feature_items(self.fz, self.rk)]
        inv = Rp.L.inventory()
        with tempfile.TemporaryDirectory() as tmp:
            p, out = Path(tmp) / "f.npz", Path(tmp) / "r.json"
            H = np.stack([self.states[i.text, i.word] for i in items]).astype(np.float32)
            E = np.stack([self.lex[w] for w in inv.words()]).astype(np.float32)
            words = [i.word for i in items]
            meta = dict(format=Xf.FORMAT, n=len(items), hidden=40, lex_dim=40, lex_words=inv.words(), words=words,
                        corpus_sha256=Xf.sha([i.text for i in items]),
                        items_sha256=Xf.sha([[i.text, i.word] for i in items]),
                        masked_seq_sha256=[str(i) for i in range(len(items))], H_sha256=Xf.sha(H),
                        E_sha256=Xf.sha(E), inventory_sha256=Xf.inventory_sha(inv), revision=Rp.L.PINNED["revision"])
            np.savez(p, H=H, E=E, meta=np.array(json.dumps(meta)))
            with self.assertRaises(Rp.L.LockRefused):
                Rp.main(["--features", str(p), "--out", str(out)])
            self.assertFalse(out.exists())


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers")
class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import locked_run as L
        cls.rows = [M.check_row(M.Row("a", tuple("that band was so sick last night .".split()), 4, "sick", "great", "a")),
                    M.check_row(M.Row("b", tuple("he got sick on the boat .".split()), 2, "sick", "ill", "b"))]
        cls.parts = {"a": "train", "b": "test"}
        cls.model, cls.tok = L.tiny_bert([r.text for r in cls.rows], hidden=16, layers=3)
        cls.keys = [("a", ()), ("b", ()), ("a", (4,)), ("a", (0, 1, 2, 3, 5, 6, 7)), ("b", (2,)), ("b", (0, 5))]
        cls.man = X.manifest(cls.tok, cls.rows, cls.parts, cls.keys)
        cls.H = X.layer_states(cls.model, cls.tok.pad_token_id, cls.man, batch_size=2)
        cls.who = X.identity(cls.model, cls.tok, "tiny", None)

    def test_every_layer_at_the_target(self):
        self.assertEqual(self.H.shape, (6, 4, 16))
        self.assertEqual(self.man["distinct_inputs"], 6)
        ids = self.tok(self.rows[1].text, return_tensors="pt")
        self.assertEqual(ids["input_ids"][0].tolist(), self.man["sequences"][1])
        with torch.no_grad():
            hs = self.model(**ids, output_hidden_states=True).hidden_states
        for l in range(4):
            np.testing.assert_allclose(self.H[1, l], hs[l][0, 3].numpy(), atol=1e-5)

    def test_batching_and_padding_do_not_matter(self):
        np.testing.assert_allclose(X.layer_states(self.model, self.tok.pad_token_id, self.man, batch_size=6),
                                   self.H, atol=1e-5)

    def test_layer_zero_sees_no_context(self):
        np.testing.assert_allclose(self.H[0, 0], self.H[3, 0], atol=1e-6)    # context masked or not
        self.assertGreater(np.abs(self.H[0, 3] - self.H[3, 3]).max(), 1e-4)
        self.assertGreater(np.abs(self.H[0, 0] - self.H[2, 0]).max(), 1e-4)  # target masked

    def test_one_input_may_not_be_in_two_parts(self):
        twin = M.Row("t", self.rows[0].words, 4, "sick", "great", "other family")
        rows = self.rows + [twin]
        with self.assertRaises(ValueError):
            X.manifest(self.tok, rows, {**self.parts, "t": "test"}, self.keys + [("t", ())])
        same = X.manifest(self.tok, rows, {**self.parts, "t": "train"}, self.keys + [("t", ())])
        self.assertEqual((len(same["keys"]), same["distinct_inputs"]), (7, 6))
        H = X.layer_states(self.model, self.tok.pad_token_id, same)
        np.testing.assert_array_equal(H[6], H[0])
        # The same sentence about another of its words is still the same sentence.
        about = M.Row("o", self.rows[0].words, 1, "band", None, "z")
        with self.assertRaises(ValueError):
            X.manifest(self.tok, [self.rows[0], about], {"a": "train", "o": "test"}, [("a", ()), ("o", ())])
        both = X.manifest(self.tok, [self.rows[0], about], {"a": "train", "o": "train"}, [("a", ()), ("o", ())])
        self.assertEqual(both["distinct_inputs"], 2)
        # Different sentences can become one input once their differences are hidden.
        near = M.Row("n", tuple("that band was so sick last boat .".split()), 4, "sick", "great", "z")
        with self.assertRaises(ValueError):
            X.manifest(self.tok, [self.rows[0], near], {"a": "train", "n": "test"}, [("a", (6,)), ("n", (6,))])

    def test_inputs_with_no_context_may_repeat_across_parts(self):
        other = M.Row("o", tuple("that boat was so sick last boat .".split()), 4, "sick", "ill", "o")
        rows, parts = [self.rows[0], other], {"a": "train", "o": "test"}
        bare = X.manifest(self.tok, rows, parts, [(r, (0, 1, 2, 3, 5, 6, 7)) for r in "ao"])
        self.assertEqual((bare["distinct_inputs"], bare["context_free_in_several_parts"]), (1, 1))
        for hidden in ((0, 1, 2, 3, 5, 6), (0, 1, 2, 3, 4, 5, 6)):     # the full stop is left, target seen or not
            with self.assertRaises(ValueError):
                X.manifest(self.tok, rows, parts, [(r, hidden) for r in "ao"])

    def test_bad_manifests_are_refused(self):
        for keys in ([("a", (99,))], [("a", (3, 2))], [("a", ()), ("a", ())], [("zz", ())]):
            with self.assertRaises(ValueError, msg=str(keys)):
                X.manifest(self.tok, self.rows, self.parts, keys)
        with self.assertRaises(ValueError):
            X.manifest(self.tok, self.rows, {"a": "train"}, self.keys)
        with self.assertRaises(ValueError):
            X.tokenize(self.tok, M.Row("c", ("zzz", "sick"), 1, "sick", "ill", "c"))

    def test_file_is_bound_to_model_inputs_and_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            lock = dict(locked=self.man["sha256"])
            X.export(p, self.model, self.tok, "tiny", None, self.man, expect=self.who, **lock)
            keys, H, meta = X.load(p, self.man, expect=self.who, **lock)
            self.assertEqual(keys, self.keys)
            np.testing.assert_allclose(H, self.H, atol=1e-5)
            for k in X.IDENTITY:                             # any other model, commit, vocabulary or table
                with self.assertRaises(ValueError, msg=k):
                    X.load(p, self.man, expect={**self.who, k: "other"}, **lock)
                with self.assertRaises(ValueError, msg=k):
                    X.export(Path(tmp) / "n.npz", self.model, self.tok, "tiny", None, self.man,
                             expect={**self.who, k: "other"}, **lock)
            self.assertFalse((Path(tmp) / "n.npz").exists())
            with self.assertRaises(ValueError):              # another order of the same inputs
                X.load(p, X.manifest(self.tok, self.rows, self.parts, self.keys[::-1]), expect=self.who, **lock)
            other = X.manifest(self.tok, self.rows, self.parts, self.keys[::-1])
            with self.assertRaises(ValueError):              # locked, but not the one that was exported
                X.load(p, other, expect=self.who, locked=other["sha256"])
            with self.assertRaises(ValueError):              # an edited manifest
                X.load(p, {**self.man, "positions": [1] * 6}, expect=self.who, **lock)
            for change in ("scale", "zero", "nan"):
                H2 = H.copy()
                H2[2, 1] = {"scale": H2[2, 1] * 1.01, "zero": 0.0, "nan": np.nan}[change]
                m2 = dict(meta) if change == "scale" else dict(meta, H_sha256=X.sha(H2))
                np.savez(p, H=H2, meta=np.array(json.dumps(m2)))
                with self.assertRaises(ValueError, msg=change):
                    X.load(p, self.man, expect=self.who, **lock)

    def test_the_real_pin_refuses_a_tiny_model(self):
        pin = X.pinned()
        self.assertEqual((pin["layers"], pin["hidden"]), (13, 768))
        self.assertEqual(pin["resolved_commit"], "86b5e0934494bd15c9632b12f734a8a67f723594")
        with self.assertRaises(ValueError):
            X.export("/dev/null", self.model, self.tok, "bert-base-uncased", pin["revision"], self.man, expect=pin,
                     locked=self.man["sha256"])


if __name__ == "__main__":
    unittest.main()

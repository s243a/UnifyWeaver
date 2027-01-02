# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The locked test's plan and runner, on scores with known answers and made-up states."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "examples" / "layerwise_word_sense"
sys.path.insert(0, str(HERE))

try:
    import numpy as np
    import dev_pool as P
    import export_layers as X
    import locked_plan as Lp
    import locked_pool as T
    import locked_run as Lr
    import locked_set as S
    import masking as M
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

PLAN, MAN, H1 = Lp.locked()
MAIN, SIDE, OUT = Lp.the_set()
ROLE = PLAN.role[0]


class Plan(unittest.TestCase):
    def test_the_pins_refuse_a_changed_file(self):
        for name in ("PLAN_SHA", "H1_FILE_SHA"):
            with mock.patch.object(Lp, name, "0" * 64), self.assertRaisesRegex(ValueError, "not the pinned plan"):
                Lp.locked()
        Lp.the_set.cache_clear()
        with mock.patch.object(Lp, "SET_SHA", "0" * 64), self.assertRaisesRegex(ValueError, "not the pinned set"):
            Lp.the_set()

    def test_a_set_file_with_a_main_and_a_held_family_swapped_is_refused(self):
        """Also when the altered list itself is what the manifest is asked for, and also
        if the altered file's digest had been pinned."""
        z = json.loads(S.OUT.read_text())
        a, b = z["main"][0], next(f for f in z["held"] if f.startswith(z["main"][0].split("/")[0]))
        z["main"][0], z["held"][z["held"].index(b)] = b, a
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "set.json"
            bad.write_text(json.dumps(z, indent=1) + "\n")
            with mock.patch.object(S, "OUT", bad):
                with self.assertRaisesRegex(ValueError, "not what the pool and the two reviews give"):
                    S.manifest(z["main"], z["awkward"])
                Lp.the_set.cache_clear()
                with self.assertRaisesRegex(ValueError, "not the pinned set"):
                    Lp.the_set()
                with mock.patch.object(Lp, "SET_SHA", Lp.file_sha(bad)), self.assertRaisesRegex(ValueError, "two reviews give"):
                    Lp.the_set()
        self.assertEqual(Lp.the_set(), (MAIN, SIDE, OUT))

    def test_every_family_has_one_role_and_fifty_are_excluded(self):
        z = json.loads(S.OUT.read_text())
        by = {r: {f for f, x in ROLE.items() if x == r} for r in ("train", "pick", "score", "side")}
        self.assertEqual({k: len(v) for k, v in by.items()}, {"train": 92, "pick": 16, "score": 48, "side": 14})
        self.assertEqual(by["score"], set(z["main"]))
        self.assertEqual(by["side"], set(z["awkward"]))
        self.assertEqual(by["train"] | by["pick"], set(Pl.receipt()["families"]))
        self.assertEqual(len(OUT), 50)
        self.assertLess(set(z["held"]), OUT)
        self.assertFalse(OUT & set(ROLE))
        self.assertEqual({f.split("/")[0] for f in by["pick"]}, set(P.SENSES))
        self.assertEqual(Lp.roles([f for f in PLAN.families if ROLE[f.fid] in ("train", "pick")][::-1]),
                         {f: r for f, r in ROLE.items() if r in ("train", "pick")})

    def test_the_order_of_the_set_does_not_change_the_plan(self):
        self.assertEqual(S.manifest([f.fid for f in MAIN][::-1], [f.fid for f in SIDE][::-1]),
                         {"main": [f.fid for f in MAIN], "awkward": [f.fid for f in SIDE]})

    def test_excluded_families_are_refused_by_name_everywhere(self):
        for f in sorted(OUT):
            with self.assertRaisesRegex(ValueError, "must stay unread"):
                Lp.guard([MAIN[0].fid, f])
        bad = sorted(OUT)[0]
        man = dict(MAN, parts=[bad, *MAN["parts"][1:]])
        with self.assertRaisesRegex(ValueError, "must stay unread"):
            Lp.unread(man)
        for who, only in ((MAIN[0].fid, "train"), (SIDE[0].fid, "score"), (next(iter(ROLE)), "score")):
            with self.assertRaisesRegex(ValueError, "another role"):
                Lp.guard([who], only)

    def test_an_excluded_sentence_is_found_under_another_name_and_behind_masks(self):
        v = P.vocabulary()
        for f in [f for f in T.load() if f.fid in OUT][::9]:
            for r in (*f.rows, f.neighbour):
                s = [v["[CLS]"], *P.ids(r), v["[SEP]"]]
                t = 1 + sum(P.pieces(r)[:r.target])
                near = t + 1 if t + 2 < len(s) else t - 1
                look = lambda hide: Lp.unread(dict(MAN, positions=[*MAN["positions"], t], sequences=[  # noqa: B023, E731
                    *MAN["sequences"], [v["[MASK]"] if i in hide else x for i, x in enumerate(s)]]))  # noqa: B023
                inside = set(range(1, len(s) - 1))
                for hide in ((), (1, 2, 3), (t,), inside - {t, near}, inside - {near}):    # down to one piece of context
                    with self.assertRaisesRegex(ValueError, "excluded sentence"):
                        look(hide)
                look(inside - {t})            # C6, the target alone: the one input that may be shared
                look(inside)

    def test_the_only_inputs_without_context_are_c6(self):
        v = P.vocabulary()
        bare = [k for k, s, p in zip(MAN["keys"], MAN["sequences"], MAN["positions"])
                if all(t == v["[MASK]"] for i, t in enumerate(s) if i not in (0, p, len(s) - 1))]
        self.assertGreater(len(bare), 0)
        for rid, h in bare:
            at = sum(PLAN.pieces[rid][:PLAN.row[rid].target])
            self.assertEqual(set(h), set(range(sum(PLAN.pieces[rid]))) - {at})

    def test_h1_has_exactly_the_48_families_and_delta(self):
        z = json.loads(Lp.H1.read_text())
        self.assertEqual(z["h1"]["families"], sorted(f.fid for f in MAIN))
        self.assertEqual((z["h1"]["delta"], z["h1"]["layers"], z["h1"]["n_layers"]), (0.05, list(range(1, 13)), 13))
        self.assertEqual({r for c in z["h1"]["cells"].values() for (r, *_), _, _ in c} - set(z["sentences"]), set())
        self.assertEqual(len(z["sentences"]), 96)

    def test_no_test_family_is_trained_on_or_picks_and_no_sentence_is_in_two_families(self):
        rows, able = Lp.training(PLAN)
        self.assertEqual({ROLE[r.family] for r in rows}, {"train"})
        self.assertEqual({ROLE[x.row.family] for _, ts in PLAN.pick[0] for x in ts}, {"pick"})
        self.assertFalse(any(Pl.held_out(w) for w in able))
        rid = {r.rid for r in rows}
        self.assertEqual(set(PLAN.banks), rid)
        for kind, who in (("sense", "score"), ("near", "score"), ("plain", "score"), ("side", "side")):
            self.assertEqual({ROLE[x.row.family] for ts in PLAN.score[kind].values() for x in ts}, {who})
        # Sentences are compared by exported input in export_layers.manifest; here by their words.
        fam = {}
        for r in (*PLAN.sense, *PLAN.near):
            fam.setdefault(r.words, set()).add(r.family)
        self.assertEqual({len(v) for v in fam.values()}, {1})

    def test_the_fits_are_the_planned_eleven(self):
        z = json.loads(Lp.PLAN.read_text())
        self.assertEqual([f.name for f in Lp.fits()], ["intact-s0", "mixed-s0", "intact-s1", "mixed-s1", "intact-s2", "mixed-s2",
                         "uniform-s0", "free_shared-s0", "free_per_layer-s0", "rotation-s0", "rotation_no_word_loss-s0"])
        self.assertEqual(sorted(z["fits"]), sorted(f.name for f in Lp.fits()))
        self.assertEqual(z["fits"]["intact-s0"]["mixture"], M.INTACT)
        self.assertEqual({json.dumps(v["mixture"], sort_keys=True) for k, v in z["fits"].items() if "intact" not in k},
                         {json.dumps(M.MIXTURE, sort_keys=True)})


def known(value):
    """(records, main scores, side scores) of finished fits, value(arm, kind, condition,
    name, test) at layers 1 to 12. At layer 0, and where two sentences are one input,
    sense is one half."""
    recs, main, side = {}, {}, {}
    for f in Lp.fits():
        rec = {"settled": True, "params": {}, "seconds": 0}
        if f.arm.startswith("rotation"):
            off = 5.0 if f.arm == "rotation_no_word_loss" else -5.0
            rec["angle_alpha_past_anchor_deg"] = {str(i): [0.0, 0.0, off] for i in range(17)}
        out = {"main": {}, "side": {}}
        for kind, cells in PLAN.score.items():
            if kind == "side" and f.arm not in Lp.MAIN_ARMS:
                continue
            for (c, q), ts in cells.items():
                names = {"sense": Pr.KEEP, "side": Lr.SHOWN}.get(kind, ("word",)) + (("admissible",) if (kind, c) == ("sense", "C2") else ())
                for k in names:
                    A = np.array([[value(f.arm, kind, c, k, x)] * 13 for x in ts], float).T
                    if k in ("sense", "joint"):
                        A[0] = 0.5
                        if c in ("C6", "differing"):
                            A[:] = 0.5
                    if k == "log_loss_sense" and c in ("C6", "differing"):
                        A[:] = -np.log(A)
                    if k == "admissible":
                        A[:, [x.row.admissible is None for x in ts]] = np.nan
                    out["side" if kind == "side" else "main"][f"{kind}|{c}|{q}|{k}"] = A
        recs[f.name], main[f.name], side[f.name] = rec, out["main"], out["side"]
    return recs, main, side


def base(arm, kind, c, k, x):
    """Mixed training gains 0.04 on partly masked sentences and loses nothing."""
    if k == "log_loss_sense" and c in ("C6", "differing"):         # the gold odds of a pair add to 1
        p = 0.55 if arm == "uniform" else 0.8
        return p if x.row.sense == sorted(P.SENSES[x.row.word])[0] else 1 - p
    if k in ("sense", "joint"):
        jitter = 0.02 * (int(Pl.order(x.row.family)[:4], 16) / 65535 - 0.5)
        gain = 0.04 + jitter if c in ("C3", "C4", "C5") and arm != "intact" else 0.0
        return 0.8 + gain
    return 0.5 if arm == "rotation_no_word_loss" else 0.95


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H, dic = Pr.made_up(PLAN, MAN, dim=16, hdim=20, n_layers=13)
        cls.H, cls.dic = H, dic
        cls.data = Lr.Data(PLAN, MAN, H1, H, dic, limit=2, patience=1)
        cls.recs, cls.main, cls.side = known(base)
        cls.out = Lr.report(cls.data, cls.recs, cls.main, draws=200)
        cls.look = Lr.side_report(cls.data, cls.recs, cls.main, cls.side)

    def h1(self, value):
        return Lr.primary(self.data, known(value)[1], 200)

    def test_a_known_gain_without_a_loss_supports_h1(self):
        h = self.out["H1"]
        self.assertTrue(h["decided"] and h["supported"])
        self.assertEqual((h["families"], h["delta"], h["layers"]), (48, 0.05, list(range(1, 13))))
        self.assertAlmostEqual(h["partial"]["diff"], 0.04, delta=0.005)
        self.assertEqual(h["intact"], {"diff": 0.0, "ci95": [0.0, 0.0], "must_exceed": -0.05, "holds": True})
        json.dumps(self.out, allow_nan=False)

    def test_each_half_can_fail_h1_alone(self):
        none = self.h1(lambda a, kind, c, k, x: 0.8 if k in ("sense", "joint") else 0.9)
        self.assertEqual((none["intact"]["holds"], none["partial"]["holds"], none["supported"]), (True, False, False))
        self.assertIn("no evidence that there is no smaller effect", none["reading"])
        loss = self.h1(lambda a, kind, c, k, x: base(a, kind, c, k, x) - (0.06 if c == "C1" and a == "mixed" else 0))
        self.assertEqual((loss["intact"]["holds"], loss["partial"]["holds"], loss["supported"]), (False, True, False))
        small = self.h1(lambda a, kind, c, k, x: base(a, kind, c, k, x) - (0.04 if c == "C1" and a == "mixed" else 0))
        self.assertTrue(small["supported"])

    def test_a_bound_at_its_limit_but_for_rounding_does_not_exceed_it(self):
        real = Lr.Me.h1_decision

        def nudged(*args, **k):
            out = real(*args, **k)
            out["partial"].update(ci95=[1e-17, 0.01], holds=True)
            return dict(out, supported=True)
        with mock.patch.object(Lr.Me, "h1_decision", nudged):
            h = self.h1(base)
        self.assertEqual((h["partial"]["holds"], h["supported"], h["reading"][:13]), (False, False, "not supported"))

    def test_h1_reads_joint_scores_of_the_main_arms_with_a_clue_at_the_trained_rate(self):
        """Every other score may be anything."""
        want = self.h1(base)

        def other(a, kind, c, k, x):
            mine = a in Lp.MAIN_ARMS and kind == "sense" and k == "joint" and c in H1["cells"]
            if mine and (c == "C1" or (x.mask.clue_visible and x.rate in (None, Lp.RATE))):
                return base(a, kind, c, k, x)
            return 0.123
        got = self.h1(other)
        for k in ("intact", "partial", "supported"):
            self.assertEqual(got[k], want[k])

    def test_seeds_are_averaged_and_never_counted_as_families(self):
        got = known(base)[1]
        for s, d in ((0, 0.03), (1, -0.03)):
            for c in ("C3", "C4", "C5"):
                got[f"mixed-s{s}"][f"sense|{c}|{Lr.AT[c]}|joint"][1:] += d
        out = Lr.primary(self.data, got, 200)
        self.assertAlmostEqual(out["partial"]["diff"], self.out["H1"]["partial"]["diff"])
        self.assertEqual(out["families"], 48)
        each = out["beside_it"]["joint_difference_of_each_seed"]
        self.assertAlmostEqual(each["0"]["partial"] - each["1"]["partial"], 0.06, places=4)

    def test_a_missing_or_changed_score_stops_the_report(self):
        name = "sense|C3|0.15|joint"
        for change, what in ((lambda a: a[:, 1:], "scores of shape"), (lambda a: a * np.nan, "missing or was not planned"),
                             (lambda a: a + 1, "between 0 and 1")):
            got = dict(self.main, **{"mixed-s1": {**self.main["mixed-s1"], name: change(self.main["mixed-s1"][name])}})
            with self.assertRaisesRegex(ValueError, what):
                Lr.report(self.data, self.recs, got, draws=20)
        less = {k: v for k, v in self.recs.items() if k != "uniform-s0"}
        with self.assertRaisesRegex(ValueError, "not every planned fit"):
            Lr.report(self.data, less, self.main)
        with self.assertRaisesRegex(ValueError, "exactly the settled fits"):
            Lr.report(self.data, self.recs, {k: v for k, v in self.main.items() if k != "uniform-s0"})

    def test_every_planned_array_is_checked_also_those_that_no_table_reads(self):
        f = Lp.Fit("mixed", 1)
        a = self.main[f.name]
        self.assertEqual(set(a), set(Lr.names_of(PLAN, f)))
        self.assertIn("sense|C4|0.5|margin_norm", a)
        for bad, what in (({k: v for k, v in a.items() if k != "sense|C4|0.5|margin_norm"}, "1 planned arrays are missing"),
                          (dict(a, extra=a["sense|C1|None|word"]), "1 are not planned"),
                          (dict(a, **{"sense|C4|0.5|margin_norm": a["sense|C4|0.5|margin_norm"][:5]}), "scores of shape"),
                          (dict(a, **{"near|C5|None|word": a["near|C5|None|word"] * np.nan}), "missing or was not planned")):
            with self.assertRaisesRegex(ValueError, what):
                Lr.report(self.data, self.recs, dict(self.main, **{f.name: bad}))
        with self.assertRaisesRegex(ValueError, "planned arrays are missing"):
            Lr.side_report(self.data, self.recs, self.main, dict(self.side, **{f.name: {}}))

    def unsettled(self, *names):
        return {n: dict(v, settled=n not in names) for n, v in self.recs.items()}

    def test_an_unsettled_fit_of_h1_leaves_no_score_anywhere(self):
        recs = self.unsettled("intact-s2")
        never = mock.Mock(side_effect=AssertionError("a test sentence was scored"))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Lr, "score", never), \
                mock.patch.object(Lr.Me, "score_layers", never):
            self.assertFalse(Lr.gate(recs))
            with self.assertRaisesRegex(ValueError, "no test sentence is scored"):
                Lr.score_all(self.data, d, "s", {n: (r, {}) for n, r in recs.items()})
            self.assertEqual(list(Path(d).iterdir()), [])
        for go in (lambda: Lr.report(self.data, recs, self.main, mlm=never),
                   lambda: Lr.side_report(self.data, recs, self.main, self.side)):
            with self.assertRaisesRegex(ValueError, "no score to report"):
                go()
        never.assert_not_called()

    def test_an_unsettled_secondary_fit_is_not_scored_and_leaves_only_its_own_test_undecided(self):
        recs = self.unsettled("rotation-s0")
        done = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(Lr, "score", lambda data, f, p: done.append(f.name) or (self.main[f.name], self.side[f.name])):
            main, side = Lr.score_all(self.data, d, "s", {n: (r, {}) for n, r in recs.items()})
            self.assertFalse([p for p in Path(d).iterdir() if p.name.startswith("rotation-s0")])
        self.assertEqual(done, [f.name for f in Lp.fits() if f.name != "rotation-s0"])
        out = Lr.report(self.data, recs, main, draws=20)
        self.assertIsNone(out["secondary"]["H5"]["holds"])
        self.assertTrue(out["H1"]["decided"])
        self.assertIsNotNone(out["secondary"]["H4"]["holds"])
        self.assertFalse([c for c in out["descriptive"]["cells"] if c.startswith("rotation ")])

    def test_the_secondary_rules_on_known_answers(self):
        s = self.out["secondary"]
        self.assertFalse(s["H2"]["holds"])                      # flat over the layers
        self.assertTrue(s["H3"]["holds"])
        self.assertTrue(s["H4"]["holds"])                       # the free keys are no better
        self.assertTrue(s["H5"]["holds"])
        self.assertIsNone(s["H6"]["holds"])
        self.assertTrue(s["H7"]["holds"])
        got = known(lambda a, kind, c, k, x: base(a, kind, c, k, x) + (0.1 if a == "free_shared" and c == "C1" and k == "joint" else 0))[1]
        self.assertFalse(Lr.secondary(self.data, self.recs, got, 200)["H4"]["holds"])
        got = known(base)[1]
        for n in range(3):
            a = got[f"mixed-s{n}"]
            a["sense|C1|None|sense"][1:] = np.linspace(0.6, 0.9, 12)[:, None]
            a["sense|C1|None|word"][5] = 0.85
        s = Lr.secondary(self.data, self.recs, got, 200)
        self.assertEqual((s["H2"]["later_minus_earlier_layers"]["ci95"][0] > 0, s["H2"]["holds"], s["H3"]["holds"]), (True, False, False))
        for n in range(3):
            got[f"mixed-s{n}"]["sense|C1|None|sense"][12] = 0.7
        self.assertTrue(Lr.secondary(self.data, self.recs, got, 200)["H2"]["holds"])

    def test_two_answers_to_one_input_stop_the_run(self):
        got = known(base)[1]
        got["mixed-s0"]["sense|C6|None|log_loss_sense"][3, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "two distributions"):
            Lr.excess(PLAN, got, "mixed", 0, "C6")
        got["mixed-s0"]["sense|C1|None|sense"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "not one half"):
            Lr.exact_halves(PLAN, got)

    def test_raw_centroids_find_a_sense_that_is_there_and_nothing_at_layer_0(self):
        F = Lr.halves(H1, Lr.raw_centroids(self.data))
        np.testing.assert_allclose(F["intact"][:, 0], 0.5)
        self.assertGreater(F["intact"][:, -1].mean(), 0.9)

    def test_the_side_look_counts_and_stays_out_of_the_main_file(self):
        z = self.look
        self.assertEqual((z["awkward_families"], z["main_families_of_these_words"], len(z["words"])), (14, 21, 7))
        at = lambda **k: [r for r in z["by_word"] if all(r[a] == b for a, b in k.items())]  # noqa: E731
        for g, n in (("flagged", 14), ("its partner", 14), ("main", 42)):
            self.assertEqual(sum(r["tests"] for r in at(arm="mixed", group=g, input="C1")), n)
            tot = next(r for r in z["summed"] if (r["arm"], r["group"], r["input"]) == ("mixed", g, "C1"))
            self.assertAlmostEqual(tot["hits"]["word"][6], 0.95 * n, places=2)
        self.assertEqual({r["input"].split(" ")[0] for r in z["by_word"]}, {"C1", "C2", "C3", "C4", "C5"})
        self.assertNotIn("ci95", json.dumps(z))
        text = json.dumps(self.out)
        for f in (*SIDE, ):
            self.assertNotIn(f.fid, text)
        for f in OUT:
            self.assertNotIn(f, text + json.dumps(z))

    def test_the_side_scores_cannot_change_the_main_file(self):
        self.assertFalse([k for a in self.main.values() for k in a if k.startswith("side")])
        self.assertEqual({k.split("|")[0] for a in self.side.values() for k in a}, {"side"})

    def test_training_reads_no_test_sentence_and_scoring_repeats_it_exactly(self):
        f = Lp.Fit("rotation_no_word_loss", 0)
        test = {"score", "side"}
        real = self.data.store.get

        def get(masks):
            if test & {ROLE[self.data.row[m.rid].family] for m in masks}:
                raise AssertionError("a test sentence was read")
            return real(masks)
        small = {"sense": {k: v for k, v in PLAN.score["sense"].items() if k[0] in ("C1", "C2")},
                 "near": {}, "plain": {}, "side": {("C1", None): PLAN.score["side"]["C1", None]}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Lp, "fits", lambda: [f]):
            with mock.patch.object(self.data.store, "get", get), mock.patch.object(Lr.Me, "score_layers", get):
                trained = Lr.train_all(self.data, d, "s", log=lambda s: None)
            self.assertEqual([p.name for p in Path(d).iterdir()], [f"{f.name}.fit.npz"])
            rec, params = trained[f.name]
            self.assertEqual(rec["shares"]["sense"]["used"].get("C6"), None)       # no sense loss there
            self.assertNotIn("other", {k for k, v in rec["shares"].items() if v.get("used")})
            with mock.patch.object(Lr, "train", side_effect=AssertionError("trained again")):
                again = Lr.train_all(self.data, d, "s")
                with self.assertRaisesRegex(ValueError, "another run"):
                    Lr.train_all(self.data, d, "other")
            self.assertEqual(params.keys(), again[f.name][1].keys())
            with mock.patch.object(PLAN, "score", small):
                rec["settled"] = True
                main, side = Lr.score_all(self.data, d, "s", trained)
                self.assertEqual(side[f.name], {})
                self.assertEqual(main[f.name]["sense|C1|None|sense"].shape, (13, 96))
                with mock.patch.object(Lr, "score", side_effect=AssertionError("scored again")):
                    np.testing.assert_array_equal(Lr.score_all(self.data, d, "s", trained)[0][f.name]["sense|C2|None|joint"],
                                                  main[f.name]["sense|C2|None|joint"])
                    with self.assertRaisesRegex(ValueError, "another run"):        # scores of other parameters
                        Lr.score_all(self.data, d, "s", {f.name: (rec, dict(params, b=params["b"] + 1))})
                with self.assertRaisesRegex(ValueError, "not this fit's parameters"):
                    Lr.score(self.data, f, {k: v for k, v in params.items() if k != "phi"})
                model = Lr.lens(self.data, f)
                model.params = params
                ts = small["sense"]["C1", None]
                want = Lr.Me.score_layers(model, real([x.mask for x in ts]), [x.row.word for x in ts], [x.row.sense for x in ts])
                np.testing.assert_array_equal(want["joint"], main[f.name]["sense|C1|None|joint"])

    def test_the_real_run_needs_a_clean_commit(self):
        ran = lambda out, code=0: mock.Mock(returncode=code, stdout=out)  # noqa: E731
        for answers, ok in (([ran("abc\n"), ran("")], True), ([ran("abc\n"), ran(" M x.py\n")], False), ([ran("", 128), ran("", 128)], False)):
            with mock.patch.object(Lr.subprocess, "run", side_effect=answers):
                if ok:
                    self.assertEqual(Lr.commit(False), "abc")
                else:
                    with self.assertRaisesRegex(ValueError, "clean checkout"):
                        Lr.commit(False)

    def test_the_real_run_needs_a_receipt_and_writes_over_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            here, no = Path(d) / "there", str(Path(d) / "none")
            here.write_text("x")
            out = ["--work", d, "--out", no, "--side-out", no + "2"]
            real = ["--receipt", str(here), "--states", no]
            for args in (out, [*out, "--receipt", no, "--states", no], [*out, *real, "--limit", "5"],
                         ["--work", d, "--out", str(here), "--side-out", no, *real], ["--work", d, "--out", no, *real],
                         ["--work", d, "--out", no, "--side-out", no, *real], ["--start", *real],
                         ["--start", "--receipt", no, "--states", str(here)], ["--made-up", "--tiny", *out]):
                with self.assertRaises(SystemExit) as e, mock.patch("sys.stderr"):
                    Lr.main(args)
                self.assertEqual(e.exception.code, 2, args)
            with self.assertRaises(FileExistsError):
                Lr.write_new(here, {})
            self.assertEqual(here.read_text(), "x")

    def test_the_receipt_names_every_module_of_ours_that_the_run_loads(self):
        code = "import sys, json; sys.path.insert(0, sys.argv[1]); import locked_run as r; r.Lp.locked(); " \
               "print(json.dumps([m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]))"
        files = json.loads(subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True, check=True).stdout)
        ours = {Path(f).resolve() for f in files if (ROOT / "examples") in Path(f).resolve().parents}
        self.assertLessEqual(ours, {(HERE / n).resolve() for n in Lr.CODE})

    def test_the_facts_hold_every_pin(self):
        now = Lr.facts({"model": "m"}, MAN, H1, self.dic, {"limit": 4}, at="abc")
        self.assertEqual(now["commit"], "abc")
        self.assertEqual((now["delta"], now["set_sha256"], now["plan_sha256"], now["h1_sha256"]),
                         (0.05, Lp.SET_SHA, Lp.PLAN_SHA, H1["sha256"]))
        self.assertTrue(math.isfinite(now["dictionary"]["entries"]))


@unittest.skipUnless(TORCH, "needs torch and transformers")
class Tiny(unittest.TestCase):
    """The real exporter, tokenizer and masked-word head, with random weights."""

    def test_the_real_path_from_receipt_to_both_files(self):
        """main() itself, with made-up scores in place of the fits, which are the slow part."""
        recs, main, side = known(base)
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            f = lambda n: str(Path(d) / n)  # noqa: E731
            Lr.main(["--tiny", "--start", "--receipt", f("r"), "--states", f("s.npz")])
            self.assertFalse(Path(f("s.npz")).exists())
            run = ["--tiny", "--receipt", f("r"), "--states", f("s.npz"), "--work", f("w")]
            with self.assertRaisesRegex(ValueError, "export-only once"):
                Lr.main([*run, "--shard", "0/2"])
            Lr.main([*run, "--export-only"])
            with np.load(f("s.npz")) as z:
                self.assertEqual(json.loads(str(z["meta"]))["shape"], [len(MAN["keys"]), 13, 32])
            late = {n: (dict(v, settled=n != "mixed-s2"), {}) for n, v in recs.items()}
            with mock.patch.object(Lr, "train_all", lambda *a, **k: late), \
                    mock.patch.object(Lr, "score", side_effect=AssertionError("scored")), \
                    mock.patch.object(Lr.Rp, "bert_mlm", side_effect=AssertionError("scored")):
                Lr.main([*run, "--out", f("o1"), "--side-out", f("p1")])
                stop, apart = (json.loads(Path(f(n)).read_text()) for n in ("o1", "p1"))
                self.assertEqual(sorted(p.name for p in Path(f("w")).iterdir()), ["commands.txt"])
                (Path(f("w")) / "x.main.npz").touch()
                with self.assertRaisesRegex(ValueError, "without a passed gate"):
                    Lr.main([*run, "--out", f("o2"), "--side-out", f("p2")])
                self.assertFalse(Path(f("o2")).exists())
            with mock.patch.object(Lr, "train_all", lambda *a, **k: {n: (v, {}) for n, v in recs.items()}), \
                    mock.patch.object(Lr, "score_all", lambda *a: (main, side)):
                Lr.main([*run, "--out", f("o"), "--side-out", f("p")])
            out, look = (json.loads(Path(f(n)).read_text()) for n in "op")
        self.assertEqual((stop["H1"]["decided"], stop["not_settled"]), (False, ["mixed-s2"]))
        self.assertFalse({"secondary", "descriptive", "exact_halves_checked"} & set(stop))
        self.assertFalse({"by_word", "summed"} & set(apart))
        self.assertEqual(len(out["commands"]), 5)
        self.assertTrue(out["rehearsal"] and look["rehearsal"])
        self.assertEqual(out["receipt_sha256"], look["receipt_sha256"])
        self.assertEqual(len(out["descriptive"]["hidden_target"]["bert_mlm"]["original_word"]["mean"]), 1)
        self.assertTrue(out["H1"]["supported"])

    def test_the_tokenizer_gives_the_pinned_inputs(self):
        _, tok = Pr.tiny(None)
        self.assertEqual(Pl.manifest(PLAN, tok)["sha256"], MAN["sha256"])
        X.check_manifest(MAN, MAN["sha256"])


if __name__ == "__main__":
    unittest.main()

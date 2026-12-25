# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Fresh corpus for the masked-context sense mapping (``corpus_v2.py``).

Checks the corpus design and the blind review bookkeeping, no model needed:
one target occurrence and no other inventory word per sentence, every
sentence reviewed, whole-family eligibility, a family split that keeps
cue-swapped pairs together, and the primary cells' surviving support.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_corpus_v2 -v
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "examples" / "masked_sense_mapping"
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import splits as S  # noqa: E402


class CorpusV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = C.build_corpus()
        cls.review = C.load_review(HERE / "review_v1.jsonl")

    def test_design(self):
        self.assertTrue(C.check(self.items))
        for w in C.PRIMARY_WORDS + C.COLD_DONORS + C.EXPLORATORY_WORDS + C.POS_CONTROLS:
            self.assertEqual(len(C.INVENTORY[w]), 2)
        for w, s in C.RARE_TARGETS:
            self.assertIn(s, [x for x, _ in C.INVENTORY[w]])
        # every anchored concept has at least two donor words besides the rare targets
        for concept in ("praise", "cold_temp"):
            donors = {w for w, rows in C.INVENTORY.items() for s, c in rows
                      if c == concept and (w, s) not in C.RARE_TARGETS}
            self.assertGreaterEqual(len(donors), 2, concept)
        self.assertEqual(set(C.REVIEW_GLOSS), set(C.INVENTORY))
        for w in C.INVENTORY:
            self.assertEqual(set(C.REVIEW_GLOSS[w]), {s for s, _ in C.INVENTORY[w]})

    def test_every_sentence_reviewed_blind(self):
        texts = {it.text for it in self.items} | {a["text"] for a in C.build_ambiguous()}
        self.assertEqual(texts, set(self.review))
        for r in self.review.values():
            self.assertIn(r["natural"], {"yes", "awkward", "no"})
            self.assertIn(r["reading"], set(C.REVIEW_GLOSS[r["word"]]) | {"both", "neither"})

    def test_whole_family_eligibility(self):
        table, failures = C.support(self.items, self.review)
        keep = C.surviving_items(self.items, self.review)
        fam_rows = {}
        for it in self.items:
            fam_rows.setdefault((it.word, it.sense, it.register, it.family), []).append(it.text)
        kept = {it.text for it in keep}
        for rows in fam_rows.values():  # a family is kept or dropped whole
            self.assertIn(sum(t in kept for t in rows), (0, len(rows)))
        for f in failures:
            self.assertNotIn(f["text"], kept)
        self.assertEqual(sum(v["surviving"] for v in table.values()),
                         len({(it.word, it.sense, it.register, it.family) for it in keep}))

    def test_primary_support_after_review(self):
        table, _ = C.support(self.items, self.review)
        for w in C.PRIMARY_WORDS:
            for s, _ in C.INVENTORY[w]:
                n = sum(v["surviving"] for (ww, ss, _), v in table.items() if (ww, ss) == (w, s))
                self.assertGreaterEqual(n, 8, f"{w}/{s}")

    def test_split_keeps_pairs_together(self):
        keep = C.surviving_items(self.items, self.review)
        parts = S.family_split([it.family for it in keep], 0,
                               strata=[f"{it.word}/{it.sense}" for it in keep])
        S.check_disjoint(parts, [it.text for it in keep], [it.word for it in keep])
        side = {}
        for it, p in zip(keep, parts):
            self.assertEqual(side.setdefault(it.family, p), p)

    def test_manifest_hash_is_stable(self):
        a = C.manifest(C.surviving_items(self.items, self.review))["sha256"]
        b = C.manifest(C.surviving_items(C.build_corpus(), self.review))["sha256"]
        self.assertEqual(a, b)


class CorpusV2SecondPass(unittest.TestCase):
    """dot's rules after the second, independent blind pass (Dec 24)."""

    @classmethod
    def setUpClass(cls):
        cls.v1 = C.build_corpus()
        cls.reviews = {"pass1": C.load_review(HERE / "review_v1.jsonl"),
                       "pass2": C.load_review(HERE / "review_v1_gemini.jsonl")}
        cls.locked = [it for it in cls.v1 if it.role in ("primary", "cold_donor")
                      and it.family not in C.DROPPED_FAMILIES]

    def test_v2_corpus_design(self):
        items = C.build_corpus_v2()
        self.assertTrue(C.check(items))
        fams = {it.family for it in items}
        for f in C.DROPPED_FAMILIES:
            self.assertNotIn(f, fams)
        v1_fams = {it.family for it in self.v1}
        for *_, replaces in C._T_V2:
            if replaces is not None:
                self.assertIn(replaces, v1_fams)
        for it in C.v2_only(items):
            self.assertIn("/v2/", it.family)
            self.assertNotIn(it.family, v1_fams)
        # matched frames: one register, two senses, same fillers on each side
        for k, (word, reg, variants, fillers) in enumerate(C.MATCHED_V2):
            rows = [it for it in items if it.family == f"{word}/matched/v2/{k}"]
            self.assertEqual({it.register for it in rows}, {reg})
            self.assertEqual(len({it.sense for it in rows}), 2)
            self.assertEqual(len(rows), 2 * len(fillers))
        other = set(C.INVENTORY) | set(C.CONCEPT_ANCHOR.values()) | set(C.SECONDARY_ANCHOR_CONTROLS.values())
        for r in C.build_challenge_v2() + C.build_ambiguous_v2():
            toks = re.findall(r"[a-z']+", r["text"])
            self.assertEqual(toks.count(r["word"]), 1, r["text"])
            self.assertFalse([t for t in toks if t in other and t != r["word"]], r["text"])

    def test_both_passes_cover_the_locked_rows(self):
        for rv in self.reviews.values():
            for it in self.locked:
                self.assertIn(it.text, rv)

    def test_intersection_gate_drops_whole_families(self):
        kept, _, _ = C.consensus(self.locked, self.reviews)
        kept_fams = {it.family for it in kept}
        for it in self.locked:
            ok = all(rv[it.text]["reading"] == it.sense and rv[it.text]["natural"] == "yes"
                     for rv in self.reviews.values())
            if not ok:
                self.assertNotIn(it.family, kept_fams)
        for it in kept:
            self.assertIn(it.family, kept_fams)
        for f in kept_fams:
            n = sum(it.family == f for it in self.locked)
            self.assertEqual(sum(it.family == f for it in kept), n)

    def test_primary_support_under_both_passes(self):
        _, _, table = C.consensus(self.locked, self.reviews)
        for w in C.PRIMARY_WORDS:
            for s, _ in C.INVENTORY[w]:
                self.assertGreaterEqual(table[(w, s)]["families"], 8, f"{w}/{s}")

    def test_register_is_binary_and_disputes_are_marked(self):
        _, reg, _ = C.consensus(self.locked, self.reviews)
        self.assertEqual(set(reg.values()) - {"casual", "not_casual", "disputed"}, set())
        for it in self.locked:
            labs = {C.binary_register(rv[it.text]["register"]) for rv in self.reviews.values()}
            self.assertEqual(reg[it.text] == "disputed", len(labs) > 1)

    def test_consensus_on_a_synthetic_review(self):
        items = [it for it in self.locked if it.family in ("sick/ill/0", "sick/great/0")]
        good = {it.text: {"reading": it.sense, "natural": "yes", "register": "casual"} for it in items}
        bad = dict(good)
        t = next(it.text for it in items if it.family == "sick/ill/0")
        bad[t] = dict(bad[t], natural="awkward", register="formal")
        kept, reg, _ = C.consensus(items, {"a": good, "b": bad})
        self.assertEqual({it.family for it in kept}, {"sick/great/0"})
        self.assertEqual(reg[t], "disputed")
        with self.assertRaises(ValueError):
            C.consensus(items, {"a": good, "b": {}})

    def test_joint_ambiguous_gold(self):
        rows = [r for r in C.build_ambiguous_v2() if r["version"] == 1]
        gold = C.joint_ambiguous(rows, self.reviews)
        self.assertEqual(len(gold), 8)
        for r in gold:
            for rv in self.reviews.values():
                self.assertEqual(rv[r["text"]]["reading"], "both")


class CorpusV2Batch2(unittest.TestCase):
    """Batch 2 (v2 rows) under the same intersection gate, from its own two passes."""

    @classmethod
    def setUpClass(cls):
        cls.r1 = {"p1": C.load_review(HERE / "review_v1.jsonl"),
                  "p2": C.load_review(HERE / "review_v1_gemini.jsonl")}
        cls.r2 = {"p1": C.load_review(HERE / "review_v2_claude.jsonl"),
                  "p2": C.load_review(HERE / "review_v2_gemini.jsonl")}
        allc = C.build_corpus_v2()
        cls.v1 = [i for i in allc if "/v2/" not in i.family and i.role in ("primary", "cold_donor")]
        cls.v2 = [i for i in C.v2_only(allc) if i.role in ("primary", "cold_donor")]

    def test_both_passes_cover_batch2(self):
        for rv in self.r2.values():
            for it in self.v2:
                self.assertIn(it.text, rv)

    def test_combined_support(self):
        _, _, t1 = C.consensus(self.v1, self.r1)
        _, _, t2 = C.consensus(self.v2, self.r2)
        for w in C.PRIMARY_WORDS + C.COLD_DONORS:
            for s, _ in C.INVENTORY[w]:
                n = t1.get((w, s), {}).get("families", 0) + t2.get((w, s), {}).get("families", 0)
                self.assertGreaterEqual(n, 9, f"{w}/{s}")
        self.assertNotIn("frosty", {w for w, _ in t1} | {w for w, _ in t2})


class Freeze(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import freeze as Fz
        cls.Fz = Fz
        cls.out = Fz.freeze()

    def test_deterministic_and_matches_the_committed_record(self):
        again = self.Fz.freeze()
        self.assertEqual(again["manifest_sha256"], self.out["manifest_sha256"])
        rec = HERE / "results" / "freeze_v2.json"
        if rec.exists():
            import json
            self.assertEqual(json.loads(rec.read_text())["locked_sha256"], self.out["locked_sha256"])
        self.assertEqual(again["locked_sha256"], self.out["locked_sha256"])

    def test_whole_families_and_disjoint_parts(self):
        side = {}
        for r in self.out["rows"]:
            self.assertEqual(side.setdefault(r["family"], r["part"]), r["part"], r["family"])
        texts = [r["text"] for r in self.out["rows"]]
        self.assertEqual(len(texts), len(set(texts)))
        for f in self.Fz.DIAGNOSTIC_FAMILIES:
            self.assertEqual(side[f], "diagnostic")
        self.assertFalse({r["word"] for r in self.out["rows"]} & set(C.TOKENIZER_EXCLUDED))

    def test_k_subsets_are_nested_distinct_families_from_train(self):
        part = {r["text"]: (r["part"], r["family"], r["word"], r["sense"]) for r in self.out["rows"]}
        for t, v in self.out["rare"].items():
            w, s = t.split("/")
            prev = []
            for k in C.RARE_K:
                picks = v["k"][str(k)]
                self.assertEqual(len(picks), k)
                self.assertEqual(picks[:len(prev)], prev)
                self.assertEqual(len({p["family"] for p in picks}), k)
                for p in picks:
                    self.assertEqual(part[p["text"]], ("train", p["family"], w, s))
                prev = picks

    def test_held_out_sets_stay_out_of_rows(self):
        texts = {r["text"] for r in self.out["rows"]}
        self.assertEqual(len(self.out["abstention_gold"]), 12)
        for held in ("abstention_gold", "challenge"):
            for r in self.out[held]:
                self.assertEqual(set(r), {"text", "word", "family"})
                self.assertNotIn(r["text"], texts)

    def test_selection_validation_has_no_rare_rows(self):
        st = self.out["stages"]
        sel = set(st["selection_validation"]["texts"])
        by = {r["text"]: r for r in self.out["rows"]}
        for t in sel:
            self.assertEqual(by[t]["part"], "val")
            self.assertNotIn((by[t]["word"], by[t]["sense"]), set(C.RARE_TARGETS))
        n_val = sum(r["part"] == "val" for r in self.out["rows"])
        self.assertEqual(st["selection_validation"]["rows"] + st["rare_validation_report_only"]["rows"], n_val)

    def test_locked_hash_covers_more_than_rows(self):
        import copy
        import hashlib
        import json
        out = copy.deepcopy(self.out)
        out["split_seed"] += 1
        h = hashlib.sha256(json.dumps({k: v for k, v in out.items() if k != "locked_sha256"},
                                      sort_keys=True).encode()).hexdigest()
        self.assertNotEqual(h, self.out["locked_sha256"])

    def test_freeze_fails_closed_on_a_bad_preflight(self):
        import copy
        good = self.Fz.load_preflight()
        self.assertTrue(self.Fz.check_preflight(good))
        cases = {"missing": None}
        for k, v in (("revision", "0" * 40), ("inventory_sha256", "stale"), ("all_single", False),
                     ("evidence", False)):
            bad = copy.deepcopy(good)
            bad[k] = v
            cases[k] = bad
        bad = copy.deepcopy(good)
        del bad["words"]["icy"]["phi_deg"]
        cases["geometry"] = bad
        bad = copy.deepcopy(good)
        bad["senses"]["chilly/cold"]["status"] = "near_parallel"
        cases["plane"] = bad
        for name, pre in cases.items():
            with self.assertRaises(self.Fz.PreflightRefused, msg=name):
                self.Fz.freeze(pre=pre)

    def test_k0_donors_are_testable(self):
        for t, v in self.out["k0_donors"].items():
            self.assertTrue(v["testable"], t)
            for w in v["eligible_donors"]:
                self.assertNotEqual(w, t.split("/")[0])


class RankingV1(unittest.TestCase):
    """Claim 3 triplets (ranking_v1.py): design checks and the review gate."""

    def test_design(self):
        import ranking_v1 as R
        T = R.build()
        self.assertTrue(R.check(T))
        from collections import Counter
        c = Counter((t.kind, t.target) for t in T)
        self.assertEqual(c, {("rank", "sick/great"): 24, ("rank", "cool/chilly"): 24,
                             ("control", "sick/great"): 12, ("control", "cool/chilly"): 12})
        anchors = set(C.CONCEPT_ANCHOR.values())
        for t in T:
            self.assertNotIn(t.positive.word, anchors)
            self.assertNotIn(t.distractor.word, anchors)

    def test_gate_is_an_intersection(self):
        import ranking_v1 as R
        T = R.build()[:2]

        def ok(t):
            return {role: {"reading": getattr(t, role).sense, "natural": "yes", "register": "casual"}
                    for role in ("query", "positive", "distractor")} | {"closer": "positive"}
        good = {t.tid: ok(t) for t in T}
        bad = {t.tid: ok(t) for t in T}
        bad[T[0].tid] = dict(bad[T[0].tid], closer="tie")
        kept, why = R.gate(T, {"pass1": good, "pass2": bad})
        self.assertEqual([t.tid for t in kept], [T[1].tid])
        self.assertIn(T[0].tid, why)
        with self.assertRaises(ValueError):
            R.gate(T, {"pass1": good, "pass2": {}})
        for vacuous in ({}, {"pass1": good}, {"pass1": good, "pass2": good, "pass3": good}):
            with self.assertRaises(ValueError):
                R.gate(T, vacuous)

    def test_load_reviews_refuses_missing_and_duplicate_ids(self):
        import json
        import shutil
        import tempfile
        from pathlib import Path
        import ranking_v1 as R
        d = Path(tempfile.mkdtemp(prefix="rank_rv_"))
        try:
            lines = (HERE / R.REVIEW_FILES["pass1"]).read_text().splitlines()
            (d / "ok.jsonl").write_text("\n".join(lines) + "\n")
            (d / "missing.jsonl").write_text("\n".join(lines[1:]) + "\n")
            (d / "dup.jsonl").write_text("\n".join(lines + lines[:1]) + "\n")
            (d / "empty.jsonl").write_text("")
            self.assertEqual(len(R.load_reviews(d, {"pass1": "ok.jsonl", "pass2": "ok.jsonl"})["pass1"]), 72)
            for bad in ("missing.jsonl", "dup.jsonl", "empty.jsonl"):
                with self.assertRaises(ValueError, msg=bad):
                    R.load_reviews(d, {"pass1": "ok.jsonl", "pass2": bad})
            json.loads(lines[0])
        finally:
            shutil.rmtree(d)

    def test_scene_groups_and_register_subsets_are_locked(self):
        import ranking_v1 as R
        out = R.freeze(HERE)
        ids = {t.tid for t in R.build()}
        seen = set()
        for g, members in R.SCENE_GROUPS.items():
            self.assertFalse(seen & set(members), g)
            seen |= set(members)
            self.assertTrue(set(members) <= ids, g)
        self.assertEqual(set(out["groups"]), set(out["kept"]))
        self.assertTrue(set(out["register_matched"]) <= set(out["kept"]))
        for tgt, st in out["status"].items():
            self.assertLessEqual(st["rank"]["groups"], st["rank"]["kept"])
            self.assertEqual(st["primary_testable"], st["rank"]["groups"] >= R.MIN_SURVIVING)

    def test_freeze_matches_the_committed_record(self):
        import json
        import ranking_v1 as R
        out = R.freeze(HERE)
        self.assertEqual(out, R.freeze(HERE))
        rec = HERE / "results" / "ranking_freeze_v1.json"
        self.assertEqual(json.loads(rec.read_text())["locked_sha256"], out["locked_sha256"])
        for tgt, st in out["status"].items():
            self.assertTrue(st["primary_testable"], tgt)
        self.assertEqual(len(out["kept"]) + len(out["dropped"]), len(R.build()))

    def test_every_review_covers_every_triplet(self):
        import json
        import ranking_v1 as R
        tids = {t.tid for t in R.build()}
        for f in sorted(HERE.glob("ranking_review_*.jsonl")):
            got = {json.loads(line)["tid"] for line in f.read_text().splitlines() if line.strip()}
            self.assertEqual(got, tids, f.name)


class Preflight(unittest.TestCase):
    def test_geometry_report_on_random_rows(self):
        import numpy as np
        import preflight as P
        rng = np.random.default_rng(0)
        lex = {w: rng.standard_normal(16) for w in P.words_to_check()}
        rep = P.geometry_report(lex)
        for w, rows in C.INVENTORY.items():
            if w in C.TOKENIZER_EXCLUDED:
                self.assertNotIn(w, rep["words"])
                continue
            self.assertIn("phi_deg", rep["words"][w])
            for s, c in rows:
                r = rep["senses"][f"{w}/{s}"]
                self.assertEqual(r["status"], "no_anchor" if c not in C.CONCEPT_ANCHOR else "ok")
        for c, v in rep["concepts"].items():
            self.assertAlmostEqual(v["prereg_theta_init_deg"], v["mean_alpha_deg"] / 2, places=2)
        self.assertEqual(sorted(w for w, v in rep["words"].items() if v["collision"]), ["can", "fly"])
        for w in C.COLD_DONORS:
            self.assertEqual(rep["senses"][f"{w}/unfriendly"]["status"], "no_anchor")
            self.assertEqual(rep["senses"][f"{w}/cold"]["status"], "ok")
            self.assertFalse(rep["words"][w]["collision"])
        self.assertNotIn("aloof", rep["concepts"])
        del lex["awesome"]
        rep = P.geometry_report(lex)
        self.assertEqual(rep["senses"]["sick/great"]["status"], "missing_row")
        self.assertEqual(rep["words"]["sick"]["status"], "incomplete")

    def test_tiny_tokenizer_run(self):
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        import preflight as P
        tok, E = P.tiny_vocab()
        out = P.run(tok, E, {"model": "tiny-random", "revision": None, "evidence": False})
        self.assertTrue(out["all_single"])
        self.assertEqual(sorted(out["wordpieces"]), P.words_to_check())
        self.assertEqual(sorted(out["excluded_wordpieces"]), ["frosty", "unfriendly"])
        self.assertEqual(out["collisions"], ["can", "fly"])

    def test_tokenizer_exclusions_are_out_of_every_locked_role(self):
        for w in C.TOKENIZER_EXCLUDED:
            self.assertEqual(C.role_of(w), "excluded")
            self.assertNotIn(w, C.PRIMARY_WORDS + C.COLD_DONORS + C.EXPLORATORY_WORDS + C.POS_CONTROLS)
        for c, (a, _) in C.RETIRED_ANCHORS.items():
            self.assertNotIn(c, C.CONCEPT_ANCHOR)
        self.assertGreaterEqual(len(C.COLD_DONORS), 2)


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Freeze the fresh corpus for the masked-context sense mapping (corpus_v2).

dot's order (Dec 24): final tokenizer/geometry preflight -> validated review
and inventory manifest -> realized family-level split -> nested k = 0/2/6
training subsets. This script does the last three, once, with a seed declared
here before it ran. It never rerolls: if a cold donor falls short on the split,
the cold-transfer claim is reported as untestable on it.

  * Locked rows (primary words and cold donors): families kept by both blind
    passes of their batch (consensus(), the intersection gate).
  * Exploratory words and POS controls: single-pass whole-family survival for
    v1 rows, the same intersection for v2 rows (dot: no second pass needed).
  * The surviving wicked matched frame is a descriptive diagnostic, held out of
    train, validation and test, and never treated as more than one family.
  * Split: splits.family_split over (word, sense) strata, whole families.
  * k subsets, one condition per rare target: that target's training
    positives are removed at k = 0 and the other rare target stays whole;
    k = 2 and k = 6 add back one row from each of 2 and 6 distinct training
    families, in a seeded order, nested (k=2 within k=6). Validation and test
    are the same for every target, every k and every arm.
  * Abstention gold (rows both passes read as both, outside excluded words)
    and the cue-conflict challenge set stay out of fitting and thresholds.

Usage (NumPy only):
    python3 examples/masked_sense_mapping/freeze.py --out examples/masked_sense_mapping/results/freeze_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import preflight as P  # noqa: E402
import splits as S  # noqa: E402

FORMAT = "masked_sense_freeze/1"
SPLIT_SEED = 20261224  # declared before the first run, Dec 24
K_SEED = 20261225
DIAGNOSTIC_FAMILIES = ("wicked/matched/v2/2",)
REVIEW_FILES = {"v1_pass1": "review_v1.jsonl", "v1_pass2": "review_v1_gemini.jsonl",
                "v2_pass1": "review_v2_claude.jsonl", "v2_pass2": "review_v2_gemini.jsonl"}
PREFLIGHT = "results/preflight_v2.json"
PINNED_MODEL = "bert-base-uncased"
PINNED_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


class PreflightRefused(RuntimeError):
    pass


def check_preflight(pre):
    """Fail closed (dot): the freeze needs a successful pinned preflight for the
    current inventory, with complete geometry for every scored word."""
    if pre is None:
        raise PreflightRefused("no preflight result")
    bad = []
    if pre.get("model") != PINNED_MODEL or pre.get("revision") != PINNED_REVISION:
        bad.append(f"not the pinned model/revision: {pre.get('model')} @ {pre.get('revision')}")
    if pre.get("evidence") is not True:
        bad.append("not an evidence run")
    if pre.get("inventory_sha256") != P.inventory_sha():
        bad.append("stale: inventory hash differs from the current corpus_v2")
    if pre.get("all_single") is not True or pre.get("multi_piece_or_unknown"):
        bad.append(f"not all single WordPiece: {pre.get('multi_piece_or_unknown')}")
    for w, rows in C.INVENTORY.items():
        if w in C.TOKENIZER_EXCLUDED:
            continue
        if "phi_deg" not in pre.get("words", {}).get(w, {}):
            bad.append(f"no geometry for {w}")
        for s, c in rows:
            st = pre.get("senses", {}).get(f"{w}/{s}", {}).get("status")
            want = "ok" if c in C.CONCEPT_ANCHOR else "no_anchor"
            if st != want:
                bad.append(f"{w}/{s}: plane {st}, expected {want}")
    if bad:
        raise PreflightRefused("; ".join(bad))
    return True


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reviews():
    r = {k: C.load_review(HERE / v) for k, v in REVIEW_FILES.items()}
    return {"v1": {"p1": r["v1_pass1"], "p2": r["v1_pass2"]},
            "v2": {"p1": r["v2_pass1"], "p2": r["v2_pass2"]}}


def eligible_items(rv=None):
    """-> (items, register_by_text). Every row that survives its review rule."""
    rv = rv or reviews()
    allc = C.build_corpus_v2()
    out, reg = [], {}
    for batch, rows in (("v1", [i for i in allc if "/v2/" not in i.family]),
                        ("v2", C.v2_only(allc))):
        locked = [i for i in rows if i.role in ("primary", "cold_donor")]
        kept, r, _ = C.consensus(locked, rv[batch])
        out += kept
        reg.update(r)
        other = [i for i in rows if i.role in ("exploratory", "pos_control")]
        if batch == "v1":
            kept = C.surviving_items(other, rv["v1"]["p1"])
            for i in kept:
                reg[i.text] = C.binary_register(rv["v1"]["p1"][i.text]["register"])
        else:
            kept, r, _ = C.consensus(other, rv["v2"])
            reg.update(r)
        out += kept
    return out, reg


def load_preflight():
    p = HERE / PREFLIGHT
    return json.loads(p.read_text()) if p.exists() else None


def freeze(rv=None, pre="load"):
    pre = load_preflight() if pre == "load" else pre
    check_preflight(pre)
    rv = rv or reviews()
    items, reg = eligible_items(rv)
    diag = [i for i in items if i.family in DIAGNOSTIC_FAMILIES]
    pool = [i for i in items if i.family not in DIAGNOSTIC_FAMILIES]
    parts = S.family_split([i.family for i in pool], SPLIT_SEED,
                           strata=[f"{i.word}/{i.sense}" for i in pool])
    S.check_disjoint(parts, [i.text for i in pool], [i.word for i in pool])
    part = {i.text: p for i, p in zip(pool, parts)}

    rng = np.random.default_rng(K_SEED)
    rare = {}
    for w, s in C.RARE_TARGETS:
        fams = sorted({i.family for i in pool if (i.word, i.sense) == (w, s) and part[i.text] == "train"})
        order = [fams[j] for j in rng.permutation(len(fams))]
        picks = []
        for f in order[:max(C.RARE_K)]:
            rows = sorted(i.text for i in pool if i.family == f and (i.word, i.sense) == (w, s))
            picks.append({"family": f, "text": rows[int(rng.integers(len(rows)))]})
        rare[f"{w}/{s}"] = {
            "train_families_available": len(fams),
            "k": {str(k): picks[:k] for k in C.RARE_K},
            "enough_for_max_k": len(picks) >= max(C.RARE_K),
        }

    def train_rows(target, k):
        w, s = target
        keep = [i for i in pool if part[i.text] == "train" and (i.word, i.sense) != (w, s)]
        add = {p["text"] for p in rare[f"{w}/{s}"]["k"][str(k)]}
        return keep + [i for i in pool if i.text in add]

    # k = 0 donor support per targeted concept (dot): distinct non-anchor donor
    # words with training rows on a rotatable sense of that concept, each also
    # contrasted by its other sense in training.
    def rot_ok(w, s):
        return pre["senses"][f"{w}/{s}"]["status"] == "ok"
    donors = {}
    for w, s in C.RARE_TARGETS:
        k0 = train_rows((w, s), 0)
        concept = C.concept_of(w, s)
        rows = {}
        for i in k0:
            if i.concept == concept and i.word != w and i.word != C.CONCEPT_ANCHOR.get(concept):
                d = rows.setdefault(i.word, {"sense": i.sense, "rows": 0, "families": set(),
                                             "rotatable": rot_ok(i.word, i.sense)})
                d["rows"] += 1
                d["families"].add(i.family)
        for dw, d in rows.items():
            other = [x for x, _ in C.INVENTORY[dw] if x != d["sense"]]
            ofams = {i.family for i in k0 if i.word == dw and i.sense in other}
            d["contrast_families"] = len(ofams)
            d["families"] = len(d["families"])
            d["eligible"] = bool(d["rotatable"] and d["families"] >= 1 and d["contrast_families"] >= 1)
        ok = sorted(dw for dw, d in rows.items() if d["eligible"])
        donors[f"{w}/{s}"] = {"concept": concept, "donors": dict(sorted(rows.items())),
                              "eligible_donors": ok, "testable": len(ok) >= 2}

    rv_amb = {"p1": {**rv["v1"]["p1"], **rv["v2"]["p1"]}, "p2": {**rv["v1"]["p2"], **rv["v2"]["p2"]}}
    abst = [{"text": r["text"], "word": r["word"], "family": r["family"]}
            for r in C.joint_ambiguous(C.build_ambiguous_v2(), rv_amb)
            if r["word"] not in C.TOKENIZER_EXCLUDED]
    challenge = [{"text": r["text"], "word": r["word"], "family": r["family"]}
                 for r in C.build_challenge_v2() if r["word"] not in C.TOKENIZER_EXCLUDED]
    # plain and masked text disjoint across every part, held-out sets included
    S.check_disjoint([part[i.text] for i in pool] + ["diagnostic"] * len(diag)
                     + ["abstention"] * len(abst) + ["challenge"] * len(challenge),
                     [i.text for i in pool + diag] + [r["text"] for r in abst + challenge],
                     [i.word for i in pool + diag] + [r["word"] for r in abst + challenge])
    # dot: one common non-rare validation mask selects checkpoints and fits
    # thresholds in both conditions, at every k and for every arm; rare-labelled
    # validation rows are reported only. Test is used whole.
    rare_set = set(C.RARE_TARGETS)
    selection = sorted((i for i in pool if part[i.text] == "val" and (i.word, i.sense) not in rare_set),
                       key=lambda i: i.text)
    rare_val = sorted((i for i in pool if part[i.text] == "val" and (i.word, i.sense) in rare_set),
                      key=lambda i: i.text)
    stages = {
        "selection_validation": {"rows": len(selection),
                                 "families": sorted({i.family for i in selection}),
                                 "texts": [i.text for i in selection]},
        "rare_validation_report_only": {"rows": len(rare_val),
                                        "families": sorted({i.family for i in rare_val})},
        "test": {"rows": sum(part[i.text] == "test" for i in pool),
                 "families": sorted({i.family for i in pool if part[i.text] == "test"})},
        "note": "k = 0 means zero positive optimizer exposure; rare-labelled validation rows "
                "exist but select nothing.",
    }

    rows = [{"text": i.text, "word": i.word, "sense": i.sense, "concept": i.concept, "family": i.family,
             "role": i.role, "register": reg.get(i.text, "disputed"), "part": part[i.text]} for i in pool]
    rows += [{"text": i.text, "word": i.word, "sense": i.sense, "concept": i.concept, "family": i.family,
              "role": i.role, "register": reg.get(i.text, "disputed"), "part": "diagnostic"} for i in diag]
    rows.sort(key=lambda r: (r["part"], r["family"], r["text"]))
    counts = {}
    for r in rows:
        c = counts.setdefault(f"{r['word']}/{r['sense']}", {})
        c.setdefault(r["part"], {"rows": 0, "families": set()})
        c[r["part"]]["rows"] += 1
        c[r["part"]]["families"].add(r["family"])
    counts = {k: {p: {"rows": v["rows"], "families": len(v["families"])} for p, v in sorted(c.items())}
              for k, c in sorted(counts.items())}
    body = {"rows": rows, "rare": rare,
            "abstention_gold": sorted(abst, key=lambda r: r["text"]),
            "challenge": sorted(challenge, key=lambda r: r["text"])}
    locked = {
        "format": FORMAT, "split_seed": SPLIT_SEED, "k_seed": K_SEED,
        "review_sha256": {k: _sha_file(HERE / v) for k, v in REVIEW_FILES.items()},
        "preflight_sha256": _sha_file(HERE / PREFLIGHT) if (HERE / PREFLIGHT).exists() else None,
        "preflight_revision": pre["revision"], "preflight_inventory_sha256": pre["inventory_sha256"],
        "inventory": {"words": C.INVENTORY, "anchors": C.CONCEPT_ANCHOR,
                      "retired_anchors": C.RETIRED_ANCHORS, "tokenizer_excluded": C.TOKENIZER_EXCLUDED,
                      "dropped_families": C.DROPPED_FAMILIES, "rare_targets": C.RARE_TARGETS,
                      "rare_k": C.RARE_K},
        "diagnostic_families": list(DIAGNOSTIC_FAMILIES),
        "counts": counts, "k0_donors": donors, "stages": stages,
        "train_rows_by_k": {f"{w}/{s}": {str(k): len(train_rows((w, s), k)) for k in C.RARE_K}
                            for w, s in C.RARE_TARGETS},
        **body,
        "rows_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
    }
    locked["manifest_sha256"] = locked["rows_sha256"]  # kept for continuity with the first freeze
    locked["locked_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in locked.items() if k != "locked_sha256"}, sort_keys=True).encode()).hexdigest()
    return locked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = freeze()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("rows", out["rows_sha256"][:12], "locked", out["locked_sha256"][:12],
          "train rows by k", out["train_rows_by_k"])
    print("selection validation rows", out["stages"]["selection_validation"]["rows"],
          "rare validation (report only)", out["stages"]["rare_validation_report_only"]["rows"],
          "test", out["stages"]["test"]["rows"])
    for t, v in out["k0_donors"].items():
        print(t, "testable" if v["testable"] else "UNTESTABLE", v["eligible_donors"])
    for t, v in out["rare"].items():
        print(t, "train families", v["train_families_available"], "enough for k=6:", v["enough_for_max_k"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

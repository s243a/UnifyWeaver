# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train every arm on cached features and report them side by side.

Same family split, decoder, epochs, learning rate, stopping rule and
validation-only threshold for every arm. On the compatibility corpus this
is plumbing, not the preregistered experiment (that needs the widened
inventory and the fresh corpus, §3 of the proposal).

    python3 examples/masked_sense_mapping/export_features.py --tiny --out /tmp/msm.npz
    python3 examples/masked_sense_mapping/run.py --features /tmp/msm.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import head as Hd  # noqa: E402
import splits as S  # noqa: E402

DEFAULT_ARMS = ("word", "halfway", "learned", "untied_sense", "untied_concept")


def run_arms(H, lex, words, senses, families, texts, inv, *, arms=DEFAULT_ARMS, seed=0,
             tau=0.1, epochs=300, lr=0.05, dk=None, proj_seed=0, target_accuracy=0.95,
             min_rows=10, min_families=3, min_contrastive=1, seq_keys=None,
             primary_words=("sick", "cool"), threshold_policy="overall"):
    if threshold_policy not in ("overall", "primary"):
        raise ValueError("threshold_policy is 'overall' or 'primary'")
    multi = np.array([len(inv.of(w)) > 1 for w in words])
    strata = [f"{w}/{s}" for w, s in zip(words, senses)]
    parts = np.array(S.family_split(families, seed, strata=strata))
    S.check_disjoint(parts, texts, words, seq_keys=seq_keys)
    sel = {p: np.flatnonzero((parts == p) & multi) for p in S.PARTS}
    pick = lambda p: (H[sel[p]], [words[i] for i in sel[p]], [senses[i] for i in sel[p]])  # noqa: E731
    tr, va, te = pick("train"), pick("val"), pick("test")
    fam_val = [families[i] for i in sel["val"]]
    probe = Hd.Head(inv, lex, "halfway", H.shape[1], tau=tau)
    support = probe.support(tr[1], tr[2])
    short = {c: support["contrastive_by_concept"].get(c, 0) for c in probe.rot_concepts
             if support["contrastive_by_concept"].get(c, 0) < min_contrastive}
    if short:
        raise ValueError(f"concepts below {min_contrastive} contrastive training rows: {short}")
    out = {"seed": seed, "tau": tau, "primary_words": list(primary_words),
           "threshold_policy": threshold_policy,
           "epochs": epochs, "lr": lr, "target_accuracy": target_accuracy,
           "min_rows": min_rows, "min_families": min_families,
           "counts": {p: int(len(sel[p])) for p in S.PARTS}, "support": support, "arms": {}}
    for arm in arms:
        h = Hd.Head(inv, lex, arm, H.shape[1], tau=tau, seed=seed, proj_seed=proj_seed,
                    dk=dk if arm.startswith("untied") else None)
        g0 = h.gradient_support(*tr)
        h.fit(*tr, *va, epochs=epochs, lr=lr)
        h.set_threshold(*va, families=fam_val, target_accuracy=target_accuracy,
                        min_rows=min_rows, min_families=min_families,
                        words=primary_words if threshold_policy == "primary" else None)
        r = h.evaluate(*te, primary_words=primary_words)
        r.update(best_epoch=h.best_epoch, params=h.param_counts(), gradient_support_init=g0,
                 ceilings={w: [round(c["max_binary_conf"], 4) for c in rows]
                           for w, rows in h.ceilings().items()})
        if arm == "learned":
            r["theta_deg"] = {c: float(np.degrees(Hd.G.THETA_MAX * np.tanh(v)))
                              for c, v in zip(h.rot_concepts, h.params["phi"])}
            r["theta_init_deg"] = dict(zip(h.rot_concepts, np.degrees(h.theta_prereg()).tolist()))
        out["arms"][arm] = r
    return out


def main(argv=None):
    import export_features as X
    sys.path.insert(0, str(HERE.parent / "observed_word_sense"))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--revision", help="required model revision (the pinned run); omit only for --tiny smoke features")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    items = X.compat_items()
    texts = [it.text for it in items]
    words = [it.word for it in items]
    inv = Hd.compat_inventory()
    H, lex, meta = X.load(a.features, texts=texts, words=words, inv=inv, revision=a.revision)
    if a.revision is None and meta.get("model") != "tiny_random_bert":
        ap.error("--revision is required for real-model features")
    res = run_arms(H, lex, words, [it.sense for it in items], [it.template for it in items],
                   texts, inv, seed=a.seed, epochs=a.epochs, seq_keys=meta["masked_seq_sha256"])
    res["features"] = {k: meta.get(k) for k in ("model", "revision", "resolved_commit", "vocab_sha256",
                                                "corpus_sha256", "items_sha256", "inventory_sha256",
                                                "H_sha256", "E_sha256")}
    for arm, r in res["arms"].items():
        print(f"{arm:15s} top1 (tie-adjusted) {r['top1_tie_adjusted']:.3f}  coverage {r['coverage']:.2f}  "
              f"answered {r['answered_accuracy']}  unresolved {r['unresolved']}  "
              f"primary macro {r['primary_macro'].get('top1_tie_adjusted')}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float, allow_nan=False))


if __name__ == "__main__":
    main()

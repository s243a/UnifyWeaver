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
             tau=0.1, epochs=300, lr=0.05, dk=None, target_accuracy=0.95):
    multi = np.array([len(inv.of(w)) > 1 for w in words])
    strata = [f"{w}/{s}" for w, s in zip(words, senses)]
    parts = np.array(S.family_split(families, seed, strata=strata))
    S.check_disjoint(parts, texts, words)
    sel = {p: np.flatnonzero((parts == p) & multi) for p in S.PARTS}
    pick = lambda p: (H[sel[p]], [words[i] for i in sel[p]], [senses[i] for i in sel[p]])  # noqa: E731
    tr, va, te = pick("train"), pick("val"), pick("test")
    out = {"seed": seed, "tau": tau, "epochs": epochs, "lr": lr,
           "counts": {p: int(len(sel[p])) for p in S.PARTS}, "arms": {}}
    for arm in arms:
        h = Hd.Head(inv, lex, arm, H.shape[1], tau=tau, seed=seed,
                    dk=dk if arm.startswith("untied") else None)
        h.fit(*tr, *va, epochs=epochs, lr=lr)
        h.set_threshold(*va, target_accuracy=target_accuracy)
        r = h.evaluate(*te)
        r.update(best_epoch=h.best_epoch, threshold=h.threshold, params=h.param_counts(),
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
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    items = X.compat_items()
    texts = [it.text for it in items]
    H, lex, meta = X.load(a.features, texts)
    res = run_arms(H, lex, [it.word for it in items], [it.sense for it in items],
                   [it.template for it in items], texts, Hd.compat_inventory(),
                   seed=a.seed, epochs=a.epochs)
    res["features"] = {k: meta[k] for k in ("model", "revision", "corpus_sha256", "H_sha256", "E_sha256")}
    for arm, r in res["arms"].items():
        print(f"{arm:15s} top1 {r['top1']:.3f}  coverage {r['coverage']:.2f}  "
              f"answered {r['answered_accuracy']}  unresolved {r['unresolved']}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

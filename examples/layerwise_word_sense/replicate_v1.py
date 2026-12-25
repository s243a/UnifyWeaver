# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Does the new code repeat locked run v1? (Step 4, before any new experiment.)

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B7. Same frozen features,
inventory, split, tau = 0.1, seed, optimizer, epoch rule and threshold rule as
masked_sense_mapping/locked_run.py. What changes is the head: every arm is
fitted by lens.Lens on dictionary.Dictionary, with one layer (the last), the
target masked, no word loss and only the inventory's senses as entries. The old
head never runs a training step or makes a key or a query here. Its threshold
and scoring rules are kept, because they belong to the receipt, and the new
sense score (metrics.score_layers) must agree with them on every test row.

The whole receipt is compared, not only the accuracies: epochs, thresholds,
angles, every prediction and every triplet, in all 36 fits. Whole numbers,
names, outcomes and missing values must be equal. Other numbers may differ by
TOL, because the two codes add in a different order. TOL was fixed on made-up
states (--rehearse) before the real features were read.

The old code is also run again on the same machine (--control), so that a
difference that comes from the machine is not blamed on the new code.

    python3 examples/layerwise_word_sense/replicate_v1.py --rehearse --out /tmp/rehearsal.json
    python3 examples/layerwise_word_sense/replicate_v1.py --control \\
        --features /tmp/masked_sense_locked_features.npz \\
        --out examples/layerwise_word_sense/results/replication_v1.json

Exit code 0 only if the receipt is reproduced. NumPy only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dictionary as D  # noqa: E402
import lens as Ln  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import head as Hd  # noqa: E402
import locked_run as L  # noqa: E402

RECEIPT = Path(L.HERE) / "results" / "locked_run_v1.json"
KIND = {"word": "word", "anchor": "anchor", "halfway": "halfway", "learned": "rotation_free",
        "untied_sense": "free_shared", "untied_concept": "free_shared"}
TOL = 1e-6
FEATURE_KEYS = ("model", "revision", "resolved_commit", "layer", "vocab_sha256", "H_sha256", "E_sha256",
                "items_sha256", "inventory_sha256")


class ConceptKeys(D.Dictionary):
    """v1's untied_concept arm: one free key per concept, shared by its senses.
    It is only needed here, so it is not one of the design's dictionaries."""

    def __init__(self, entries, lex, anchors):
        super().__init__(entries, lex, anchors, "free_shared")
        ks = [e.concept if e.concept is not None else i for i, e in enumerate(self.entries)]
        names = list(dict.fromkeys(ks))
        self.group = np.array([names.index(k) for k in ks])

    def init(self, n_layers):
        R = np.stack([self.halfway[self.group == g].mean(0) for g in range(self.group.max() + 1)])
        return {"R": R / np.linalg.norm(R, axis=1, keepdims=True)}

    def keys(self, prm):
        return super().keys({"R": prm["R"][self.group]})

    def back(self, prm, K, dK):
        d = super().back({"R": prm["R"][self.group]}, K, dK)["R"]
        g = np.zeros_like(prm["R"])
        np.add.at(g, self.group, d)
        return {"R": g}


class LensHead(Hd.Head):
    """v1's threshold and scoring rules on a Lens's queries and keys."""

    def __init__(self, inv, lex, arm, hdim, *, tau, seed, dk=None):
        super().__init__(inv, lex, arm, hdim, tau=tau, seed=seed, dk=dk)
        entries = [D.Entry(s.word, s.name, s.concept) for s in inv.senses]
        dic = (ConceptKeys(entries, lex, inv.anchors) if arm == "untied_concept"
               else D.Dictionary(entries, lex, inv.anchors, KIND[arm]))
        self.lens = Ln.Lens(dic, 1, hdim, tau=tau, seed=seed)
        self._take()

    def _take(self):
        p = self.lens.params
        self.params = {k: (v[0] if k in ("W", "b") else v) for k, v in p.items()}
        self._K = self.lens.keys()

    def keys(self, prm=None):
        return self._K

    def values(self):
        return self.lens.dic.halfway if self.untied else self._K

    def _query(self, prm, H):
        q, n = self.lens.project(self.lens.params, np.asarray(H)[None])
        return q[0], n[0]

    def loss_and_grads(self, *a, **k):
        raise RuntimeError("the old loss must not run in the replication")

    def fit(self, H, words, senses, Hv, wv, sv, *, epochs, lr):
        def block(H, ws, ss):
            rows = [M.Row(str(i), (w,), 0, w, s, "") for i, (w, s) in enumerate(zip(ws, ss, strict=True))]
            masks = [M.Masked(r.rid, "C2", (0,), False, True, True) for r in rows]
            return np.asarray(H)[None], Ln.targets(self.lens.dic, rows, masks)
        train = block(H, words, senses)
        if train[1].word_on.any() or not train[1].sense_on.all():
            raise RuntimeError("the replication trains the sense factor only")
        hist = self.lens.fit(lambda t: train, [(1.0, *block(Hv, wv, sv))], epochs=epochs, lr=lr)
        self.best_epoch = self.lens.best_epoch
        self._take()
        return hist

    def evaluate(self, H, words, senses, coverages=(0.5, 0.8)):
        many = [i for i, w in enumerate(words) if len(self.inv.of(w)) > 1]
        new = Me.score_layers(self.lens, np.asarray(H)[None], words, senses)["sense"][0][many]
        old = self.scores(H, words, senses)[1]
        if not np.allclose(new, old, rtol=0, atol=1e-12):
            raise RuntimeError(f"{self.arm}: the new sense score differs on {int((new != old).sum())} test rows")
        return super().evaluate(H, words, senses, coverages)


@contextlib.contextmanager
def new_head():
    """locked_run fits LensHead in place of its own head."""
    old = L.Hd.Head
    L.Hd.Head = LensHead
    try:
        yield
    finally:
        L.Hd.Head = old


def compare(want, got, tol=TOL, path=""):
    """-> ([(path, want, got)], largest accepted difference, numbers compared)."""
    if isinstance(want, dict) and isinstance(got, dict):
        if set(want) != set(got):
            return [(path, sorted(map(str, want)), sorted(map(str, got)))], 0.0, 0
        parts = [compare(want[k], got[k], tol, f"{path}/{k}") for k in sorted(want)]
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [(path, len(want), len(got))], 0.0, 0
        parts = [compare(a, b, tol, f"{path}[{i}]") for i, (a, b) in enumerate(zip(want, got))]
    elif type(want) is float and type(got) is float:
        d = abs(want - got)
        return ([] if d <= tol else [(path, want, got)]), (d if math.isfinite(d) else math.inf), 1
    else:
        same = type(want) is type(got) and want == got
        return ([] if same else [(path, want, got)]), 0.0, 1
    return (sum((p[0] for p in parts), []), max((p[1] for p in parts), default=0.0), sum(p[2] for p in parts))


def body(report):
    """What is compared: everything but the export's record, checked by hash, and
    the evidence flag, which only the original run may set."""
    r = json.loads(json.dumps({k: v for k, v in report.items() if k != "features"}, allow_nan=False))
    r["primary"].pop("evidence")
    return r


def result(want, got):
    bad, worst, n = compare(body(want), body(got))
    return {"reproduced": not bad, "values_compared": n, "largest_accepted_or_seen_difference": worst,
            "n_different": len(bad), "different": [[p, a, b] for p, a, b in bad[:40]]}


def run_new(states, lex, **kw):
    with new_head():
        return L.run(states, lex, **kw)


def made_up(seed=0, dim=768):
    """Random word rows and one random centre per sense, for the rehearsal."""
    rng = np.random.default_rng(seed)
    fz, rk = L.load_locked()
    inv = L.inventory()
    common = rng.normal(size=dim)
    lex = {w: 0.7 * common + rng.normal(size=dim) for w in inv.words()}
    sense = {(r["text"], r["word"]): r.get("sense") for r in fz["rows"] + fz["challenge"]}
    for t in L.R.build():
        for s in (t.query, t.positive, t.distractor):
            sense.setdefault((s.text, s.word), s.sense)
    centre = {}
    states = {}
    for t, w in L.feature_items(fz, rk):
        c = centre.setdefault((w, sense.get((t, w))), rng.normal(size=dim))
        states[t, w] = 0.35 * c + rng.normal(size=dim)
    return states, lex, fz, rk


def summary(rep):
    return {c: {a: {"best_epoch": r["best_epoch"], "threshold": r["threshold"],
                    "top1": r["classification_test"]["top1_tie_adjusted"],
                    "rank_wins": r["ranking"]["emitted"]["rank"]["win"]} for a, r in v["arms"].items()}
            for c, v in rep["conditions"].items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features")
    ap.add_argument("--rehearse", action="store_true", help="made-up states: the new head against the old one")
    ap.add_argument("--control", action="store_true", help="also run the old code again on this machine")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.rehearse == bool(a.features):
        ap.error("give --features or --rehearse")
    out = {"format": "layerwise_replication/1", "tolerance": TOL, "evidence": not a.rehearse,
           "machine": {"python": platform.python_version(), "numpy": np.__version__}}
    if a.rehearse:
        states, lex, fz, rk = made_up()
        want = L.run(states, lex, fz=fz, rk=rk)
        new = run_new(states, lex, fz=fz, rk=rk)
    else:
        import export_features as X
        want = json.loads(RECEIPT.read_text())
        fz, rk = L.load_locked()
        items = L.feature_items(fz, rk)
        H, lex, meta = X.load(a.features, texts=[t for t, _ in items], words=[w for _, w in items],
                              inv=L.inventory(), revision=L.PINNED["revision"])
        L.check_pinned(meta, fz, rk)
        L.check_feature_isolation(fz, rk, items, meta["masked_seq_sha256"])
        L.check_geometry(lex)
        off = {k: [want["features"][k], meta.get(k)] for k in FEATURE_KEYS if want["features"][k] != meta.get(k)}
        if off:
            raise SystemExit(f"these are not the features of locked run v1: {off}")
        out["features"] = {k: meta[k] for k in FEATURE_KEYS}
        states = {it: H[i] for i, it in enumerate(items)}
        new = run_new(states, lex, fz=fz, rk=rk)
        if a.control:
            out["old_code_again"] = result(want, L.run(states, lex, fz=fz, rk=rk))
    out.update(new_code=result(want, new), arms=summary(new), primary=new["primary"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({k: out[k] for k in ("old_code_again", "new_code") if k in out}, indent=1))
    return 0 if out["new_code"]["reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())

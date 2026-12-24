# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The locked runner for the masked-context sense mapping (proposal §5).

It runs only the preregistered experiment and refuses anything else:

  * Both locked payloads (results/freeze_v2.json, results/ranking_freeze_v1.json)
    are recomputed from source and must match what is stored, digest and all.
  * Each condition (sick/great primary, cool/chilly secondary) at k = 0/2/6
    fits on exactly that condition's training rows, selects the checkpoint and
    fits the abstention threshold on exactly the 105 locked selection rows, and
    is evaluated on the fixed test rows. The rare target's positive count is
    asserted per stage before fitting; at k = 0 it is zero everywhere but test.
  * Abstention, challenge, diagnostic and ranking sentences are never passed to
    a fit or a threshold; they are only scored.
  * Claim 3: every locked triplet is scored on the vectors a head emits (an
    abstention or a tie is not a win), and separately on the oracle-routed
    value of the gold sense (geometry only). Rank and same-candidate control
    sets are reported apart, and the consensus register-matched subset apart
    again. The paired bootstrap draws scene groups with replacement, once per
    draw for every arm, and carries all of a group's triplets.

Features come from export_features (masked-slot states keyed by text and word,
input rows E for the inventory and anchors). The runner reads nothing else.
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
import freeze as Fz  # noqa: E402
import head as Hd  # noqa: E402
import ranking_v1 as R  # noqa: E402

ARMS = ("word", "halfway", "learned", "untied_sense", "untied_concept")
PRIMARY = ("sick/great", 2, "learned", "halfway")
TIE = 1e-12
BOOT = 2000
BOOT_SEED = 20261227


class LockRefused(RuntimeError):
    pass


class Item:
    def __init__(self, text, word):
        self.text, self.word = text, word


def tiny_bert(texts, seed=0, hidden=32, layers=2, heads=2):
    """A random-weight BERT whose vocabulary covers the given texts (CI only)."""
    import os
    import re
    import tempfile
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    words = set()
    for t in texts:
        words.update(re.findall(r"[a-z0-9]+|[^\sa-z0-9]", t.lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if len(tok) != len(vocab):
        path = os.path.join(tempfile.mkdtemp(prefix="tinybert_"), "vocab.txt")
        with open(path, "w") as f:
            f.write("\n".join(vocab) + "\n")
        tok = BertTokenizerFast(vocab_file=path, do_lower_case=True)
    if len(tok) != len(vocab):
        raise RuntimeError("tiny tokenizer did not load its vocabulary")
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=layers,
                     num_attention_heads=heads, intermediate_size=2 * hidden, max_position_embeddings=64)
    return BertModel(cfg).eval(), tok


def check_feature_isolation(fz, rk, items, seq_keys):
    """Plain, masked and tokenized masked text disjoint across every part."""
    import splits as S
    part = {}
    for r in fz["rows"]:
        part[(r["text"], r["word"])] = r["part"]
    for r in fz["abstention_gold"]:
        part[(r["text"], r["word"])] = "abstention"
    for r in fz["challenge"]:
        part[(r["text"], r["word"])] = "challenge"
    for it in items:
        part.setdefault(it, "ranking")
    S.check_disjoint([part[it] for it in items], [t for t, _ in items], [w for _, w in items],
                     seq_keys=seq_keys)
    return True


def _canon_sha(payload, drop="locked_sha256"):
    return hashlib.sha256(json.dumps({k: v for k, v in payload.items() if k != drop},
                                     sort_keys=True).encode()).hexdigest()


def load_locked(freeze_path=HERE / "results" / "freeze_v2.json",
                ranking_path=HERE / "results" / "ranking_freeze_v1.json"):
    """Recompute both payloads and their digests; refuse any difference."""
    fz = json.loads(Path(freeze_path).read_text())
    rk = json.loads(Path(ranking_path).read_text())
    for name, p in (("freeze", fz), ("ranking", rk)):
        if _canon_sha(p) != p.get("locked_sha256"):
            raise LockRefused(f"{name}: stored payload does not match its locked_sha256")
    canon = lambda x: json.loads(json.dumps(x, sort_keys=True))  # noqa: E731
    if canon(Fz.freeze()) != fz:
        raise LockRefused("freeze: payload differs from a fresh recomputation from source")
    if canon(R.freeze(HERE)) != rk:
        raise LockRefused("ranking: payload differs from a fresh recomputation from source")
    return fz, rk


def inventory():
    senses = [Hd.Sense(w, s, c) for w, rows in C.INVENTORY.items() if w not in C.TOKENIZER_EXCLUDED
              for s, c in rows]
    return Hd.Inventory(senses, C.CONCEPT_ANCHOR)


def feature_items(fz, rk):
    """Every (text, word) the runner may need, in one fixed order."""
    out, seen = [], set()

    def add(t, w):
        if (t, w) not in seen:
            seen.add((t, w))
            out.append((t, w))
    for r in fz["rows"]:
        add(r["text"], r["word"])
    for r in fz["abstention_gold"] + fz["challenge"]:
        add(r["text"], r["word"])
    T = {t.tid: t for t in R.build()}
    for tid in rk["kept"]:
        for s in (T[tid].query, T[tid].positive, T[tid].distractor):
            add(s.text, s.word)
    return out


def stages(fz, target, k):
    """-> dict of row lists for one condition, with the per-stage counts checked."""
    w, s = target.split("/")
    rows = fz["rows"]
    picks = {p["text"] for p in fz["rare"][target]["k"][str(k)]}
    train = [r for r in rows if r["part"] == "train" and ((r["word"], r["sense"]) != (w, s) or r["text"] in picks)]
    sel_texts = fz["stages"]["selection_validation"]["texts"]
    by_text = {r["text"]: r for r in rows}
    selection = [by_text[t] for t in sel_texts]
    test = [r for r in rows if r["part"] == "test"]
    # checks: the locked selection set, nothing rare outside the k picks
    if len(selection) != fz["stages"]["selection_validation"]["rows"] or any(
            r["part"] != "val" for r in selection):
        raise LockRefused("selection rows are not the locked validation mask")
    rare = set(map(tuple, (x for x in C.RARE_TARGETS)))
    if any((r["word"], r["sense"]) in rare for r in selection):
        raise LockRefused("a rare-target row is in the selection mask")
    counts = {"train_rare_positives": sum((r["word"], r["sense"]) == (w, s) for r in train),
              "selection_rare_positives": sum((r["word"], r["sense"]) == (w, s) for r in selection),
              "test_rare_positives": sum((r["word"], r["sense"]) == (w, s) for r in test),
              "train_rows": len(train), "selection_rows": len(selection), "test_rows": len(test)}
    if counts["train_rare_positives"] != k:
        raise LockRefused(f"{target} k={k}: {counts['train_rare_positives']} training positives")
    if len({r['family'] for r in train if (r['word'], r['sense']) == (w, s)}) != k:
        raise LockRefused(f"{target} k={k}: positives do not come from k distinct families")
    return {"train": train, "selection": selection, "test": test, "counts": counts}


def _arrays(rows, states):
    H = np.stack([states[(r["text"], r["word"])] for r in rows])
    return H, [r["word"] for r in rows], [r["sense"] for r in rows]


def fit_arm(arm, st, states, lex, inv, *, seed=0, tau=0.1, epochs=300, lr=0.05, dk=None):
    hdim = len(next(iter(states.values())))
    h = Hd.Head(inv, lex, arm, hdim, tau=tau, seed=seed, dk=dk if arm.startswith("untied") else None)
    Htr, wtr, s_tr = _arrays(st["train"], states)
    Hsel, wsel, ssel = _arrays(st["selection"], states)
    h.fit(Htr, wtr, s_tr, Hsel, wsel, ssel, epochs=epochs, lr=lr)
    h.set_threshold(Hsel, wsel, ssel, families=[r["family"] for r in st["selection"]])
    return h


def emitted(h, state, word):
    p = h.predict(state, word)
    return p["vector"]


def oracle(h, word, sense):
    sid = f"{word}/{sense}"
    return h.values()[h.inv.index[sid]]


def outcome(q, p, d):
    """win, tie, loss or abstain for one triplet."""
    if q is None or p is None or d is None:
        return "abstain"
    a = float(np.dot(q, p) / (np.linalg.norm(q) * np.linalg.norm(p)))
    b = float(np.dot(q, d) / (np.linalg.norm(q) * np.linalg.norm(d)))
    if abs(a - b) <= TIE:
        return "tie"
    return "win" if a > b else "loss"


def score_triplets(h, triplets, states, *, mode):
    out = {}
    for t in triplets:
        if mode == "emitted":
            vs = [emitted(h, states[(s.text, s.word)], s.word) for s in (t.query, t.positive, t.distractor)]
        elif mode == "oracle":
            vs = [oracle(h, s.word, s.sense) for s in (t.query, t.positive, t.distractor)]
        else:
            raise ValueError(mode)
        out[t.tid] = outcome(*vs)
    return out


def summarize(outcomes, tids):
    n = len(tids)
    c = {k: sum(outcomes[t] == k for t in tids) for k in ("win", "tie", "loss", "abstain")}
    answered = n - c["abstain"]
    return {"n": n, **c, "strict_win_rate": c["win"] / n if n else None,
            "answered_coverage": answered / n if n else None,
            "conditional_accuracy": c["win"] / answered if answered else None}


def paired_bootstrap(outcomes_a, outcomes_b, tids, groups, *, draws=BOOT, seed=BOOT_SEED):
    """Difference in strict win rate, a minus b. Each draw resamples scene groups
    with replacement and carries every triplet of each drawn group; both arms use
    the same draw."""
    gids = sorted({groups[t] for t in tids})
    members = {g: [t for t in tids if groups[t] == g] for g in gids}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        pick = rng.integers(len(gids), size=len(gids))
        ts = [t for i in pick for t in members[gids[i]]]
        wa = sum(outcomes_a[t] == "win" for t in ts)
        wb = sum(outcomes_b[t] == "win" for t in ts)
        diffs.append((wa - wb) / len(ts))
    d = np.array(diffs)
    obs = (sum(outcomes_a[t] == "win" for t in tids) - sum(outcomes_b[t] == "win" for t in tids)) / len(tids)
    return {"diff": obs, "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "groups": len(gids), "draws": draws, "seed": seed}


def run(states, lex, *, fz=None, rk=None, arms=ARMS, ks=None, seed=0, epochs=300, lr=0.05, tau=0.1):
    fz, rk = (fz, rk) if fz is not None else load_locked()
    inv = inventory()
    need = feature_items(fz, rk)
    missing = [x for x in need if x not in states]
    if missing:
        raise LockRefused(f"{len(missing)} required feature rows missing")
    T = {t.tid: t for t in R.build()}
    kept = [T[t] for t in rk["kept"]]
    groups = rk["groups"]
    matched = set(rk["register_matched"])
    report = {"locked_sha256": {"freeze": fz["locked_sha256"], "ranking": rk["locked_sha256"]},
              "seed": seed, "epochs": epochs, "lr": lr, "tau": tau, "conditions": {}}
    for target in (t for t in (f"{w}/{s}" for w, s in C.RARE_TARGETS)):
        for k in (ks or C.RARE_K):
            st = stages(fz, target, k)
            cond = {"counts": st["counts"], "arms": {}}
            outs = {}
            sets = {"rank": [t for t in kept if t.target == target and t.kind == "rank"],
                    "control": [t for t in kept if t.target == target and t.kind == "control"]}
            sets["rank_register_matched"] = [t for t in sets["rank"] if t.tid in matched]
            for arm in arms:
                h = fit_arm(arm, st, states, lex, inv, seed=seed, tau=tau, epochs=epochs, lr=lr)
                Hte, wte, ste = _arrays(st["test"], states)
                cls = h.evaluate(Hte, wte, ste)
                rows = {}
                for mode in ("emitted", "oracle"):
                    o = score_triplets(h, sets["rank"] + sets["control"], states, mode=mode)
                    outs[(arm, mode)] = o
                    rows[mode] = {name: summarize(o, [t.tid for t in ts]) for name, ts in sets.items()}
                cond["arms"][arm] = {"classification_test": cls, "ranking": rows,
                                     "threshold": h.threshold, "threshold_status": h.threshold_status,
                                     "best_epoch": h.best_epoch}
            comp = {}
            for mode in ("emitted", "oracle"):
                if ("learned", mode) in outs and ("halfway", mode) in outs:
                    comp[mode] = {name: paired_bootstrap(outs[("learned", mode)], outs[("halfway", mode)],
                                                         [t.tid for t in ts], groups)
                                  for name, ts in sets.items() if ts}
            cond["learned_minus_halfway"] = comp
            report["conditions"][f"{target}@k={k}"] = cond
    t, k, a, b = PRIMARY
    report["primary"] = {"condition": f"{t}@k={k}", "comparison": f"{a} - {b}", "set": "rank",
                         "mode": "emitted",
                         "result": report["conditions"].get(f"{t}@k={k}", {}).get(
                             "learned_minus_halfway", {}).get("emitted", {}).get("rank")}
    return report


def main(argv=None):
    import export_features as X
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--revision", default=Fz.PINNED_REVISION)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fz, rk = load_locked()
    items = feature_items(fz, rk)
    H, lex, meta = X.load(a.features, texts=[t for t, _ in items], words=[w for _, w in items],
                          inv=inventory(), revision=a.revision)
    check_feature_isolation(fz, rk, items, meta["masked_seq_sha256"])
    states = {it: H[i] for i, it in enumerate(items)}
    rep = run(states, lex, fz=fz, rk=rk)
    rep["features"] = {k: meta[k] for k in ("H_sha256", "E_sha256", "items_sha256", "revision") if k in meta}
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(rep["primary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import freeze as Fz  # noqa: E402
import head as Hd  # noqa: E402
import ranking_v1 as R  # noqa: E402

# Heads fitted per condition. "word" and "anchor" are the endpoint controls;
# "untied_sense" is the ordinary label decoder: one learned key per sense, the
# same fixed values. Ranking also scores two unfitted baselines (raw lexical
# cosine of the target words, direct cosine of the masked states).
ARMS = ("word", "anchor", "halfway", "learned", "untied_sense", "untied_concept")
BASELINES = ("lexical_cosine", "masked_state_cosine")
PRIMARY = ("sick/great", 2, "learned", "halfway")
TIE = 1e-12
# Locked settings (proposal §5). run() takes overrides only for synthetic tests,
# and records whether the locked values were used.
LOCKED = {"seed": 0, "epochs": 300, "lr": 0.05, "tau": 0.1, "dk": None,
          "threshold": {"target_accuracy": 0.95, "min_rows": 10, "min_families": 3},
          "bootstrap": {"draws": 10000, "seed": 20261227},
          "coverages": (0.5, 0.8),
          "decision": "primary: learned - halfway strict-win difference, sick/great k=2, "
                      "emitted vectors, all locked rank triplets; supported if the 95% "
                      "paired group-bootstrap lower bound is > 0"}
BOOT = LOCKED["bootstrap"]["draws"]
BOOT_SEED = LOCKED["bootstrap"]["seed"]
PINNED = {"model": "bert-base-uncased", "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
          "layer": -1}
ANGLE_TOL_DEG = 0.01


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
    rgroup = {}
    for t in R.build():
        if t.tid in rk["kept"]:
            for snt in (t.query, t.positive, t.distractor):
                rgroup.setdefault((snt.text, snt.word), set()).add(rk["groups"][t.tid])
    for it in items:
        part.setdefault(it, "ranking")
    S.check_disjoint([part[it] for it in items], [t for t, _ in items], [w for _, w in items],
                     seq_keys=seq_keys)
    if seq_keys is not None:
        seen = {}
        for it, key in zip(items, seq_keys):
            if part[it] != "ranking":
                continue
            g = frozenset(rgroup.get(it, ()))
            if key in seen and seen[key] != g:
                raise ValueError(f"tokenized ranking context {it[0]!r} repeats across scene groups")
            seen[key] = g
    return True


def check_vectors(states, lex):
    """Refuse a nonfinite or zero masked state or lexical row."""
    for name, d in (("state", states), ("lexical row", lex)):
        for k, v in d.items():
            v = np.asarray(v, float)
            if not np.all(np.isfinite(v)) or not np.linalg.norm(v) > 0:
                raise LockRefused(f"{name} {k!r} is nonfinite or zero")


def check_geometry(lex, preflight_path=HERE / "results" / "preflight_v2.json", tol=ANGLE_TOL_DEG):
    """Exported lexical angles and the preregistered initial angles must match
    the frozen preflight within rounding."""
    import geometry as Gm
    pre = json.loads(Path(preflight_path).read_text())
    bad = []
    for sid, row in pre["senses"].items():
        if "alpha_deg" in row:
            w = sid.split("/")[0]
            got = math.degrees(Gm.angle(lex[w], lex[row["anchor"]]))
            if abs(got - row["alpha_deg"]) > tol:
                bad.append((sid, got, row["alpha_deg"]))
    h = Hd.Head(inventory(), lex, "learned", 2)
    for c, th in zip(h.rot_concepts, h.theta_prereg()):
        want = pre["concepts"][c]["prereg_theta_init_deg"]
        if abs(math.degrees(th) - want) > tol:
            bad.append((c, math.degrees(th), want))
    if bad:
        raise LockRefused(f"lexical geometry differs from the frozen preflight: {bad[:3]}")
    return True


def check_pinned(meta, fz, rk):
    """The real run accepts only the pinned model, its resolved commit and the
    last layer, with the vocabulary hash and library versions recorded, from an
    export bound to both locked payloads."""
    want = {"model": PINNED["model"], "revision": PINNED["revision"],
            "resolved_commit": PINNED["revision"], "layer": PINNED["layer"],
            "freeze_locked_sha256": fz["locked_sha256"], "ranking_locked_sha256": rk["locked_sha256"]}
    got = {k: meta.get(k) for k in want}
    if got != want:
        raise LockRefused(f"features are not from the pinned model and locked payloads: {got}")
    v = meta.get("vocab_sha256")
    if not (isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
        raise LockRefused("features carry no vocabulary hash")
    for k in ("torch", "transformers"):
        if not isinstance(meta.get(k), str) or not meta[k]:
            raise LockRefused(f"features carry no {k} version")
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


def fit_arm(arm, st, states, lex, inv, cfg):
    hdim = len(next(iter(states.values())))
    h = Hd.Head(inv, lex, arm, hdim, tau=cfg["tau"], seed=cfg["seed"],
                dk=cfg["dk"] if arm.startswith("untied") else None)
    Htr, wtr, s_tr = _arrays(st["train"], states)
    Hsel, wsel, ssel = _arrays(st["selection"], states)
    h.fit(Htr, wtr, s_tr, Hsel, wsel, ssel, epochs=cfg["epochs"], lr=cfg["lr"])
    h.set_threshold(Hsel, wsel, ssel, families=[r["family"] for r in st["selection"]],
                    **cfg["threshold"])
    return h


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(na) and np.isfinite(nb) and na > 0 and nb > 0):
        raise LockRefused("zero or nonfinite vector in a cosine")
    return float(np.dot(a, b) / (na * nb))


def outcome(q, p, d):
    """win, tie, loss or abstain for one triplet (any missing vector abstains)."""
    if q is None or p is None or d is None:
        return "abstain"
    a, b = _cos(q, p), _cos(q, d)
    if abs(a - b) <= TIE:
        return "tie"
    return "win" if a > b else "loss"


def _sents(t):
    return (t.query, t.positive, t.distractor)


def triplet_vectors(h, t, states, lex, mode):
    """-> ([q, p, d] vectors or None each, triplet confidence or None)."""
    if mode == "emitted":
        ps = [h.predict(states[(s.text, s.word)], s.word) for s in _sents(t)]
        confs = [p["confidence"] for p in ps]
        conf = None if any(c is None for c in confs) or any(
            p["reason"] in ("tie", "collision") for p in ps) else min(confs)
        return [p["vector"] for p in ps], conf
    if mode == "emitted_unthresholded":
        # the top sense's value whenever the prediction is resolved, ignoring the
        # head's own threshold (for matched coverage only)
        V, vs, confs = h.values(), [], []
        for s in _sents(t):
            p = h.predict(states[(s.text, s.word)], s.word)
            if p["reason"] in ("tie", "collision", "one_sense_inventory"):
                vs.append(None)
                confs.append(None)
                continue
            top = max(p["distribution"], key=p["distribution"].get)
            vs.append(V[h.inv.index[top]])
            confs.append(p["confidence"])
        return vs, (None if any(c is None for c in confs) else min(confs))
    if mode == "oracle":
        V = h.values()
        return [V[h.inv.index[f"{s.word}/{s.sense}"]] for s in _sents(t)], None
    if mode == "lexical_cosine":
        return [np.asarray(lex[s.word], float) for s in _sents(t)], None
    if mode == "masked_state_cosine":
        return [np.asarray(states[(s.text, s.word)], float) for s in _sents(t)], None
    raise ValueError(mode)


def score_triplets(h, triplets, states, lex=None, *, mode):
    out, conf = {}, {}
    for t in triplets:
        vs, c = triplet_vectors(h, t, states, lex, mode)
        out[t.tid] = outcome(*vs)
        conf[t.tid] = c
    return out, conf


def summarize(outcomes, tids):
    n = len(tids)
    c = {k: sum(outcomes[t] == k for t in tids) for k in ("win", "tie", "loss", "abstain")}
    answered = n - c["abstain"]
    return {"n": n, **c, "strict_win_rate": c["win"] / n if n else None,
            "answered_coverage": answered / n if n else None,
            "conditional_accuracy": c["win"] / answered if answered else None}


def matched_coverage(outcomes, conf, tids, coverage):
    """Strict win rate over the most confident `coverage` share of triplets,
    ranked by the minimum confidence of their three predictions. Outcomes and
    confidences come from the unthresholded top sense (mode
    emitted_unthresholded), so every arm is compared at the same coverage. A tie at the cutoff enters as a group: every triplet
    with the cutoff confidence is kept, and the realized coverage is reported.
    "exact" gives the requested coverage itself: the cutoff group contributes
    its mean win rate for the share it fills (as Head.accuracy_at_coverage), so
    arms compare at the same coverage. Unavailable when the resolved triplets cannot reach the coverage."""
    n = len(tids)
    el = [t for t in tids if conf.get(t) is not None]
    need = math.ceil(coverage * n - 1e-12)
    if n == 0 or len(el) < need:
        return {"coverage": coverage, "available": False}
    cs = sorted((conf[t] for t in el), reverse=True)
    cut = cs[need - 1]
    keep = [t for t in el if conf[t] >= cut]
    wins = sum(outcomes[t] == "win" for t in keep)
    above = [t for t in el if conf[t] > cut]
    tie = [t for t in el if conf[t] == cut]
    fill = need - len(above)
    exact = (sum(outcomes[t] == "win" for t in above)
             + fill * sum(outcomes[t] == "win" for t in tie) / len(tie)) / need
    return {"coverage": coverage, "available": True,
            "exact": {"n": need, "strict_win_rate": exact},
            "realized": {"kept": len(keep), "coverage": len(keep) / n,
                         "strict_win_rate": wins / len(keep)}}


def paired_bootstrap(outcomes_a, outcomes_b, tids, groups, *, draws=BOOT, seed=BOOT_SEED):
    """Difference in strict win rate, a minus b. Each draw resamples scene groups
    with replacement and carries every triplet of each drawn group; both arms use
    the same draw."""
    gids = sorted({groups[t] for t in tids})
    members = {g: [t for t in tids if groups[t] == g] for g in gids}
    size = np.array([len(members[g]) for g in gids], float)
    net = np.array([sum((outcomes_a[t] == "win") - (outcomes_b[t] == "win") for t in members[g])
                    for g in gids], float)
    rng = np.random.default_rng(seed)
    d = []
    for i in range(0, draws, 1000):  # in blocks of 1,000 draws
        pick = rng.integers(len(gids), size=(min(1000, draws - i), len(gids)))
        d.append(net[pick].sum(1) / size[pick].sum(1))
    d = np.concatenate(d)
    obs = (sum(outcomes_a[t] == "win" for t in tids) - sum(outcomes_b[t] == "win" for t in tids)) / len(tids)
    return {"diff": obs, "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "groups": len(gids), "draws": draws, "seed": seed}


def per_sense(h, rows, states):
    """Tie-adjusted top-1 per word sense (multi-sense words), and the macro over
    the primary-role senses."""
    out = {}
    for w, s in sorted({(r["word"], r["sense"]) for r in rows}):
        rr = [r for r in rows if (r["word"], r["sense"]) == (w, s)]
        if len(h.inv.of(w)) < 2:
            continue
        H, ws, ss = _arrays(rr, states)
        _, corr, _, unres = h.scores(H, ws, ss)
        out[f"{w}/{s}"] = {"n": len(rr), "top1_tie_adjusted": float(corr.mean()),
                           "unresolved": int(unres.sum()),
                           "role": sorted({r["role"] for r in rr})}
    prim = [v["top1_tie_adjusted"] for v in out.values() if v["role"] == ["primary"]]
    return {"senses": out, "primary_macro": float(np.mean(prim)) if prim else None}


def predict_rows(h, rows, states):
    out = []
    for r in rows:
        p = h.predict(states[(r["text"], r["word"])], r["word"])
        out.append({"text": r["text"], "word": r["word"], "gold": r.get("sense"),
                    "family": r.get("family"), "sense": p["sense"], "reason": p["reason"],
                    "confidence": p["confidence"]})
    return out


def report_only(h, fz, st, states):
    """Held-out sets, scored and never fitted on."""
    rare_val = [r for r in fz["rows"] if r["part"] == "val" and r["text"] not in
                set(fz["stages"]["selection_validation"]["texts"])]
    diag = [r for r in fz["rows"] if r["part"] == "diagnostic"]
    ab = predict_rows(h, fz["abstention_gold"], states)
    reasons = {}
    for x in ab:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    return {"rare_validation": predict_rows(h, rare_val, states),
            "diagnostic": predict_rows(h, diag, states),
            "challenge": predict_rows(h, fz["challenge"], states),
            "abstention": {"rows": ab, "reasons": reasons, "n": len(ab),
                           "selected": sum(x["sense"] is not None for x in ab)}}


def _arm_record(h, cfg):
    rec = {"threshold": h.threshold, "threshold_status": h.threshold_status,
           "threshold_policy": dict(cfg["threshold"], fit_on="selection_validation"),
           "best_epoch": h.best_epoch, "params": h.param_counts(), "tau": h.tau,
           "ceilings": {w: [{k: v for k, v in r.items()} for r in rows]
                        for w, rows in h.ceilings().items()}}
    if h.arm == "learned":
        th = Hd.G.THETA_MAX * np.tanh(h.params["phi"])
        rec["theta_deg"] = {c: float(np.degrees(t)) for c, t in zip(h.rot_concepts, th)}
        rec["theta_prereg_deg"] = {c: float(np.degrees(t)) for c, t in
                                   zip(h.rot_concepts, h.theta_prereg())}
    return rec


def run(states, lex, *, fz=None, rk=None, arms=ARMS, ks=None, evidence=False, **overrides):
    """evidence is set only by main(), after the pinned-model, geometry and
    feature-isolation checks; any programmatic run is non-evidence."""
    fz, rk = (fz, rk) if fz is not None else load_locked()
    unknown = set(overrides) - set(LOCKED)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    cfg = {**LOCKED, **overrides}
    locked_settings = not overrides and tuple(arms) == ARMS and ks is None
    inv = inventory()
    need = feature_items(fz, rk)
    missing = [x for x in need if x not in states]
    if missing:
        raise LockRefused(f"{len(missing)} required feature rows missing")
    check_vectors({k: states[k] for k in need}, {w: lex[w] for w in inv.words()})
    T = {t.tid: t for t in R.build()}
    kept = [T[t] for t in rk["kept"]]
    groups = rk["groups"]
    matched = set(rk["register_matched"])
    bs = cfg["bootstrap"]
    report = {"locked_sha256": {"freeze": fz["locked_sha256"], "ranking": rk["locked_sha256"]},
              "settings": {k: v for k, v in cfg.items()}, "locked_settings": locked_settings,
              "arms": list(arms), "baselines": list(BASELINES), "conditions": {}}
    for target in (f"{w}/{s}" for w, s in C.RARE_TARGETS):
        for k in (ks or C.RARE_K):
            st = stages(fz, target, k)
            fam = {name: sorted({r["family"] for r in st[name]
                                 if (r["word"], r["sense"]) == tuple(target.split("/"))})
                   for name in ("train", "selection", "test")}
            cond = {"counts": st["counts"], "rare_families": fam, "arms": {}, "baselines": {}}
            sets = {"rank": [t for t in kept if t.target == target and t.kind == "rank"],
                    "control": [t for t in kept if t.target == target and t.kind == "control"]}
            sets["rank_register_matched"] = [t for t in sets["rank"] if t.tid in matched]
            allt = sets["rank"] + sets["control"]
            outs = {}
            for arm in arms:
                h = fit_arm(arm, st, states, lex, inv, cfg)
                Hte, wte, ste = _arrays(st["test"], states)
                rec = {"classification_test": h.evaluate(Hte, wte, ste, coverages=cfg["coverages"]),
                       "per_sense_test": per_sense(h, st["test"], states),
                       "report_only": report_only(h, fz, st, states), **_arm_record(h, cfg),
                       "ranking": {}}
                for mode in ("emitted", "oracle"):
                    o, cf = score_triplets(h, allt, states, lex, mode=mode)
                    outs[(arm, mode)] = o
                    r = {name: summarize(o, [t.tid for t in ts]) for name, ts in sets.items()}
                    if mode == "emitted":
                        ou, cu = score_triplets(h, allt, states, lex, mode="emitted_unthresholded")
                        for name, ts in sets.items():
                            r[name]["matched_coverage"] = [
                                matched_coverage(ou, cu, [t.tid for t in ts], c) for c in cfg["coverages"]]
                    r["triplets"] = o
                    rec["ranking"][mode] = r
                cond["arms"][arm] = rec
            for b in BASELINES:
                o, _ = score_triplets(None, allt, states, lex, mode=b)
                outs[(b, "baseline")] = o
                cond["baselines"][b] = {**{name: summarize(o, [t.tid for t in ts])
                                           for name, ts in sets.items()}, "triplets": o}
            comp = {}
            if ("learned", "emitted") in outs:
                others = [(a, "emitted") for a in arms if a != "learned"] + \
                         [(b, "baseline") for b in BASELINES]
                for other in others:
                    comp[other[0]] = {name: paired_bootstrap(outs[("learned", "emitted")], outs[other],
                                                            [t.tid for t in ts], groups, **bs)
                                      for name, ts in sets.items() if ts}
                if ("halfway", "oracle") in outs:
                    comp["halfway_oracle"] = {
                        name: paired_bootstrap(outs[("learned", "oracle")], outs[("halfway", "oracle")],
                                               [t.tid for t in ts], groups, **bs)
                        for name, ts in sets.items() if ts}
            cond["learned_minus"] = comp
            report["conditions"][f"{target}@k={k}"] = cond
    t, k, a, b = PRIMARY
    res = report["conditions"].get(f"{t}@k={k}", {}).get("learned_minus", {}).get(b, {}).get("rank")
    report["primary"] = {"condition": f"{t}@k={k}", "comparison": f"{a} - {b}", "set": "rank",
                         "mode": "emitted", "rule": cfg["decision"], "result": res,
                         "supported": None if res is None else bool(res["ci95"][0] > 0),
                         "evidence": bool(evidence and locked_settings)}
    return report


def main(argv=None):
    import export_features as X
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fz, rk = load_locked()
    items = feature_items(fz, rk)
    H, lex, meta = X.load(a.features, texts=[t for t, _ in items], words=[w for _, w in items],
                          inv=inventory(), revision=PINNED["revision"])
    check_pinned(meta, fz, rk)
    check_feature_isolation(fz, rk, items, meta["masked_seq_sha256"])
    check_geometry(lex)
    states = {it: H[i] for i, it in enumerate(items)}
    rep = run(states, lex, fz=fz, rk=rk, evidence=True)
    rep["features"] = {k: meta.get(k) for k in ("model", "revision", "resolved_commit", "layer",
                                                "vocab_sha256", "torch", "transformers", "H_sha256",
                                                "E_sha256", "items_sha256", "inventory_sha256")}
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(rep["primary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

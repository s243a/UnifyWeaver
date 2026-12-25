# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The development run on the frozen pool (step 5b).

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md D5 and D6. It sizes the locked
experiment and tests its rules. It is NOT evidence for or against H1 or any other
hypothesis, and its mean differences may not change a threshold or a rule. What is
trained, picked and scored is fixed by pool_plan.py, whose digest is pinned there.

  start     John's delta, the model as loaded, its input table, the dictionary, the
            plan, the code and the library versions go into one receipt, before any
            state exists. Every later call must find the very same facts
  export    all layers, for every planned input, from the pinned model. Inputs that
            must be one input are checked as encoded, and again in the states, also
            when a file is reused. The states carry the receipt's digest
  gate      the temperature rule on the full dictionary: every entry reaches 0.9 at
            0.025, or the run stops
  fits      one file per fit in the work folder. A finished fit is not run again
  report    refused unless every fit is there and every family is scored exactly once
            per arm and seed, with every value finite

    python3 examples/layerwise_word_sense/pool_run.py --made-up --work /tmp/w --out /tmp/r.json
    python3 examples/layerwise_word_sense/pool_run.py --tiny --work /tmp/w --out /tmp/r.json
    # the real run: once with --start and John's delta, then without
    python3 examples/layerwise_word_sense/pool_run.py --start --delta D --receipt R.json --states S.npz
    python3 examples/layerwise_word_sense/pool_run.py --receipt R.json --states S.npz --work DIR \\
        --out examples/layerwise_word_sense/results/dev_run_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import dictionary as D  # noqa: E402
import export_layers as X  # noqa: E402
import lens as Ln  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import pool_plan as Pl  # noqa: E402

KEEP = ("word", "sense", "joint", "log_loss_sense", "margin_norm", "sense_conf")
CEILING, FLOOR_SD, FEW = 0.98, 0.1, 5
POWER_Z = 1.96 + 1.28
# The true gain on partly masked sentences that the sample size assumes. An assumption
# for planning, not a measured effect, and not John's delta.
GAIN = 0.05
CODE = ("pool_run.py", "pool_plan.py", "export_layers.py", "lens.py", "dictionary.py", "metrics.py", "masking.py",
        "words.py", "dev_pool.py", "dev_review.py", "../masked_sense_mapping/geometry.py")


def build_dictionary(plan, vector):
    """vector: word -> its input embedding."""
    senses = {w: list(s.items()) for w, s in P.SENSES.items()}
    entries = D.make_entries(senses, P.ANCHOR, plan.others)
    return D.Dictionary(entries, {e.word: np.asarray(vector(e.word), dtype=np.float64) for e in entries}, P.ANCHOR)


def gate_tau(dic):
    """The temperature rule on the whole dictionary, before any fit."""
    p = D.sitting_probability(dic.keys({}), dic.n_senses, Pl.TAU)
    low = np.argsort(p)[:8]
    out = {"entries": len(dic), "words": len(dic.words), "tau": Pl.TAU, "below_0.9": int((p < 0.9).sum()),
           "lowest": [[dic.entries[i].eid, round(float(p[i]), 4)] for i in low]}
    if out["below_0.9"]:
        raise SystemExit(f"the temperature rule fails on this dictionary: {out}")
    return out


def kind_of(r):
    return "sense" if r.sense is not None else "other" if "@" in r.rid else "neighbour"


class Data:
    """The plan, its states and dictionary, and what a fit needs from them."""

    def __init__(self, plan, man, H, dic, *, lr=Pl.LR, limit=Pl.LIMIT, patience=Pl.PATIENCE, rank=Pl.RANK):
        self.plan, self.dic, self.store = plan, dic, Ln.Store([(r, tuple(h)) for r, h in man["keys"]], H)
        self.lr, self.limit, self.patience, self.rank = lr, limit, patience, rank
        self.row = plan.row
        self.verified = frozenset(k for p in plan.pairs["C6"] for k in p)

    def block(self, masks, uniform=()):
        return self.store.get(masks), Ln.targets(self.dic, [self.row[m.rid] for m in masks], masks, uniform=uniform)


def fit(data, f):
    """-> (record, {array name: array}) for one planned fit."""
    t0 = time.time()
    plan = data.plan
    mixture, teach_doubt = Pl.ARMS[f.arm]
    rows, able = Pl.training(plan, f)
    away = {r.family for r in rows} & {fid for fid, x in plan.role[f.fold].items() if x != "train"}
    if away:
        raise ValueError(f"{f.name}: training rows from other roles: {sorted(away)[:3]}")
    whole = data.block([plan.banks[r.rid]["C1"][0] for r in rows]) if mixture is M.INTACT else None
    count, c2_words = Counter(), set()      # (row class, condition, what) -> rows, over all epochs
    row = plan.row

    def batch(t):
        if whole is not None:
            return whole
        drawn = []
        ms = M.bank_epoch(rows, plan.banks, mixture, f.seed, t, drawn)
        count.update((kind_of(r), c, "drawn") for r, c in drawn)
        flat = data.verified & {m.key for m in ms} if teach_doubt else ()
        ms = [m for m in ms if m.word_loss or m.sense_loss]
        for m in ms:
            at = kind_of(row[m.rid]), m.condition
            count.update((*at, k) for k, on in (("used", True), ("word_loss", m.word_loss), ("sense_loss", m.sense_loss),
                                                ("even_odds", m.key in flat)) if on)
            if m.condition == "C2" and m.word_loss:
                c2_words.update(row[m.rid].admissible)
        return data.block(ms, flat)
    H = data.store.H
    model = Ln.Lens(data.dic, H.shape[1], H.shape[2], tau=Pl.TAU, seed=f.seed,
                    rank=data.rank if f.rank else None, dtype=np.float32)
    pick = [(w, *data.block([x.mask for x in ts])) for w, ts in plan.pick[f.fold]]
    hist = model.fit(batch, pick, epochs=data.limit, lr=data.lr, patience=data.patience)
    if whole is not None:
        for r in rows:
            for k in ("drawn", "used", "word_loss") + (("sense_loss",) if r.sense is not None else ()):
                count[kind_of(r), "C1", k] += model.last_epoch
    used = {}
    for (kind, c, k), n in sorted(count.items()):
        used.setdefault(kind, {}).setdefault(c, {})[k] = n
    rec = {"best_epoch": model.best_epoch, "last_epoch": model.last_epoch,
           "each_layers_own_best_epoch": model.layer_best_epoch,
           "settled": model.last_epoch - model.best_epoch >= data.patience,
           "picking_loss": np.round(hist[model.best_epoch - 1][1], 5).tolist(),
           "training_rows": len(rows), "other_words_trained": len(able), "params": model.param_counts(),
           "rows_by_class_and_condition": used, "words_in_used_c2_sets": sorted(c2_words)}
    arrays = {}
    for (kind, c, q), ts in Pl.scoring(plan, f.fold).items():
        rs = [x.row for x in ts]
        S = Me.score_layers(model, data.store.get([x.mask for x in ts]), [r.word for r in rs], [r.sense for r in rs])
        for k in KEEP if kind == "sense" else ("word",):
            arrays[f"{kind}|{c}|{q}|{k}"] = S[k]
        if (kind, c) == ("sense", "C2"):
            arrays[f"{kind}|{c}|{q}|admissible"] = Me.set_credit(model, data.store.get([x.mask for x in ts]),
                                                                 [r.admissible for r in rs])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec, arrays


def digest_arrays(arrays):
    return Pl.sha({k: X.sha(np.asarray(v)) for k, v in sorted(arrays.items())})


def run_fits(data, work, stamp, *, fits=None, log=print):
    """Each fit is written once, under the digest of everything it depends on."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in fits or Pl.fits():
        at = work / f"{f.name}.npz"
        if not at.exists():
            rec, arrays = fit(data, f)
            tmp = work / f"{f.name}.part.npz"
            np.savez(tmp, meta=np.array(json.dumps({"stamp": stamp, "record": rec, "arrays": digest_arrays(arrays)})), **arrays)
            tmp.rename(at)
            log(f"{f.name}: best epoch {rec['best_epoch']} of {rec['last_epoch']}, {rec['seconds']} s")
        with np.load(at, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: z[k] for k in z.files if k != "meta"}
        if meta["stamp"] != stamp or meta["arrays"] != digest_arrays(arrays):
            raise ValueError(f"{at} belongs to another run or was changed")
        out[f.name] = (meta["record"], arrays)
    return out


# --- the report ---------------------------------------------------------------------


def merge(plan, got, arm, seed, kind, c, q, k):
    """{test key: (L,)} over the four folds: each planned test once, and no other."""
    out = {}
    for fold in range(Pl.FOLDS):
        ts = Pl.scoring(plan, fold)[kind, c, q]
        one = Me.collect(ts, got[Pl.Fit(arm, fold, seed).name][1][f"{kind}|{c}|{q}|{k}"])
        if set(out) & set(one):
            raise ValueError("a family is scored twice")
        out.update(one)
    if set(out) != {x.key for x in plan.score[kind][c, q]}:
        raise ValueError("a planned test has no score")
    if k == "admissible":            # a score exactly where the set passed the rule
        on = {x.key: x.row.admissible is not None for x in plan.score[kind][c, q]}
        if any(not np.all(np.isfinite(v) == on[t]) for t, v in out.items()):
            raise ValueError(f"{arm} {kind} {c} {k}: a score is missing or was not planned")
    elif k != "margin_norm" and not all(np.all(np.isfinite(v)) for v in out.values()):
        raise ValueError(f"{arm} {kind} {c} {k}: a score is not finite")
    return out


def by_family(plan, scores, tests, only=lambda x: True):
    """(families, L): mean over a sentence's masks, then over the family's sentences."""
    per, fam = {}, {}
    for x in tests:
        if only(x):
            per.setdefault(x.row.rid, []).append(scores[x.key])
            fam[x.row.rid] = x.row.family
    acc = {}
    for rid, v in per.items():
        acc.setdefault(fam[rid], []).append(np.mean(v, 0))
    return sorted(acc), np.array([np.mean(acc[f], 0) for f in sorted(acc)])


def boot(F, draws):
    F = np.asarray(F, float)
    if len(F) < 2:
        return {"mean": np.round(F.mean(0), 5).tolist(), "families": len(F)}
    mean, lo, hi, _ = Me.paired_bootstrap(F, draws=draws, seed=0)
    r = lambda a: np.round(np.atleast_1d(a), 5).tolist()  # noqa: E731
    return {"mean": r(mean), "low": r(lo), "high": r(hi), "families": len(F)}


def h1_differences(plan, got, seed):
    """H1's own aggregation, mixed minus intact, per family. {"intact", "partial"}"""
    cells = Pl.h1_cells(plan)
    n_layers = next(iter(got.values()))[1]["sense|C1|None|joint"].shape[0]
    layers = [l for l in cells["layers"] if l < n_layers]
    per = {}
    for arm in ("mixed", "intact"):
        for c, cell in cells["cells"].items():
            allowed = {tuple(k) for k, _, _ in cell}
            s = merge(plan, got, arm, seed, "sense", c, Pl.RATE if c in ("C3", "C4") else None, "joint")
            m = Me.locked_family_scores(cell, {k: v for k, v in s.items() if k in allowed}, n_layers=n_layers)
            if sorted(m) != cells["families"]:
                raise ValueError("families differ from the plan")
            per[arm, c] = np.array([m[f][layers].mean() for f in cells["families"]])
    d = {c: per["mixed", c] - per["intact", c] for c in cells["cells"]}
    w = cells["weights"]
    mean = {a: {"C1": float(per[a, "C1"].mean()), "partial": float(sum(w[c] * per[a, c].mean() for c in w))}
            for a in ("mixed", "intact")}
    return {"intact": d["C1"], "partial": sum(w[c] * d[c] for c in w)}, mean


def sizing(diff, effect, eligible=1.0, draws=10000):
    """D6. diff: one value per family, seeds averaged. Its mean is not used. effect:
    delta for the intact half (assuming no true loss), GAIN for the partial half."""
    diff = np.asarray(diff, float)
    pick = np.random.default_rng(0).integers(len(diff), size=(draws, len(diff)))
    up = float(np.percentile(diff[pick].std(1, ddof=1), 80))
    sd = max(up, FLOOR_SD)
    n = (POWER_Z * sd / effect) ** 2
    return {"effect": effect, "sd": round(float(diff.std(ddof=1)), 5), "sd_upper_80": round(up, 5), "sd_used": round(sd, 5),
            "families_needed": math.ceil(math.ceil(n - 1e-9) / eligible - 1e-9)}


def doubt(plan, got, arm, seed, kind):
    """How much more certain than the input allows, on inputs that are the same for
    both senses: the pair's mean log loss minus log 2. Zero only at equal odds. The
    two sentences must get one distribution, so their gold odds add to 1."""
    s = merge(plan, got, arm, seed, "sense", kind, None, "log_loss_sense")
    of = {}
    for x in plan.score["sense"][kind, None]:
        of.setdefault(x.row.family, []).append(s[x.key])
    pairs = np.array([of[f] for f in sorted(of)])                # (families, 2, L)
    if np.abs(np.exp(-pairs).sum(1) - 1).max() > 1e-6:
        raise ValueError("one input, two distributions")
    return pairs.mean(1) - math.log(2)


def exact_halves(plan, got):
    """Sense given the word where the two sentences look the same: exactly one half
    in every family. Refuse the run otherwise."""
    n = 0
    for f in Pl.fits():
        arrays = got[f.name][1]
        for c in ("C1", "C2", "C6", "differing"):
            ts = Pl.scoring(plan, f.fold)["sense", c, None]
            _, F = by_family(plan, Me.collect(ts, arrays[f"sense|{c}|None|sense"]), ts)
            F = F[:, :1] if c in ("C1", "C2") else F
            if np.abs(F - 0.5).max() > 1e-12:
                raise ValueError(f"{f.name} {c}: not one half where the inputs are the same")
            n += F.size
    return n


def raw_credit(Htr, wtr, strn, H, w, s):
    """No projection: each layer's state against the training mean of each sense."""
    unit = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)  # noqa: E731
    Htr, H, out = unit(Htr), unit(H), np.zeros((H.shape[0], len(w)))
    for word in sorted(set(w)):
        names = sorted({b for a, b in zip(wtr, strn) if a == word})
        K = np.stack([unit(Htr[:, [i for i, k in enumerate(zip(wtr, strn)) if k == (word, n)]].mean(1)) for n in names])
        at = [i for i, a in enumerate(w) if a == word]
        C = np.round(np.einsum("slh,lnh->sln", K, H[:, at]), Me.TIE_DECIMALS)
        top = C == C.max(0)
        gold = np.array([names.index(s[i]) for i in at])
        out[:, at] = np.take_along_axis(top, gold[None, None, :], 0)[0] / top.sum(0)
    return out


def controls(data):
    """Per condition, from the training families of each fold: the raw states, and
    what position, length and the mask pattern give without any word."""
    plan, out = data.plan, {}
    size = {rid: sum(p) for rid, p in plan.pieces.items()}
    spot = {r.rid: sum(plan.pieces[r.rid][:r.target]) for r in plan.sense}
    feats = lambda ms: Me.shortcut_features([size[m.rid] for m in ms], [spot[m.rid] for m in ms], [m.hidden for m in ms])  # noqa: E731
    for (c, q), ts in plan.score["sense"].items():
        if c == "differing" or (q is not None and q != Pl.RATE):
            continue
        raw, base = {}, {}
        for fold in range(Pl.FOLDS):
            role = plan.role[fold]
            tr = [m for r in plan.sense if role[r.family] == "train" for m in plan.banks[r.rid][c]
                  if c in ("C1", "C2", "C6") or m.clue_visible]
            te = [x for x in ts if role[x.row.family] == "score" and (c in ("C1", "C2", "C6") or x.mask.clue_visible)]
            wt, st = ([getattr(data.row[m.rid], k) for m in tr] for k in ("word", "sense"))
            w, s = ([getattr(x.row, k) for x in te] for k in ("word", "sense"))
            raw.update(Me.collect(te, raw_credit(data.store.get(tr), wt, st, data.store.get([x.mask for x in te]), w, s)))
            b = Me.simple_baseline(feats(tr), wt, st, feats([x.mask for x in te]), w, s, steps=300)
            base.update(Me.collect(te, b[None]))
        ok = lambda x: x.key in raw  # noqa: E731
        out[c] = {"raw_states": np.round(by_family(plan, raw, ts, ok)[1].mean(0), 5).tolist(),
                  "position_length_and_mask": round(float(by_family(plan, base, ts, ok)[1].mean()), 5)}
    return out


def shares(got, arm):
    """What the arm's fits drew and what they used, per class of row, as shares."""
    n = Counter()
    for f in Pl.fits():
        if f.arm == arm and not f.words and not f.rank:
            for kind, cells in got[f.name][0]["rows_by_class_and_condition"].items():
                for c, x in cells.items():
                    n.update({(kind, c, k): v for k, v in x.items()})
    out = {}
    for kind in ("sense", "neighbour", "other"):
        for k in ("drawn", "used", "word_loss", "sense_loss", "even_odds"):
            tot = sum(n[kind, c, k] for c in M.CONDITIONS)
            if tot:
                out.setdefault(kind, {})[k] = {"rows": tot, **{c: round(n[kind, c, k] / tot, 4)
                                                               for c in M.CONDITIONS if n[kind, c, k]}}
    return out


def hidden_target(data, got, draws, mlm=None):
    """C2, two separate scores: the original word on top, and any admissible word on
    top. The second only where the set passed the rule, so a word that fits is no
    mistake there. mlm: BERT's own two credits on the same sentences and words."""
    plan = data.plan
    ts = plan.score["sense"]["C2", None]
    on = lambda x: x.row.admissible is not None  # noqa: E731
    size = [len(x.row.admissible) for x in ts if on(x)]
    out = {"sentences": len(ts), "sentences_with_a_set": len(size), "families_with_a_set": len({x.row.family for x in ts if on(x)}),
           "mean_words_in_a_set": round(float(np.mean(size)), 3)}
    for arm, seeds in (("intact", Pl.SEEDS), ("mixed", Pl.SEEDS), ("uniform", Pl.SEEDS[:1])):
        def credit(k, only):
            return boot(np.mean([by_family(plan, merge(plan, got, arm, s, "sense", "C2", None, k), ts, only)[1]
                                 for s in seeds], 0), draws)
        out[arm] = {"original_word": credit("word", lambda x: True), "original_word_where_a_set": credit("word", on),
                    "any_admissible_word": credit("admissible", on)}
    if mlm is None:
        out["bert_mlm"] = "not computed: these states are not BERT's"
    else:
        a, b = (Me.collect(ts, v[None]) for v in mlm)
        out["bert_mlm"] = {"among": "the words of the dictionary", "original_word": boot(by_family(plan, a, ts)[1], draws),
                           "original_word_where_a_set": boot(by_family(plan, a, ts, on)[1], draws),
                           "any_admissible_word": boot(by_family(plan, b, ts, on)[1], draws)}
    return out


def bert_mlm(data, model, ids):
    """BERT's own masked-word head on the last layer's stored C2 states, over the
    dictionary's words. -> original-word credit, admissible credit (nan: no set)."""
    import torch
    ts = data.plan.score["sense"]["C2", None]
    words = data.dic.words
    with torch.no_grad():
        z = model.cls(torch.from_numpy(np.array(data.store.get([x.mask for x in ts])[-1])))
    z = z.float().cpu().numpy()[:, [ids(w) for w in words]]
    top = z == z.max(1, keepdims=True)
    first = np.array([top[i, words.index(x.row.word)] / top[i].sum() for i, x in enumerate(ts)], float)
    any_ = np.array([np.nan if x.row.admissible is None else top[i, [words.index(w) for w in x.row.admissible]].sum() / top[i].sum()
                     for i, x in enumerate(ts)], float)
    return first, any_


def report(data, got, *, delta, draws=2000, mlm=None):
    plan = data.plan
    names = [f.name for f in Pl.fits()]
    if set(got) != set(names):
        raise ValueError("not every planned fit is there, or there is another one")
    out = {"fits": {n: got[n][0] for n in names}}
    out["exact_halves_checked"] = exact_halves(plan, got)
    late = [n for n in names if not got[n][0]["settled"]]
    out["stopping"] = {"past_the_first_limit": [n for n in names if got[n][0]["last_epoch"] > Pl.FIRST_LIMIT],
                       "not_settled": late}

    diffs, means = zip(*(h1_differences(plan, got, s) for s in Pl.SEEDS))
    size = {}
    for half in ("intact", "partial"):
        d = np.mean([x[half] for x in diffs], 0)
        size[half] = dict(sizing(d, delta if half == "intact" else GAIN), sd_of_each_seed=[round(float(x[half].std(ddof=1)), 5) for x in diffs],
                          development_mean_not_used=round(float(d.mean()), 5),
                          mean_of_each_seed=[round(float(x[half].mean()), 5) for x in diffs],
                          mean_of_each_fold=[round(float(np.mean([v for v, f in zip(d, Pl.h1_cells(plan)["families"])
                                                                  if plan.role[k][f] == "score"])), 5)
                                             for k in range(Pl.FOLDS)])
    joint = {a: {c: round(float(np.mean([m[a][c] for m in means])), 5) for c in ("C1", "partial")}
             for a in ("mixed", "intact")}
    out["sizing"] = {"delta": delta, "assumed_true_gain": GAIN,
                     "what": "a planning estimate. It assumes no true loss on whole sentences and the stated true gain on "
                             "partly masked ones. The folds share training sentences, so it promises no power",
                     "halves": size, "joint_accuracy": joint,
                     "families_needed": max(v["families_needed"] for v in size.values()),
                     "ceiling": all(joint[a]["partial"] >= CEILING for a in joint),
                     "usable": not late and not all(joint[a]["partial"] >= CEILING for a in joint)}

    clue = lambda x: x.mask.clue_visible  # noqa: E731
    blind = lambda x: not x.mask.clue_visible  # noqa: E731
    cells, per_word = {}, {}
    for arm, seeds in (("intact", Pl.SEEDS), ("mixed", Pl.SEEDS), ("uniform", Pl.SEEDS[:1])):
        for (c, q), ts in plan.score["sense"].items():
            for tag, only in ((("", lambda x: True),) if c in ("C1", "C2", "C6", "differing")
                              else (("clue left", clue), ("no marked clue", blind))):
                if not any(map(only, ts)):
                    continue
                cell = {"tests": sum(map(only, ts))}
                for k in ("word", "sense", "joint", "sense_conf", "log_loss_sense"):
                    fs = [by_family(plan, merge(plan, got, arm, s, "sense", c, q, k), ts, only) for s in seeds]
                    F = np.mean([x[1] for x in fs], 0)
                    cell[k] = boot(F, draws)
                    if k in ("sense", "joint") and c == "C1":
                        for w in P.SENSES:
                            at = [i for i, f in enumerate(fs[0][0]) if f.split("/")[0] == w]
                            per_word.setdefault(w, {"families": len(at), "very_few": len(at) < FEW})[f"{arm}/{k}"] = \
                                np.round(F[at].mean(0), 4).tolist()
                cells[" ".join(x for x in (arm, c, "" if q is None else str(q), tag) if x)] = cell
    out["cells"], out["whole_sentences_by_word"] = cells, per_word

    out["doubt"] = {"what": "mean log loss of the pair minus log 2, on inputs that are the same for both senses; "
                            "a controlled test, not calibration on naturally unclear text"}
    s0 = Pl.SEEDS[0]
    for kind in ("C6", "differing"):
        ex = {a: doubt(plan, got, a, s0, kind) for a in Pl.ARMS}
        out["doubt"][kind] = dict({a: boot(v, draws) for a, v in ex.items()},
                                  uniform_minus_mixed=boot(ex["uniform"] - ex["mixed"], draws))

    near = {}
    for arm in ("intact", "mixed"):
        for (c, q), ts in plan.score["near"].items():
            sc = [merge(plan, got, arm, s, "near", c, q, "word") for s in Pl.SEEDS]
            words = sorted({x.row.word for x in ts})
            near[f"{arm} {c}"] = {"all": boot(np.mean([by_family(plan, m, ts)[1] for m in sc], 0), draws),
                                  "by_word": {w: np.round(np.mean([by_family(plan, m, ts, lambda x: x.row.word == w)[1].mean(0)
                                                                   for m in sc], 0), 4).tolist() for w in words}}
    out["neighbour_words"] = near

    others = {}
    for f in Pl.fits():
        if f.arm == "uniform" or (f.seed != s0):
            continue
        exp = Pl.exposure(plan, f)
        ts = Pl.scoring(plan, f.fold)["plain", "C1", None]
        S = got[f.name][1]["plain|C1|None|word"]
        g = [Pl.word_class(x.row.word, exp) for x in ts]
        others[f.name] = {k: {"rows": g.count(k), "words": len({x.row.word for x, y in zip(ts, g) if y == k}),
                              "word": np.round(S[:, [y == k for y in g]].mean(1), 4).tolist()} for k in Pl.CLASSES if k in g}
        others[f.name]["held out, but in a C2 set"] = sorted(w for w in exp["only in a C2 set"] if Pl.held_out(w))
    out["other_words"] = others
    out["conditions_drawn_and_used"] = {a: shares(got, a) for a in Pl.ARMS}
    out["hidden_target"] = hidden_target(data, got, draws, mlm)
    out["controls"] = controls(data)
    return out


# --- states -------------------------------------------------------------------------


def made_up(plan, man, dim=40, hdim=56, n_layers=4, noise=0.35):
    """States with known answers, a function of the encoded input alone: the target's
    word if visible, its sense as far as the evidence goes (none at layer 0), noise.
    A neighbour sentence with its target hidden is the same input as the sense sentence
    beside it, so it gets that state. They say nothing about BERT."""
    rng = np.random.default_rng(5)
    shared = rng.normal(size=dim)
    vec = {}

    def vector(w):
        if w not in vec:
            g = np.random.default_rng(int(Pl.order("vector", w)[:12], 16))
            vec[w] = 0.5 * shared + g.normal(size=dim)
        return vec[w]
    dic = build_dictionary(plan, vector)
    maps = rng.normal(size=(n_layers, dim, hdim)) / math.sqrt(hdim)
    strength = np.linspace(0.0, 0.8, n_layers)
    fam, row = {f.fid: f for f in plan.families}, plan.row
    ms = {m.key: m for b in plan.banks.values() for v in b.values() for m in v}
    ms.update({x.mask.key: x.mask for bl in plan.pick.values() for _, ts in bl for x in ts})
    ms.update({x.mask.key: x.mask for cells in plan.score.values() for ts in cells.values() for x in ts})
    H = np.empty((len(man["keys"]), n_layers, hdim), dtype=np.float32)
    done = {}
    for i in sorted(range(len(H)), key=lambda i: row[man["keys"][i][0]].sense is None):       # sense sentences first
        (rid, hid), seq, pos = man["keys"][i], man["sequences"][i], man["positions"][i]
        j = done.setdefault((tuple(seq), pos), i)
        if j != i:
            H[i] = H[j]
            continue
        r, m = row[rid], ms[rid, tuple(hid)]
        word = dic.U[dic.by_word[r.word][0]] * (seq[pos] != 103)
        sense = np.zeros(dim)
        if r.sense is not None:
            k = {"clue": 1.0, "unknown": 0.5, "indistinguishable": 0.0}[P.evidence(fam[r.family], r, m)]
            sense = k * (dic.halfway[dic.index[f"{r.word}/{r.sense}"]] - dic.halfway[dic.by_word[r.word]].mean(0))
        g = np.random.default_rng(int(hashlib.sha256(json.dumps([seq, pos]).encode()).hexdigest()[:12], 16))
        eps = noise * g.normal(size=(n_layers, dim)) / math.sqrt(dim) * (np.arange(n_layers) > 0)[:, None]
        H[i] = np.einsum("ld,ldh->lh", word + strength[:, None] * sense + eps + 0.05 * shared, maps)
    X.one_layer0([(tuple(s), p) for s, p in zip(man["sequences"], man["positions"])], H)
    X.check_states(H)
    return H, dic


def tiny(plan, hidden=32, layers=2):
    """A random BERT with the real word list, through the real exporter."""
    import torch
    from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast
    tok = BertTokenizerFast(vocab_file=str(P.VOCAB), do_lower_case=True)
    if len(tok) != len(P.vocabulary()):
        tok = BertTokenizerFast(vocab=dict(P.vocabulary()), do_lower_case=True)
    torch.manual_seed(0)
    return BertForMaskedLM(BertConfig(vocab_size=len(P.vocabulary()), hidden_size=hidden, num_hidden_layers=layers,
                                      num_attention_heads=2, intermediate_size=2 * hidden,
                                      max_position_embeddings=64)).eval(), tok


def from_checkpoint(name, revision=None):
    """BERT with its masked-word head, refused if any weight of either was not in the
    checkpoint: a freshly drawn head would pass for BERT's own prediction."""
    from transformers import AutoModelForMaskedLM
    model, info = AutoModelForMaskedLM.from_pretrained(name, revision=revision, output_loading_info=True)
    all_ = {**dict(model.named_parameters(remove_duplicate=False)), **dict(model.named_buffers(remove_duplicate=False))}
    missing = set(info["missing_keys"])
    there = {all_[k].data_ptr() for k in all_ if k not in missing}
    new = sorted(k for k in missing if k not in all_ or all_[k].data_ptr() not in there)     # a tied copy is not new
    if new or info["mismatched_keys"]:
        raise ValueError(f"weights that are not in the checkpoint: {(new + sorted(map(str, info['mismatched_keys'])))[:4]}")
    return model.eval()


# --- the receipt --------------------------------------------------------------------


def libraries():
    """What does the arithmetic. No machine or user name."""
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    out = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system(),
           "blas": f"{blas.get('name')} {blas.get('version')}"}
    for n in ("numpy", "torch", "transformers", "tokenizers"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def facts(delta, who, man, dic, settings, gate=None, head=None):
    """Everything that a number of this run depends on, apart from the states."""
    return json.loads(json.dumps({
        "format": "layerwise_dev_receipt/1", "delta": delta, "assumed_true_gain": GAIN, "model": who, "mlm_head_sha256": head,
        "freeze_sha256": Pl.FREEZE_SHA, "plan_sha256": Pl.PLAN_SHA, "manifest_sha256": man["sha256"],
        "dictionary": {"entries": [e.eid for e in dic.entries], "vectors_sha256": X.sha(dic.U), "halfway_sha256": X.sha(dic.halfway),
                       "temperature_rule": gate},
        "settings": settings, "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in CODE},
        "libraries": libraries()}))


def write_receipt(path, now):
    """Once. A receipt that is there is never written over."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(now, indent=1, sort_keys=True, allow_nan=False) + "\n")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def check_receipt(path, now):
    """-> the receipt's digest, refused unless every fact is still the same."""
    was = json.loads(Path(path).read_text())
    wrong = sorted(k for k in {*was, *now} if was.get(k) != now.get(k))
    if wrong:
        raise ValueError(f"not the run that was started, other: {', '.join(wrong)}")
    return Pl.sha(was)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT")
    ap.add_argument("--start", action="store_true", help="write the receipt and stop. No states may exist yet")
    ap.add_argument("--delta", type=float, help="with --start only: John's accepted loss on whole sentences")
    ap.add_argument("--receipt", help="the receipt that --start wrote; a rehearsal keeps its own in the work folder")
    ap.add_argument("--states", help="where the exported states are kept; reused if already there")
    ap.add_argument("--work", help="one file per finished fit")
    ap.add_argument("--limit", type=int, help="fewer epochs, in a rehearsal only")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--shard", help="i/n: run every n-th fit from the i-th (0-based) and stop, without a report")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    play = a.made_up or a.tiny
    if a.made_up and a.tiny:
        ap.error("one rehearsal at a time")
    if a.start != (a.delta is not None):
        ap.error("delta is fixed once, with --start, and read from the receipt after that")
    if a.delta is not None and not 0 < a.delta < 1:
        ap.error("delta must be between 0 and 1")
    if not play and (not a.receipt or not a.states or a.limit):
        ap.error("the real run needs --receipt and --states, and no --limit")
    if not a.start and not (a.work and (a.out or a.shard or a.export_only)):
        ap.error("needs --work and --out")
    say = lambda s: print(s, flush=True)  # noqa: E731
    at = Path(a.receipt or Path(a.work or ".") / "receipt.json")
    if a.start and (at.exists() or (a.states and Path(a.states).exists())):
        ap.error("the receipt comes first, once: a receipt or states are already there")
    if not a.start and not play and not at.exists():
        ap.error("no receipt: start the run with --start and John's delta")

    settings = {"limit": Pl.LIMIT, "patience": Pl.PATIENCE, "lr": Pl.LR, "tau": Pl.TAU, "rank": Pl.RANK}
    if play:
        settings.update(limit=a.limit or 60, patience=15, rank=8)
    gate = head = model = None
    if a.made_up:
        plan, man = Pl.locked()
        H, dic = made_up(plan, man)
        who = {"model": "made-up states"}
    else:
        if a.tiny:
            model, tok = tiny(None)
            who = X.identity(model.base_model, tok, "tiny_random_bert", None)
        else:
            from transformers import AutoTokenizer
            pin = X.pinned()
            tok = AutoTokenizer.from_pretrained(pin["model"], revision=pin["revision"])
            model = from_checkpoint(pin["model"], pin["revision"])
            who = X.identity(model.base_model, tok, pin["model"], pin["revision"])     # as loaded, on every call
            wrong = [k for k in X.IDENTITY if who[k] != pin[k]]
            if wrong:
                raise ValueError(f"not the pinned model: {wrong}")
        plan, man = Pl.locked(tok)
        E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        dic = build_dictionary(plan, lambda w: E[tok.convert_tokens_to_ids(w)])
        gate = None if a.tiny else gate_tau(dic)
        head = Pl.sha({k: X.sha(v.detach().float().cpu().numpy()) for k, v in sorted(model.cls.state_dict().items())})
    delta = a.delta if a.start else json.loads(at.read_text())["delta"] if at.exists() else 0.05
    now = facts(delta, who, man, dic, settings, gate, head)
    if a.start or (play and not at.exists()):
        try:
            write_receipt(at, now)
        except FileExistsError:
            if a.start:
                raise
    receipt = check_receipt(at, now)
    if a.start:
        say(f"receipt {receipt}, delta {delta}")
        return 0
    if a.made_up:
        came = {}
    elif a.states:
        if not Path(a.states).exists():
            if a.shard:
                raise ValueError("no states yet: run --export-only once before the shards")
            X.export(a.states, model.base_model, tok, who["model"], who["revision"], man, expect=who, locked=man["sha256"],
                     note={"receipt_sha256": receipt})
        _, H, came = X.load(a.states, man, expect=who, locked=man["sha256"])
        if came.get("receipt_sha256") != receipt:
            raise ValueError("these states were exported under another receipt")
    else:
        came = {}
        H = X.layer_states(model.base_model, tok.pad_token_id, man, info=came)
    same = X.check_same(man, H)
    say(f"{len(man['keys'])} inputs, {man['distinct_inputs']} distinct, states {H.shape}")
    if a.export_only:
        return 0
    data = Data(plan, man, H, dic, lr=settings["lr"], limit=settings["limit"], patience=settings["patience"], rank=settings["rank"])
    stamp = Pl.sha([receipt, X.sha(H)])
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        run_fits(data, a.work, stamp, fits=Pl.fits()[i::n], log=say)
        return 0
    got = run_fits(data, a.work, stamp, log=say)
    out = {"format": "layerwise_dev_run/1", "development_only": True, "evidence": False, "rehearsal": play,
           "receipt": now, "receipt_sha256": receipt, "H_sha256": X.sha(H),
           "states": dict(same, layer0_max_relative_deviation=came.get("layer0_max_relative_deviation"))}
    mlm = None if model is None else bert_mlm(data, model, tok.convert_tokens_to_ids)
    out.update(report(data, got, delta=delta, draws=200 if play else 2000, mlm=mlm))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    say(json.dumps(out["sizing"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

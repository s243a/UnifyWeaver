# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The locked test of H1, from exported states to its two reports.

Every rule is in locked_plan.py and results/locked_run_plan_v1.json, pinned by digest.
This module computes them: the 11 fits, H1, the secondary tests, the descriptive tables,
and, in a file of its own, the side look at the awkward sentences.

The run on real states needs John's own yes. The order is: receipt, states, training,
gate, scores, reports. The receipt is written once, before any state, from a clean commit,
and every later step must find the same facts. Training saves projections and no score.
Test sentences are scored only after all 11 fits are trained and H1's six have settled. If
one of those six hasn't, no score of any fit is ever computed. A report that is there is
never written over.

    python3 locked_run.py --made-up --work DIR --out /tmp/main.json --side-out /tmp/side.json
    python3 locked_run.py --tiny    --work DIR --out /tmp/main.json --side-out /tmp/side.json

    python3 locked_run.py --start --receipt R.json --states S.npz
    python3 locked_run.py --receipt R.json --states S.npz --work DIR --export-only
    python3 locked_run.py --receipt R.json --states S.npz --work DIR --shard 0/2
    python3 locked_run.py --receipt R.json --states S.npz --work DIR \\
        --out results/locked_run_v1.json --side-out results/locked_side_v1.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import export_layers as X  # noqa: E402
import lens as Ln  # noqa: E402
import locked_plan as Lp  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import pool_plan as Pl  # noqa: E402
import pool_report as Rp  # noqa: E402
import pool_run as Pr  # noqa: E402

CODE = ("locked_run.py", "locked_plan.py", "locked_set.py", "locked_review.py", "locked_pool.py", "pool_report.py",
        *Pr.CODE, "dictionary_check.py", *(f"../visible_word_sense/{n}.py" for n in ("pairs_v1", "pairs_v3", "review")),
        *(f"../masked_sense_mapping/{n}.py" for n in ("corpus_v2", "crossed_v1", "crossed_v2", "crossed_v3", "crossed_v4", "ranking_v1", "splits")))
SHOWN = ("word", "sense", "joint")
AT = {c: Lp.RATE if c in ("C3", "C4") else None for c in M.CONDITIONS}      # the rate that H1 and training use


class Data:
    """The plan, its states and dictionary, and what a fit needs from them."""

    def __init__(self, plan, man, h1, H, dic, *, lr=Lp.LR, limit=Lp.LIMIT, patience=Lp.PATIENCE):
        Lp.unread(man)
        self.plan, self.h1, self.dic = plan, h1, dic
        self.store = Ln.Store([(r, tuple(h)) for r, h in man["keys"]], H)
        self.lr, self.limit, self.patience = lr, limit, patience
        self.row = plan.row
        self.rows, self.able = Lp.training(plan)
        self.verified = frozenset(k for p in plan.pairs["C6"] for k in p)

    def block(self, masks, dic, uniform=(), word=True):
        T = Ln.targets(dic, [self.row[m.rid] for m in masks], masks, uniform=uniform)
        return self.store.get(masks), T if word else replace(T, word_on=np.zeros(len(masks), bool))


def as_kind(dic, kind):
    """The same entries and planes under another dictionary."""
    out = copy.copy(dic)
    out.kind = kind
    return out


def lens(data, f):
    H = data.store.H
    return Ln.Lens(as_kind(data.dic, Lp.ARMS[f.arm].kind), H.shape[1], H.shape[2], tau=Lp.TAU, seed=f.seed, dtype=np.float32)


def train(data, f):
    """-> (record, parameters) of one planned fit. It reads no test sentence."""
    t0, plan, arm = time.time(), data.plan, Lp.ARMS[f.arm]
    model = lens(data, f)
    rows, dic, mixture = data.rows, model.dic, dict(arm.mixture)
    Lp.guard({r.family for r in rows}, "train")
    Lp.guard({x.row.family for _, ts in plan.pick[0] for x in ts}, "pick")
    wanted = lambda m: (m.word_loss and arm.word_loss) or m.sense_loss  # noqa: E731
    count = Counter()

    def batch(t):
        drawn = []
        ms = M.bank_epoch(rows, plan.banks, mixture, f.seed, t, drawn)
        flat = data.verified & {m.key for m in ms} if arm.doubt else frozenset()
        ms = [m for m in ms if wanted(m) or m.key in flat]
        count.update((Pr.kind_of(r), "drawn", c) for r, c in drawn)
        count.update((Pr.kind_of(data.row[m.rid]), "used", m.condition) for m in ms)
        return data.block(ms, dic, flat, arm.word_loss)
    if mixture == M.INTACT:             # the same whole sentences in every epoch
        whole = batch(1)
        batch_ = lambda t: whole  # noqa: E731
    else:
        batch_ = batch
    pick = [(w, *data.block([x.mask for x in ts if wanted(x.mask)], dic, word=arm.word_loss)) for w, ts in plan.pick[0]]
    hist = model.fit(batch_, pick, epochs=data.limit, lr=data.lr, patience=data.patience)
    rec = {"best_epoch": model.best_epoch, "last_epoch": model.last_epoch, "each_layers_own_best_epoch": model.layer_best_epoch,
           "settled": model.last_epoch - model.best_epoch >= data.patience,
           "picking_loss": np.round(hist[model.best_epoch - 1][1], 5).tolist(), "params": model.param_counts(),
           "training_rows": len(rows), "scalars": dic.scalars(model.params),
           "shares": {k: {} for k in ("sense", "neighbour", "other")}}
    for (kind, what, c), n in sorted(count.items()):
        tot = sum(v for (a, b, _), v in count.items() if (a, b) == (kind, what))
        rec["shares"][kind].setdefault(what, {})[c] = round(n / tot, 4)
    if arm.kind.startswith("rotation"):
        rec["angle_alpha_past_anchor_deg"] = {k: np.round(v, 3).tolist() for k, v in dic.angles(model.params).items()}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec, model.params


def names_of(plan, f, side=False):
    """{array: (kind, condition, rate, score)}: exactly what one fit must be scored on."""
    out = {}
    if side and f.arm not in Lp.MAIN_ARMS:
        return out
    for kind, cells in plan.score.items():
        if (kind == "side") != side:
            continue
        for c, q in cells:
            ks = {"sense": Pr.KEEP, "side": SHOWN}.get(kind, ("word",))
            for k in ks + (("admissible",) if (kind, c) == ("sense", "C2") else ()):
                out[f"{kind}|{c}|{q}|{k}"] = kind, c, q, k
    return out


def score(data, f, params):
    """-> (main scores, side scores) of one trained fit."""
    model, out = lens(data, f), ({}, {})
    if set(params) != set(model.params) or any(params[k].shape != v.shape for k, v in model.params.items()):
        raise ValueError(f"{f.name}: these are not this fit's parameters")
    model.params = params
    for side in (False, True):
        want, seen = names_of(data.plan, f, side), {}
        for name, (kind, c, q, k) in want.items():
            if (kind, c, q) not in seen:
                ts = data.plan.score[kind][c, q]
                Lp.guard({x.row.family for x in ts}, "side" if side else "score")
                rs, h = [x.row for x in ts], data.store.get([x.mask for x in ts])
                seen[kind, c, q] = Me.score_layers(model, h, [r.word for r in rs], [r.sense for r in rs])
                if (kind, c) == ("sense", "C2"):
                    seen[kind, c, q]["admissible"] = Me.set_credit(model, h, [r.admissible for r in rs])
            out[side][name] = seen[kind, c, q][k]
    return out


def check_scores(data, f, arrays, side=False):
    """Every planned array, no other, each of its full shape, and finite where a score is due."""
    want = names_of(data.plan, f, side)
    if set(arrays) != set(want):
        raise ValueError(f"{f.name}: {len(set(want) - set(arrays))} planned arrays are missing, {len(set(arrays) - set(want))} are not planned")
    for name, (kind, c, q, k) in want.items():
        ts = data.plan.score[kind][c, q]
        if arrays[name].shape != (data.store.H.shape[1], len(ts)):
            raise ValueError(f"{f.name} {name}: scores of shape {arrays[name].shape} for {len(ts)} tests")
        due = np.array([k != "admissible" or x.row.admissible is not None for x in ts])
        if k != "margin_norm" and not np.array_equal(np.isfinite(arrays[name]), np.broadcast_to(due, arrays[name].shape)):
            raise ValueError(f"{f.name} {name}: a score is missing or was not planned")
    return arrays


def keep(at, stamp, make):
    """The file's content, made first if it is not there, under the digest of all it depends on."""
    if not at.exists():
        rec, arrays = make()
        tmp = at.with_name(at.stem + ".part.npz")
        np.savez(tmp, meta=np.array(json.dumps({"stamp": stamp, "record": rec, "arrays": Pr.digest_arrays(arrays)})), **arrays)
        tmp.rename(at)
    with np.load(at, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    if meta["stamp"] != stamp or meta["arrays"] != Pr.digest_arrays(arrays):
        raise ValueError(f"{at} belongs to another run or was changed")
    return meta["record"], arrays


def train_all(data, work, stamp, *, fits=None, log=print):
    """-> {fit: (record, parameters)}. One file per trained fit, and no score in it."""
    work, out = Path(work), {}
    work.mkdir(parents=True, exist_ok=True)
    for f in fits or Lp.fits():
        at = work / f"{f.name}.fit.npz"
        new = not at.exists()
        rec, _ = out[f.name] = keep(at, stamp, lambda: train(data, f))  # noqa: B023
        if new:
            log(f"{f.name}: best epoch {rec['best_epoch']} of {rec['last_epoch']}, {rec['seconds']} s")
    return out


def gate(recs):
    """True if test sentences may be scored: every planned fit is trained, and H1's six settled."""
    if set(recs) != {f.name for f in Lp.fits()}:
        raise ValueError("not every planned fit is there, or there is another one")
    return all(recs[f.name]["settled"] for f in Lp.fits() if f.arm in Lp.MAIN_ARMS)


def score_all(data, work, stamp, trained):
    """-> ({fit: main scores}, {fit: side scores}) of the settled fits, only behind the gate."""
    if not gate({n: rec for n, (rec, _) in trained.items()}):
        raise ValueError("a fit of H1 did not settle: no test sentence is scored")
    main, side = {}, {}
    for f in Lp.fits():
        rec, params = trained[f.name]
        if not rec["settled"]:
            continue
        a, b = (Path(work) / f"{f.name}.{n}.npz" for n in ("main", "side"))
        mark, made = Pl.sha([stamp, Pr.digest_arrays(params)]), []

        def one(i):
            made[:] = made or [score(data, f, params)]  # noqa: B023
            return {}, made[0][i]  # noqa: B023
        main[f.name] = check_scores(data, f, keep(a, mark, lambda: one(0))[1])
        side[f.name] = check_scores(data, f, keep(b, mark, lambda: one(1))[1], side=True)
    return main, side


# --- scores -------------------------------------------------------------------------


def seeds_of(arm):
    return [f.seed for f in Lp.fits() if f.arm == arm]


def scores(plan, arrays, arm, c, q, k, *, kind="sense", seeds=None):
    """{test key: (L,)}, the mean over the arm's seeds. Every planned test, and no other."""
    ts = plan.score[kind][c, q]
    Lp.guard({x.row.family for x in ts}, "side" if kind == "side" else "score")
    got = [Me.collect(ts, arrays[Lp.Fit(arm, s).name][f"{kind}|{c}|{q}|{k}"]) for s in seeds or seeds_of(arm)]
    for one in got:
        for x in ts:
            want = k != "admissible" or x.row.admissible is not None
            if not np.all(np.isfinite(one[x.key]) == want):
                raise ValueError(f"{arm} {kind} {c} {k}: a score is missing or was not planned")
    return {x.key: np.mean([one[x.key] for one in got], 0) for x in ts}


def cells_of(h1, plan, arrays, arm, k, seeds=None):
    """The scores of exactly H1's tests: {condition: {test key: (L,)}}"""
    out = {}
    for c, cell in h1["cells"].items():
        s = scores(plan, arrays, arm, c, AT[c], k, seeds=seeds)
        out[c] = {tuple(key): s[tuple(key)] for key, _, _ in cell}
    return out


def halves(h1, cells):
    """H1's own aggregation, layer by layer: {"intact", "partial"} -> (families, L)"""
    per = {}
    for c, cell in h1["cells"].items():
        m = Me.locked_family_scores(cell, cells[c], n_layers=h1["n_layers"])
        if sorted(m) != h1["families"]:
            raise ValueError("families differ from the locked list")
        per[c] = np.array([m[f] for f in h1["families"]])
    return {"intact": per["C1"], "partial": sum(w * per[c] for c, w in h1["weights"].items())}


def over(F, layers):
    return np.asarray(F)[:, list(layers)].mean(1)


def bound(d, draws):
    """mean and 95% interval of one number per family"""
    mean, lo, hi, _ = Me.paired_bootstrap(d, draws=draws)
    return {"mean": round(float(mean), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "families": len(d)}


def band(D, layers, draws):
    with np.errstate(invalid="ignore"):        # a layer where no family differs has a band of zero width
        b = Me.simultaneous_band(np.asarray(D)[:, list(layers)], draws=draws)
    return {"layers": list(layers), **{k: np.round(b[k], 5).tolist() for k in ("mean", "low", "high")}}


# --- H1 and the secondary tests -----------------------------------------------------


def primary(data, arrays, draws):
    """H1 by metrics.h1_decision alone, and beside it what describes it."""
    plan, h1 = data.plan, data.h1
    cells = {a: cells_of(h1, plan, arrays, a, "joint") for a in Lp.MAIN_ARMS}
    out = Me.h1_decision(h1, cells["mixed"], cells["intact"], locked=Lp.h1_sha(), draws=draws)
    for h in ("intact", "partial"):          # a bound that equals its limit but for rounding doesn't exceed it
        out[h]["holds"] = out[h]["holds"] and out[h]["ci95"][0] - out[h]["must_exceed"] > 1e-9
    out["supported"] = out["intact"]["holds"] and out["partial"]["holds"]
    out["reading"] = "supported" if out["supported"] else "not supported; this is no evidence that there is no smaller effect"
    out["beside_it"] = {"what": "descriptive. Nothing here decides H1"}
    for k in SHOWN:
        F = {a: halves(h1, cells_of(h1, plan, arrays, a, k)) for a in Lp.MAIN_ARMS}
        out["beside_it"][k] = {h: {"mixed": round(float(over(F["mixed"][h], Lp.LAYERS).mean()), 5),
                                   "intact": round(float(over(F["intact"][h], Lp.LAYERS).mean()), 5),
                                   "difference": bound(over(F["mixed"][h] - F["intact"][h], Lp.LAYERS), draws),
                                   "difference_by_layer": band(F["mixed"][h] - F["intact"][h], Lp.LAYERS, draws)}
                               for h in ("intact", "partial")}
    each = {}
    for s in Lp.SEEDS:
        F = {a: halves(h1, cells_of(h1, plan, arrays, a, "joint", [s])) for a in Lp.MAIN_ARMS}
        each[str(s)] = {h: round(float(over(F["mixed"][h] - F["intact"][h], Lp.LAYERS).mean()), 5) for h in F["mixed"]}
    out["beside_it"]["joint_difference_of_each_seed"] = each
    return out


def excess(plan, arrays, arm, seed, kind):
    """(families, L): the pair's mean log loss minus log 2, on one input for both senses."""
    s = scores(plan, arrays, arm, kind, None, "log_loss_sense", seeds=[seed])
    of = {}
    for x in plan.score["sense"][kind, None]:
        of.setdefault(x.row.family, []).append(s[x.key])
    pairs = np.array([of[f] for f in sorted(of)])
    if pairs.shape[1] != 2 or np.abs(np.exp(-pairs).sum(1) - 1).max() > 1e-6:
        raise ValueError("one input, two distributions")
    return pairs.mean(1) - math.log(2)


def raw_centroids(data):
    """No projection: each layer's state against one training centroid per sense, over the
    mixed arm's own masks, each with the weight that the mixture gives it on average.
    -> {condition: {test key: (L,)}} on H1's tests. It is told the word, as `sense` is."""
    plan, unit = data.plan, lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)
    cent = {}
    for r in data.rows:
        if r.sense is None:
            continue
        for c, ms in plan.banks[r.rid].items():
            on = [m for m in ms if m.sense_loss]
            if on:
                add = unit(data.store.get(on)).sum(1) * M.MIXTURE[c] / len(ms)
                cent[r.word, r.sense] = cent.get((r.word, r.sense), 0) + add
    out = {}
    for c, cell in data.h1["cells"].items():
        want = {tuple(k) for k, _, _ in cell}
        ts = [x for x in plan.score["sense"][c, AT[c]] if x.key in want]
        H = unit(data.store.get([x.mask for x in ts]))
        got = np.zeros((H.shape[0], len(ts)))
        for i, x in enumerate(ts):
            names = sorted(s for w, s in cent if w == x.row.word)
            C = np.round(np.stack([(unit(cent[x.row.word, s]) * H[:, i]).sum(1) for s in names]), Me.TIE_DECIMALS)
            top = C == C.max(0)
            got[:, i] = top[names.index(x.row.sense)] / top.sum(0)
        out[c] = Me.collect(ts, got)
    return out


def secondary(data, recs, arrays, draws):
    """One entry per hypothesis. A test whose fits did not all settle is not computed."""
    plan, h1, s0 = data.plan, data.h1, Lp.SEEDS[0]
    H = lambda arm, k, seeds=None: halves(h1, cells_of(h1, plan, arrays, arm, k, seeds))  # noqa: E731

    def h2():
        sense = H("mixed", "sense")["intact"]
        mean = sense.mean(0)
        late = bound(over(sense, range(7, 13)) - over(sense, range(1, 7)), draws)
        last = bool(mean[-1] < mean[:-1].max())
        return {"later_minus_earlier_layers": late, "by_layer": np.round(mean, 5).tolist(), "last_layer_is_not_the_best": last,
                "holds": late["ci95"][0] > 0 and last}

    def h3():
        word = H("mixed", "word")["intact"].mean(0)
        return {"by_layer": np.round(word, 5).tolist(), "lowest": round(float(word.min()), 5),
                "largest_fall": round(float(max(0.0, -np.diff(word).min())), 5),
                "holds": bool(word.min() >= Lp.WORD_FLOOR and np.diff(word).min() >= -Lp.WORD_DROP)}

    def h4():
        base, better = H("mixed", "joint", [s0]), {}
        for a in ("free_shared", "free_per_layer"):
            F = H(a, "joint")
            for h in base:
                b = band(F[h] - base[h], Lp.LAYERS, draws)
                better[f"{a}/{h}"] = dict(b, layers_clearly_better=sum(x > 0 for x in b["low"]))
        return {"free_minus_halfway": better, "holds": all(v["layers_clearly_better"] < 7 for v in better.values()),
                "params": {a: recs[Lp.Fit(a, s0).name]["params"] for a in ("mixed", "free_shared", "free_per_layer")}}

    def h5():
        past = {a: [v[2] >= 0 for v in recs[Lp.Fit(a, s0).name]["angle_alpha_past_anchor_deg"].values()]
                for a in ("rotation", "rotation_no_word_loss")}
        d = bound(over(H("rotation", "word")["intact"] - H("rotation_no_word_loss", "word")["intact"], Lp.LAYERS), draws)
        share = {a: round(sum(v) / len(v), 5) for a, v in past.items()}
        return {"share_of_entries_at_or_past_the_anchor": share, "entries": len(past["rotation"]), "word_identity_with_minus_without": d,
                "holds": share["rotation"] < 0.5 < share["rotation_no_word_loss"] and d["ci95"][0] > 0}

    def h7():
        out = {}
        for kind in ("differing", "C6"):
            E = {a: excess(plan, arrays, a, s0, kind) for a in ("uniform", "mixed")}
            out[kind] = {"uniform_minus_mixed": bound(over(E["uniform"] - E["mixed"], Lp.LAYERS), draws),
                         **{a: np.round(v.mean(0), 5).tolist() for a, v in E.items()}}
        return dict(out, holds=out["differing"]["uniform_minus_mixed"]["ci95"][1] < 0)

    def projection():
        raw, mine = halves(h1, raw_centroids(data)), H("mixed", "sense")
        dif = {h: bound(over(mine[h] - raw[h], Lp.LAYERS), draws) for h in raw}
        return {"projection_minus_raw_states": dif, "holds": all(v["ci95"][0] > 0 for v in dif.values()),
                "raw_states_by_layer": {h: np.round(v.mean(0), 5).tolist() for h, v in raw.items()},
                "projection_by_layer": {h: np.round(v.mean(0), 5).tolist() for h, v in mine.items()}}

    out = {"exploratory": Lp.RULES["secondary"]}
    for name, make, arms in (("H2", h2, ["mixed"]), ("H3", h3, ["mixed"]), ("H4", h4, ["mixed", "free_shared", "free_per_layer"]),
                             ("H5", h5, ["rotation", "rotation_no_word_loss"]), ("H7", h7, ["mixed", "uniform"]),
                             ("projection", projection, ["mixed"])):
        ok = all(recs[f.name]["settled"] for f in Lp.fits() if f.arm in arms)
        out[name] = make() if ok else {"holds": None, "why": "a fit did not settle, so this is not decided"}
    out["H6"] = {"holds": None, "why": Lp.RULES["H6"]}
    return out


# --- tables that describe -----------------------------------------------------------


def exact_halves(plan, arrays):
    """Sense given the word where the two sentences look the same: exactly one half in
    every family, in every fit. Refuse the run otherwise."""
    n = 0
    for f in [f for f in Lp.fits() if f.name in arrays]:
        for c in ("C1", "C2", "C6", "differing"):
            ts = plan.score["sense"][c, None]
            _, F = Pr.by_family(plan, scores(plan, arrays, f.arm, c, None, "sense", seeds=[f.seed]), ts)
            F = F[:, :1] if c in ("C1", "C2") else F
            if np.abs(F - 0.5).max() > 1e-12:
                raise ValueError(f"{f.name} {c}: not one half where the inputs are the same")
            n += F.size
    return n


def position_only(data):
    """What position, length and the mask pattern give, without any word."""
    plan, out = data.plan, {}
    size = {rid: sum(p) for rid, p in plan.pieces.items()}
    spot = {r.rid: sum(plan.pieces[r.rid][:r.target]) for r in plan.sense}
    feats = lambda ms: Me.shortcut_features([size[m.rid] for m in ms], [spot[m.rid] for m in ms], [m.hidden for m in ms])  # noqa: E731
    for c in M.CONDITIONS:
        ok = lambda m: c in ("C1", "C2", "C6") or m.clue_visible  # noqa: B023, E731
        tr = [m for r in data.rows if r.sense is not None for m in plan.banks[r.rid][c] if ok(m)]
        te = [x for x in plan.score["sense"][c, AT[c]] if ok(x.mask)]
        w, s = ([getattr(data.row[m.rid], k) for m in tr] for k in ("word", "sense"))
        b = Me.simple_baseline(feats(tr), w, s, feats([x.mask for x in te]), [x.row.word for x in te], [x.row.sense for x in te], steps=300)
        out[c] = round(float(Pr.by_family(plan, Me.collect(te, b[None]), te)[1].mean()), 5)
    return out


def tables(data, arrays, draws, mlm):
    plan, cells, words = data.plan, {}, {}
    for arm in [a for a in Lp.ARMS if all(Lp.Fit(a, s).name in arrays for s in seeds_of(a))]:
        for (c, q), ts in plan.score["sense"].items():
            for tag, only in ((("", lambda x: True),) if c in ("C1", "C2", "C6", "differing")
                              else (("clue left", lambda x: x.mask.clue_visible), ("no marked clue", lambda x: not x.mask.clue_visible))):
                if not any(map(only, ts)):
                    continue
                cell = {"tests": sum(map(only, ts))}
                for k in ("word", "sense", "joint", "log_loss_sense"):
                    fam, F = Pr.by_family(plan, scores(plan, arrays, arm, c, q, k), ts, only)
                    cell[k] = Pr.boot(F, draws)
                    if c == "C1" and k == "joint" and arm in Lp.MAIN_ARMS:
                        for i, f in enumerate(fam):
                            words.setdefault(f.split("/")[0], {}).setdefault(arm, []).append(F[i])
                cells[" ".join(x for x in (arm, c, "" if q is None else str(q), tag) if x)] = cell
    out = {"cells": cells, "whole_sentences_by_word": {w: {a: np.round(np.mean(v, 0), 4).tolist() for a, v in x.items()} for w, x in words.items()}}

    out["neighbour_words"] = {f"{a} {c}": Pr.boot(Pr.by_family(plan, scores(plan, arrays, a, c, q, "word", kind="near"), ts)[1], draws)
                              for a in Lp.MAIN_ARMS for (c, q), ts in plan.score["near"].items()}
    ts, others = plan.score["plain"]["C1", None], {}
    for a in Lp.MAIN_ARMS:
        exp, s = Pl.exposure(plan, Lp.Fit(a, Lp.SEEDS[0])), scores(plan, arrays, a, "C1", None, "word", kind="plain")
        cls = [Pl.word_class(x.row.word, exp) for x in ts]
        others[a] = {g: {"rows": cls.count(g), "word": np.round(np.mean([s[x.key] for x, y in zip(ts, cls) if y == g], 0), 4).tolist()}
                     for g in Pl.CLASSES if g in cls}
    out["other_words"] = others

    ts, on = plan.score["sense"]["C2", None], lambda x: x.row.admissible is not None
    hid = {"sentences": len(ts), "sentences_with_a_set": sum(map(on, ts))}
    for a in Lp.MAIN_ARMS:
        hid[a] = {"original_word": Pr.boot(Pr.by_family(plan, scores(plan, arrays, a, "C2", None, "word"), ts)[1], draws),
                  "any_admissible_word": Pr.boot(Pr.by_family(plan, scores(plan, arrays, a, "C2", None, "admissible"), ts, on)[1], draws)}
    if mlm is None:
        hid["bert_mlm"] = "not computed: these states are not BERT's"
    else:
        a, b = (Me.collect(ts, v[None]) for v in mlm)
        hid["bert_mlm"] = {"among": "the words of the dictionary", "original_word": Pr.boot(Pr.by_family(plan, a, ts)[1], draws),
                           "any_admissible_word": Pr.boot(Pr.by_family(plan, b, ts, on)[1], draws)}
    out["hidden_target"] = hid
    out["position_length_and_mask"] = position_only(data)
    return out


def report(data, recs, arrays, *, draws=10000, mlm=None):
    """The main file. Behind the gate only, and from complete scores. mlm: a function, so
    that BERT's own head isn't asked about a test sentence before that either."""
    if not gate(recs):
        raise ValueError("a fit of H1 did not settle: there is no score to report")
    if set(arrays) != {n for n, rec in recs.items() if rec["settled"]}:
        raise ValueError("scores are due for exactly the settled fits")
    for f in Lp.fits():
        if f.name in arrays:
            check_scores(data, f, arrays[f.name])
    out = {"exact_halves_checked": exact_halves(data.plan, arrays), "H1": dict(primary(data, arrays, draws), decided=True)}
    out["secondary"] = secondary(data, recs, arrays, draws)
    out["descriptive"] = tables(data, arrays, min(draws, 2000), None if mlm is None else mlm())
    return out


# --- the side look ------------------------------------------------------------------


def side_report(data, recs, main, side):
    """Counts only, for the awkward families and the main families of the same words. hits
    are per layer, 0 to 12, averaged over the three seeds, out of `tests`."""
    plan = data.plan
    if not gate(recs):
        raise ValueError("a fit of H1 did not settle: there is no score to report")
    for f in Lp.fits():
        if f.arm in Lp.MAIN_ARMS:
            check_scores(data, f, main[f.name])
            check_scores(data, f, side[f.name], side=True)
    flagged = json.loads(Lp.S.OUT.read_text())["awkward_sentences"]
    words = sorted({f.split("/")[0] for f in flagged})
    arrays = {"sense": main, "side": side}
    rows, total = [], {}
    for arm in Lp.MAIN_ARMS:
        for c, q in Lp.SIDE_CELLS:
            for kind in ("sense", "side"):
                ts = [x for x in plan.score[kind][c, q] if x.row.word in words]
                s = {k: scores(plan, arrays[kind], arm, c, q, k, kind=kind) for k in SHOWN}
                group = lambda x: "main" if kind == "sense" else "flagged" if x.row.sense in flagged[x.row.family] else "its partner"  # noqa: B023, E731
                clue = lambda x: "" if c in ("C1", "C2") else " clue left" if x.mask.clue_visible else " no marked clue"  # noqa: B023, E731
                cells = {}
                for x in ts:
                    cells.setdefault((x.row.word, group(x), c + clue(x)), []).append(x)
                for (w, g, at), xs in sorted(cells.items()):
                    hits = {k: np.sum([s[k][x.key] for x in xs], 0) for k in SHOWN}
                    rows.append({"arm": arm, "word": w, "group": g, "input": at, "tests": len(xs),
                                 "sentences": len({x.row.rid for x in xs}), "hits": {k: np.round(v, 3).tolist() for k, v in hits.items()}})
                    total.setdefault((arm, g, at), []).append((len(xs), hits))
    sums = [{"arm": a, "group": g, "input": at, "words": len(v), "tests": sum(n for n, _ in v),
             "hits": {k: np.round(sum(h[k] for _, h in v), 3).tolist() for k in SHOWN},
             "mean_share_with_every_word_equal": {k: np.round(np.mean([h[k] / n for n, h in v], 0), 4).tolist() for k in SHOWN}}
            for (a, g, at), v in sorted(total.items())]
    return {"what": Lp.RULES["side"], "words": words, "awkward_families": len(flagged),
            "main_families_of_these_words": sum(f.word in words for f in Lp.the_set()[0]), "by_word": rows, "summed": sums}


# --- the run ------------------------------------------------------------------------


def commit(play):
    """The commit that runs, refused for the real run unless the tree is clean."""
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True)  # noqa: E731
    at, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    if play:
        return None
    if at.returncode or dirty.returncode or dirty.stdout.strip():
        raise ValueError("the real run needs a clean checkout of one commit: put states, work and receipt outside it")
    return at.stdout.strip()


def facts(who, man, h1, dic, settings, tau=None, head=None, at=None):
    """Everything that a number of this run depends on, apart from the states."""
    return json.loads(json.dumps({
        "format": "layerwise_locked_receipt/1", "delta": Lp.DELTA, "commit": at, "model": who, "mlm_head_sha256": head,
        "set_sha256": Lp.SET_SHA, "plan_sha256": Lp.PLAN_SHA, "h1_file_sha256": Lp.H1_FILE_SHA, "h1_sha256": h1["sha256"],
        "manifest_sha256": man["sha256"],
        "dictionary": {"entries_sha256": Pl.sha([e.eid for e in dic.entries]), "entries": len(dic), "vectors_sha256": X.sha(dic.U),
                       "halfway_sha256": X.sha(dic.halfway), "temperature_rule": tau},
        "settings": settings, "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in CODE},
        "libraries": Pr.libraries()}))


def write_new(path, x):
    """Never over a report that is there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(x, sort_keys=True, allow_nan=False, indent=None if "by_word" in x else 1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT of 13 layers of states")
    ap.add_argument("--start", action="store_true", help="write the receipt and stop. No states may exist yet")
    ap.add_argument("--receipt", help="the receipt that --start wrote; a rehearsal keeps its own in the work folder")
    ap.add_argument("--states", help="where the exported states are kept; reused if already there")
    ap.add_argument("--work", help="one file per trained fit; two more per scored one, after the gate")
    ap.add_argument("--limit", type=int, help="fewer epochs, in a rehearsal only")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--shard", help="i/n: train every n-th fit from the i-th (0-based) and stop. It scores nothing")
    ap.add_argument("--out", help="the main report, a new file")
    ap.add_argument("--side-out", help="the side look, a new file")
    a = ap.parse_args(argv)
    play = a.made_up or a.tiny
    if a.made_up and a.tiny:
        ap.error("one rehearsal at a time")
    if not play and (not a.receipt or not a.states or a.limit):
        ap.error("the real run needs --receipt and --states, and no --limit")
    if not a.start and not (a.work and (a.shard or a.export_only or (a.out and a.side_out))):
        ap.error("needs --work, and --out with --side-out")
    for p in (a.out, a.side_out):
        if p and Path(p).exists():
            ap.error(f"{p} is there and is never written over")
    if a.out and a.side_out and Path(a.out).resolve() == Path(a.side_out).resolve():
        ap.error("the side look has a file of its own")
    say = lambda s: print(s, flush=True)  # noqa: E731
    at = Path(a.receipt or Path(a.work or ".") / "receipt.json")
    if a.start and (at.exists() or (a.states and Path(a.states).exists())):
        ap.error("the receipt comes first, once: a receipt or states are already there")
    if not a.start and not play and not at.exists():
        ap.error("no receipt: start the run with --start")
    if a.work:                                              # every command, in the order it was given
        Path(a.work).mkdir(parents=True, exist_ok=True)
        with open(Path(a.work) / "commands.txt", "a") as f:
            f.write(" ".join(["locked_run.py", *(sys.argv[1:] if argv is None else argv)]) + "\n")

    here = commit(play)
    settings = {"limit": Lp.LIMIT, "patience": Lp.PATIENCE, "lr": Lp.LR, "tau": Lp.TAU}
    if play:
        settings.update(limit=a.limit or 60, patience=15)
    tau = head = model = None
    if a.made_up:
        plan, man, h1 = Lp.locked()
        H, dic = Pr.made_up(plan, man, n_layers=Lp.N_LAYERS)
        who = {"model": "made-up states"}
    else:
        if a.tiny:
            model, tok = Pr.tiny(None, layers=Lp.N_LAYERS - 1)
            who = X.identity(model.base_model, tok, "tiny_random_bert", None)
        else:
            from transformers import AutoTokenizer
            pin = X.pinned()
            tok = AutoTokenizer.from_pretrained(pin["model"], revision=pin["revision"])
            model = Pr.from_checkpoint(pin["model"], pin["revision"])
            who = X.identity(model.base_model, tok, pin["model"], pin["revision"])
            wrong = [k for k in X.IDENTITY if who[k] != pin[k]]
            if wrong:
                raise ValueError(f"not the pinned model: {wrong}")
        plan, man, h1 = Lp.locked(tok)
        E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        dic = Pr.build_dictionary(plan, lambda w: E[tok.convert_tokens_to_ids(w)])
        tau = None if a.tiny else Pr.gate_tau(dic)
        head = Pl.sha({k: X.sha(v.detach().float().cpu().numpy()) for k, v in sorted(model.cls.state_dict().items())})
    now = facts(who, man, h1, dic, settings, tau, head, here)
    if a.start or (play and not at.exists()):
        try:
            Pr.write_receipt(at, now)
        except FileExistsError:
            if a.start:
                raise
    receipt = Pr.check_receipt(at, now)
    if a.start:
        say(f"receipt {receipt}, delta {Lp.DELTA}")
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
    data = Data(plan, man, h1, H, dic, lr=settings["lr"], limit=settings["limit"], patience=settings["patience"])
    stamp = Pl.sha([receipt, X.sha(H)])
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        train_all(data, a.work, stamp, fits=Lp.fits()[i::n], log=say)
        return 0
    trained = train_all(data, a.work, stamp, log=say)
    recs = {n: rec for n, (rec, _) in trained.items()}
    top = {"rehearsal": play, "receipt": now, "receipt_sha256": receipt, "H_sha256": X.sha(H), "rules": Lp.RULES, "fits": recs,
           "not_settled": [n for n in recs if not recs[n]["settled"]],
           "commands": (Path(a.work) / "commands.txt").read_text().splitlines(),
           "states": dict(same, layer0_max_relative_deviation=came.get("layer0_max_relative_deviation"))}
    apart = {"format": "layerwise_locked_side/1", "exploratory": True, "rehearsal": play, "receipt_sha256": receipt}
    if gate(recs):
        scores_, side = score_all(data, a.work, stamp, trained)
        mlm = None if model is None else lambda: Rp.bert_mlm(data, model, tok.convert_tokens_to_ids)  # noqa: E731
        top.update(report(data, recs, scores_, draws=1000 if play else 10000, mlm=mlm))
        apart.update(side_report(data, recs, scores_, side))
    else:
        if list(Path(a.work).glob("*.main.npz")) + list(Path(a.work).glob("*.side.npz")):
            raise ValueError("score files without a passed gate")
        top["H1"] = {"decided": False, "reading": Lp.RULES["H1 not decided"]}
        apart["reading"] = Lp.RULES["H1 not decided"]
    write_new(a.out, dict(top, format="layerwise_locked_run/1"))
    write_new(a.side_out, apart)
    say(json.dumps({k: top["H1"].get(k) for k in ("decided", "supported", "intact", "partial", "reading")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word-pair pilot, from BERT's frozen states to its report.

Every rule is in pair_plan.py and results/pair_plan_v1.json, pinned by digest. The run on
real states needs John's own yes. The order is: receipt, states, training, scores, report.
The receipt is written once, before any state, from a clean commit, and every later step
must find the same facts. Training reads no scored family, and no score is computed
before all 54 readouts are trained. A report that is there is never written over.

    python3 pair_run.py --made-up   --work DIR --out DIR/out.json     # known answers
    python3 pair_run.py --tiny      --work DIR --out DIR/out.json     # a random tiny BERT
    python3 pair_run.py --full-size --work DIR --states DIR/S.npy --out DIR/out.json --limit 10
                                    # random weights at BERT's real size, for time and memory

    python3 pair_run.py --start --receipt R.json --states S.npy
    python3 pair_run.py --receipt R.json --states S.npy --work DIR --out DIR/pair_pilot_v1.json

The real run is these two commands, in one process on the processor, within BOUNDS. It
downloads and installs nothing. If it stops, it leaves incomplete.json and no score that
wasn't there, and goes on only with --resume, which is John's to say.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pair_plan as P  # noqa: E402
import pair_pool as Q  # noqa: E402
import pair_set as S  # noqa: E402
import export_layers as X  # noqa: E402  (the pinned model and its identity)
import metrics as Me  # noqa: E402  (the bootstrap over families)
import pool_run as Pr  # noqa: E402  (receipts, libraries, the tiny BERT)

TASKS = ("partner", "role", "sense")
# Checked before the real run starts (load, free memory, free disk) and all through it (memory, time).
BOUNDS = {"threads": 4, "load": 2.0, "free_memory_gb": 8.0, "free_disk_gb": 4.0, "memory_gb": 6.0, "minutes": 180}


# --- the bounds ---------------------------------------------------------------------


class Stopped(RuntimeError):
    """A bound was reached, or someone stopped the run."""


class Guard:
    """Time and memory of the whole run, looked at after every batch and every epoch."""
    where = "before the start"

    def __init__(self, on=False, bounds=BOUNDS):
        self.t0, self.on, self.bounds = time.time(), on, bounds

    def used(self):
        now = next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmRSS")) / 1e6
        return {"minutes": round((time.time() - self.t0) / 60, 2), "memory_gb": round(now, 2),
                "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}

    def __call__(self, where=None):
        self.where = where or self.where
        if self.on:
            u = self.used()
            for k, v in (("minutes", u["minutes"]), ("memory_gb", u["peak_memory_gb"])):
                if v > self.bounds[k]:
                    raise Stopped(f"{k} {v} is over {self.bounds[k]}")


GUARD = Guard()


def before_start(folder, enforce):
    """What the machine has free. The real run doesn't start on a busy or full one."""
    folder = Path(folder).resolve()
    while not folder.exists():
        folder = folder.parent
    free = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 1e6
    got = {"load": os.getloadavg()[0], "free_memory_gb": round(free, 2), "free_disk_gb": round(shutil.disk_usage(folder).free / 1e9, 2)}
    bad = [k for k, v in got.items() if (v > BOUNDS[k] if k == "load" else v < BOUNDS[k])]
    if enforce and bad:
        raise Stopped(f"the machine isn't free enough: {', '.join(f'{k} {got[k]}, bound {BOUNDS[k]}' for k in bad)}")
    return got


# --- the states ---------------------------------------------------------------------


def states(model, seqs, at, *, batch=64):
    """-> (sentences, 5, layers, width) float32: the target's state and the four people's,
    after the embedding layer and after each encoder layer; and layer 0's largest deviation."""
    model.eval()
    out = None
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for a in range(0, len(order), batch):
        part = order[a:a + batch]
        width = max(len(seqs[i]) for i in part)
        ids, att = torch.zeros((len(part), width), dtype=torch.long), torch.zeros((len(part), width), dtype=torch.long)
        for j, i in enumerate(part):
            ids[j, :len(seqs[i])], att[j, :len(seqs[i])] = torch.tensor(seqs[i]), 1
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=att, token_type_ids=torch.zeros_like(ids),
                       output_hidden_states=True).hidden_states
        places = torch.tensor([at[i] for i in part])
        h = torch.stack([x[torch.arange(len(part))[:, None], places] for x in hs], 2).float().cpu().numpy()
        if out is None:
            out = np.empty((len(seqs), *h.shape[1:]), dtype=np.float32)
        out[part] = h
        GUARD("states")
    return out, X.one_layer0([(s, p) for s, ps in zip(seqs, at) for p in ps], out.reshape(-1, *out.shape[2:]))


def digest(H):
    return hashlib.sha256(memoryview(np.ascontiguousarray(H)).cast("B")).hexdigest()


def save_states(path, H, note):
    path = Path(path)
    np.save(path, H)
    write_new(f"{path}.json", dict(note, shape=list(H.shape), H_sha256=digest(H)))


def load_states(path, receipt):
    H, note = np.load(path, allow_pickle=False), json.loads(Path(f"{path}.json").read_text())
    if note["receipt_sha256"] != receipt or note["shape"] != list(H.shape) or note["H_sha256"] != digest(H):
        raise ValueError("these states belong to another run or were changed")
    return H, note


def check_states(H, seqs, at, width):
    """The states themselves, not only their digest: shape, type, finite, no zero state, and at
    layer 0 the very same numbers wherever the same WordPiece stands at the same place."""
    if H.shape != (len(seqs), 5, P.LAYERS, width) or H.dtype != np.float32:
        raise ValueError(f"states of shape {H.shape} and type {H.dtype}")
    for a in range(0, len(H), 512):
        X.check_states(H[a:a + 512])
    first = {}
    for i, (s, ps) in enumerate(zip(seqs, at)):
        for k, p in enumerate(ps):
            j = first.setdefault((s[p], p), (i, k))
            if not np.array_equal(H[i, k, 0], H[(*j, 0)]):
                raise ValueError("layer 0 differs for the same WordPiece at the same place")
    return {"states": 5 * len(H), "different at layer 0": len(first)}


# --- one readout for every layer at once --------------------------------------------


class Rows:
    """The sentences of one setting and some splits, with what each task asks of them."""

    def __init__(self, sents, H, setting, splits, words):
        at = [i for i, s in enumerate(sents) if s.setting == setting and s.split in splits]
        self.sents = [sents[i] for i in at]
        self.H = torch.from_numpy(np.ascontiguousarray(H[at])).permute(2, 0, 1, 3)       # layer, sentence, place, width
        n = len(at)
        self.right = torch.tensor([s.partner for s in self.sents])                       # sentence, asker -> place
        both = torch.tensor([[[y for y in range(4) if (y in s.doers) != (x in s.doers)] for x in range(4)] for s in self.sents])
        self.wrong = both.sum(-1) - self.right                                           # the other candidate
        self.n = torch.arange(n)[:, None]
        self.role = torch.tensor([[1.0 if x in s.doers else -1.0 for x in range(4)] for s in self.sents])
        self.word = torch.tensor([words.index(s.words[s.target]) for s in self.sents])
        self.sense = torch.tensor([1.0 if s.sense == tuple(Q.SENSES[s.words[s.target]])[0] else -1.0 for s in self.sents])


class Scale:
    """Mean and SD of every coordinate, layer by layer, from training sentences only."""

    def __init__(self, rows):
        if {s.split for s in rows.sents} != {"train"}:
            raise ValueError("the scale comes from training families only")
        self.stats = {}
        for what, h in (("people", rows.H[:, :, 1:].flatten(1, 2)), ("target", rows.H[:, :, 0])):
            sd = h.std(1, keepdim=True, correction=0)
            self.stats[what] = h.mean(1, keepdim=True), sd.clamp_min(1e-6 * sd.mean(-1, keepdim=True) + 1e-12)

    def people(self, rows):
        m, sd = self.stats["people"]
        return (rows.H[:, :, 1:].flatten(1, 2) - m) / sd                                 # layer, sentence x 4, width

    def target(self, rows):
        m, sd = self.stats["target"]
        return (rows.H[:, :, 0] - m) / sd


def prepare(arm, rows, scale):
    """The inputs of one arm: ask and cand for the partner, one matrix for role and sense."""
    if arm.task == "sense":
        return (scale.target(rows),)
    h = scale.people(rows)
    if arm.task == "role":
        return (h,)
    zero = h[:1].expand(len(h), -1, -1)
    return h if arm.ask else zero, h if arm.cand else zero


def start(arm, layers, width, n_words, seed):
    """Small random weights. Every task's projections hold 64 x width numbers (128 x at rank 64 per side)."""
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape, d: (0.3 * d ** -0.5 * torch.randn(1, *shape, generator=g)).repeat(layers, *[1] * len(shape))  # noqa: E731
    if arm.task == "partner":
        return {"ask": draw(width, arm.rank, d=width), "cand": draw(width, arm.rank, d=width)}
    k = n_words if arm.task == "sense" else 1
    return {"read": draw(width, arm.rank, d=width), "way": draw(k, arm.rank, d=1), "bias": torch.zeros(layers, k)}


def margins(arm, prm, x, rows):
    """-> (layer, questions): above 0 is the right answer, exactly 0 is a tie."""
    L = len(x[0])
    if arm.task == "partner":
        a, c = (torch.bmm(h, prm[k]).view(L, -1, 4, arm.rank) for h, k in zip(x, ("ask", "cand")))
        return (a * (c[:, rows.n, rows.right] - c[:, rows.n, rows.wrong])).sum(-1).flatten(1)
    z = torch.bmm(x[0], prm["read"])
    if arm.task == "role":
        return ((z * prm["way"]).sum(-1) + prm["bias"]) * rows.role.flatten()
    return ((z * prm["way"][:, rows.word]).sum(-1) + prm["bias"][:, rows.word]) * rows.sense


def fit(arm, seed, train, select, scale, n_words, *, lr=P.LR, limit=P.LIMIT, patience=P.PATIENCE):
    """-> (record, {"own": parameters at each layer's own epoch, "one": at one epoch for all})."""
    t0 = time.time()
    if {s.split for s in train.sents} != {"train"} or {s.split for s in select.sents} != {"select"}:
        raise ValueError("a readout is fitted on training families and stopped on selecting ones, on no other")
    x, v = prepare(arm, train, scale), prepare(arm, select, scale)
    L, width = len(x[0]), x[0].shape[-1]
    prm = {k: w.requires_grad_() for k, w in start(arm, L, width, n_words, seed).items()}
    opt = torch.optim.Adam(list(prm.values()), lr=lr)
    own = {k: w.detach().clone() for k, w in prm.items()}
    one = {k: w.detach().clone() for k, w in prm.items()}
    low, epoch, low_all, epoch_all = torch.full((L,), float("inf")), torch.zeros(L, dtype=torch.long), float("inf"), 0
    for t in range(1, limit + 1):
        opt.zero_grad()
        softplus(-margins(arm, prm, x, train)).mean(1).sum().backward()                  # each layer weighs the same
        opt.step()
        with torch.no_grad():
            loss = softplus(-margins(arm, prm, v, select)).mean(1)
            if not torch.isfinite(loss).all():
                raise ValueError("a selection loss is not finite")
            better = (loss < low - P.BETTER) & (t - epoch <= patience)                              # a layer that stopped stays stopped
            low[better], epoch[better] = loss[better], t
            for k, w in prm.items():
                own[k][better] = w[better]
            if float(loss.mean()) < low_all:
                low_all, epoch_all = float(loss.mean()), t
                one = {k: w.detach().clone() for k, w in prm.items()}
            if (t - epoch >= patience).all():
                break
        GUARD()
    return {"epochs": epoch.tolist(), "last_epoch": t, "one_epoch": epoch_all, "settled": (t - epoch >= patience).tolist(),
            "selection_loss": [round(float(q), 5) for q in low], "seconds": round(time.time() - t0, 1)}, {"own": own, "one": one}


def temperature(m):
    """The factor on one layer's margins with the lowest log loss, per layer, by halving the slope's sign."""
    lo, hi = torch.full((len(m),), -8.0, dtype=torch.float64), torch.full((len(m),), 8.0, dtype=torch.float64)
    m = m.double()
    for _ in range(60):
        mid = (lo + hi) / 2
        down = (m * torch.sigmoid(-m * mid.exp()[:, None])).mean(1) > 0                  # a larger factor still helps
        lo, hi = torch.where(down, mid, lo), torch.where(down, hi, mid)
    return ((lo + hi) / 2).exp()


def credit(m):
    return (m > 0).double() + 0.5 * (m == 0).double()


# --- training and scoring, one file each --------------------------------------------


class Data:
    def __init__(self, sents, H, settings):
        if len(sents) != len(H) or not {s.split for s in sents} <= set(Q.SPLITS):
            raise ValueError("states and sentences don't match")
        self.sents, self.H, self.settings = sents, H, settings
        self.words = sorted({s.words[s.target] for s in sents if s.split == "train"})
        self.made = {}

    def rows(self, setting, split):
        if (setting, split) not in self.made:
            self.made = {k: v for k, v in self.made.items() if k[0] == setting}           # one setting in memory
            self.made[setting, split] = Rows(self.sents, self.H, setting, (split,), self.words)
        return self.made[setting, split]

    def scale(self, setting):
        if (setting, "scale") not in self.made:
            train = self.rows(setting, "train")
            self.made[setting, "scale"] = Scale(train)
        return self.made[setting, "scale"]


def keep(at, stamp, make):
    """The file's content, made first if it is not there, under the digest of all it depends on."""
    if not at.exists():
        rec, arrays = make()
        tmp = at.with_name(at.stem + ".part.npz")
        np.savez(tmp, meta=np.array(json.dumps({"stamp": stamp, "record": rec, "arrays": Pr.digest_arrays(arrays)})), **arrays)
        tmp.rename(at)
    with np.load(at, allow_pickle=False) as z:
        meta, arrays = json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}
    if meta["stamp"] != stamp or meta["arrays"] != Pr.digest_arrays(arrays):
        raise ValueError(f"{at} belongs to another run or was changed")
    return meta["record"], arrays


def file_of(work, name, kind):
    return Path(work) / f"{name.replace(', ', '-').replace(' ', '_')}.{kind}.npz"


def train_all(data, work, stamp, *, fits=None, log=print):
    out = {}
    for name, a, setting, seed in fits or P.fits():
        GUARD(name)

        def make():
            if (Path(work) / "roster.json").exists():
                raise ValueError(f"{name}: no readout is trained after the roster is fixed")
            rec, prm = fit(P.ARMS[a], seed, data.rows(setting, "train"), data.rows(setting, "select"), data.scale(setting),
                           len(data.words), **data.settings)
            log(f"{name}: epochs {min(rec['epochs'])} to {max(rec['epochs'])}, {rec['seconds']} s")
            return rec, {f"{which}|{k}": w.numpy() for which, ws in prm.items() for k, w in ws.items()}
        out[name] = keep(file_of(work, name, "fit"), stamp, make)
    return out


def fix_roster(work, stamp, trained):
    """Every trained readout by digest, written once before any score. After it nothing is trained."""
    if set(trained) != {f[0] for f in P.fits()}:
        raise ValueError("not every planned readout is trained: no scored family is read")
    at, now = Path(work) / "roster.json", {"stamp": stamp, "fits": {n: Pr.digest_arrays(w) for n, (_, w) in trained.items()}}
    if not at.exists():
        if list(Path(work).glob("*.score.npz")):
            raise ValueError("there are scores without a roster")
        write_new(at, now)
    if json.loads(at.read_text()) != now:
        raise ValueError("a trained readout is not the one in the roster")
    return P.sha(now)


def score_all(data, work, stamp, trained):
    """{fit: {"own", "one", "loss"}: (layer, scored sentence)}, a mean over a sentence's questions."""
    fix_roster(work, stamp, trained)
    out = {}
    for name, a, setting, _ in P.fits():
        GUARD(f"scores of {name}")
        arm, arrays = P.ARMS[a], trained[name][1]

        def make():
            got, sel, rows, scale = {}, data.rows(setting, "select"), data.rows(setting, "score"), data.scale(setting)
            x = prepare(arm, rows, scale)
            for which in ("own", "one"):
                prm = {k.split("|")[1]: torch.from_numpy(w) for k, w in arrays.items() if k.startswith(which)}
                m = margins(arm, prm, x, rows)
                by = lambda q: q.view(len(q), len(rows.sents), -1).mean(-1).numpy()  # noqa: E731
                got[which] = by(credit(m))
                if which == "own":
                    T = temperature(margins(arm, prm, prepare(arm, sel, scale), sel))
                    got["loss"] = by(softplus(-m.double() * T[:, None]))
            return {}, got
        out[name] = keep(file_of(work, name, "score"), P.sha([stamp, Pr.digest_arrays(arrays)]), make)[1]
        if any(v.shape != (data.H.shape[2], len(data.rows(setting, "score").sents)) or not np.isfinite(v).all() for v in out[name].values()):
            raise ValueError(f"{name}: a score is missing")
    return out


# --- baselines that train nothing on BERT's states, or no projection ------------------


def raw(data, setting):
    """{task: (layer, scored sentence)} without a trained projection: the candidate whose state
    points more nearly the asker's way, and the nearer class mean for role and sense."""
    train, rows, scale = data.rows(setting, "train"), data.rows(setting, "score"), data.scale(setting)
    h, unit = scale.people(rows), lambda z: z / z.norm(dim=-1, keepdim=True)
    u = unit(h).view(len(h), -1, 4, h.shape[-1])
    m = (u * (u[:, rows.n, rows.right] - u[:, rows.n, rows.wrong])).sum(-1)
    out = {"partner": credit(m).mean(-1).numpy()}
    def nearer(z, zt, mine):                                                              # noqa: E301
        plus, minus = (zt[:, mine == s].mean(1, keepdim=True) for s in (1.0, -1.0))
        return ((z - minus) ** 2).sum(-1) - ((z - plus) ** 2).sum(-1)
    m = nearer(h, scale.people(train), train.role.flatten()) * rows.role.flatten()
    out["role"] = credit(m).view(len(h), -1, 4).mean(-1).numpy()
    z, zt, got = scale.target(rows), scale.target(train), np.empty((len(h), len(rows.sents)))
    for w in set(rows.word.tolist()):
        i, j = rows.word == w, train.word == w
        got[:, i.numpy()] = credit(nearer(z[:, i], zt[:, j], train.sense[j]) * rows.sense[i]).numpy()
    out["sense"] = got
    return out


def tail(s):
    """The sentence after its opening clause, with people, verb and adverb as kinds of word."""
    a = min(s.at) - 1                                                                     # its first "the"
    kinds = {**{w: "V" for w in Q.VERBS}, **{x[1]: "A" for x in Q.VERBS.values()}}
    return [("P" if i in s.at else kinds.get(w, w)) for i, w in enumerate(s.words) if i >= a], [i - a for i in s.at]


def pair_features(s, x, y):
    """What the surface says about the pair (asker x, candidate y): their places, the words and
    marks between them in order, and the whole order of the sentence's small words."""
    words, at = tail(s)
    lo, hi = sorted((at[x], at[y]))
    way = "forward" if at[x] < at[y] else "back"
    between = words[lo + 1:hi]
    grams = lambda ws: [" ".join(ws[i:i + n]) for n in (1, 2, 3) for i in range(len(ws) - n + 1)]  # noqa: E731
    yield from (f"between {way} {g}" for g in {*grams(between), " ".join(between)})
    yield f"places {x} {y}"
    yield f"people between {way} {between.count('P')}"
    yield from (f"places {x} {y} with {g}" for g in {*grams(words), " ".join(words)})


def surface(steps=2000, lr=0.05, l2=1e-3):
    """{frame: share right} of a readout that never sees BERT, a name or the opening clause. It is
    trained on the known frames alone and the same for every family, since only names differ."""
    f = S.families()[0]
    one = {fr: Q.sentence(f, f.clues[0][0], "near", fr, 0) for fr in Q.FRAMES}
    asks = {fr: [(list(pair_features(s, x, c[k])), list(pair_features(s, x, c[1 - k]))) for x, c, k in Q.queries(s)]
            for fr, s in one.items()}
    names = {n: i for i, n in enumerate(sorted({g for fr in Q.KNOWN for r, w in asks[fr] for g in (*r, *w)}))}

    def matrix(fr):
        A = np.zeros((len(asks[fr]), len(names)))
        for i, (r, w) in enumerate(asks[fr]):
            for g, d in [(g, 1) for g in r] + [(g, -1) for g in w]:
                if g in names:                                                            # a new feature has no weight
                    A[i, names[g]] += d
        return A
    A, w = np.concatenate([matrix(fr) for fr in Q.KNOWN]), np.zeros(len(names))
    for _ in range(steps):
        w += lr * (A.T @ (1 / (1 + np.exp(A @ w))) / len(A) - l2 * w)
    return {fr: float(np.mean([0.5 if abs(m) < 1e-9 else m > 0 for m in matrix(fr) @ w])) for fr in Q.FRAMES}


def role_by_place():
    """{frame: share right} when a person's role is read from places alone: the most frequent role in
    training at the person's own place, and at that place given all four. One half where that was never seen."""
    f = S.families()[0]
    tails = {fr: Q.sentence(f, f.clues[0][0], "near", fr, 0) for fr in Q.FRAMES}
    out = {}
    for what, key in (("own place", lambda at, x: at[x]), ("all four places", lambda at, x: (x, *at))):
        seen = defaultdict(Counter)
        for fr in Q.KNOWN:
            at = tail(tails[fr])[1]
            for x in range(4):
                seen[key(at, x)][x in tails[fr].doers] += 1

        def right(s):
            at, got = tail(s)[1], []                                                       # noqa: B023
            for x in range(4):
                c = seen[key(at, x)]                                                       # noqa: B023
                got.append(0.5 if c[True] == c[False] else float((c[True] > c[False]) == (x in s.doers)))
            return float(np.mean(got))
        out[what] = {fr: right(s) for fr, s in tails.items()}
    return out


# --- the report ---------------------------------------------------------------------


def by_family(sents, v, frames):
    """(layer, sentence) -> (families, layer): sentences within a frame first, then frames alike."""
    fams = sorted({s.family for s in sents})
    return np.array([np.mean([v[:, [i for i, s in enumerate(sents) if (s.family, s.frame) == (f, fr)]].mean(1) for fr in frames], 0)
                     for f in fams])


def number(d, draws):
    """One number per family -> its mean, SD and 95% bootstrap interval over families."""
    mean, lo, hi, _ = Me.paired_bootstrap(d, draws=draws)
    return {"mean": round(float(mean), 5), "sd": round(float(np.std(d, ddof=1)), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def halves(F):
    return F[:, list(P.EARLY)].mean(1), F[:, list(P.LATE)].mean(1)


def curve(F, draws):
    with np.errstate(invalid="ignore"):                                                   # a layer where no family differs
        b = Me.simultaneous_band(F, draws=draws)
    return {k: np.round(b[k], 5).tolist() for k in ("mean", "low", "high")}


def check_layer0(F, what):
    if np.abs(F[:, 0] - 0.5).max() > 1e-12:
        raise ValueError(f"layer 0 is not exactly one half: {what}")


def report(data, scores, draws):
    out = {"by setting": {}}
    fam = {}                                      # (arm, setting, which, part) -> (families, layer), seeds averaged
    rows = {t: data.rows(t, "score").sents for t in Q.SETTINGS}
    each = {}
    for name, a, t, seed in P.fits():
        for which, v in scores[name].items():
            for part, frames in P.PARTS.items():
                F = by_family(rows[t], v, frames)
                if P.ARMS[a].task in ("partner", "sense") and which != "loss":
                    check_layer0(F, f"{name}, {part}")
                each[a, t, which, part, seed] = F
    for a in P.ARMS:
        for t in Q.SETTINGS:
            for which in ("own", "one", "loss"):
                for part in P.PARTS:
                    fam[a, t, which, part] = np.mean([each[a, t, which, part, s] for s in P.SEEDS], 0)

    def gains(t, which, part, partner="partner", seed=None):
        got = {}
        for task, a in (("partner", partner), ("sense", "sense")):
            F = fam[a, t, which, part] if seed is None else each[a, t, which, part, seed]
            early, late = halves(F)
            got[task] = (early - late if which == "loss" else late - early), early, late
        return got

    def both(t, which, part, partner="partner"):
        g = gains(t, which, part, partner)
        return {**{task: {"early": round(float(e.mean()), 5), "late": round(float(l.mean()), 5), "gain": number(d, draws)}
                   for task, (d, e, l) in g.items()}, "partner gain minus sense gain": number(g["partner"][0] - g["sense"][0], draws)}
    early = {}
    for t in Q.SETTINGS:
        g = both(t, "own", P.PRIMARY)
        early[t] = g["partner"]["early"], g["sense"]["early"]
        n = len(fam["partner", t, "own", P.PRIMARY])
        out["by setting"][t] = {
            "families": n, "new wording": g, **{p: both(t, "own", p) for p in P.PARTS if p != P.PRIMARY},
            "size": {"part 1": P.families_needed(g["partner"]["gain"]["sd"], n),
                     "part 2": P.families_needed(g["partner gain minus sense gain"]["sd"], n)},
            "accuracy by layer": {a: {p: curve(fam[a, t, "own", p], draws) for p in P.PARTS} for a in P.ARMS},
            "accuracy by layer and frame": {a: {fr: np.round(np.mean([by_family(rows[t], scores[f"{a}, {t}, seed {s}"]["own"], (fr,)).mean(0)
                                                                      for s in P.SEEDS], 0), 5).tolist() for fr in Q.FRAMES}
                                            for a in TASKS},
            "sensitivity": {"rank 64": both(t, "own", P.PRIMARY, "partner rank 64"), "one epoch for all layers": both(t, "one", P.PRIMARY),
                            "log loss saved": both(t, "loss", P.PRIMARY),
                            "each seed": {str(s): {k: round(float(v[0].mean()), 5) for k, v in gains(t, "own", P.PRIMARY, seed=s).items()}
                                          for s in P.SEEDS}},
            "the second word adds": {a: number(np.subtract(*(halves(fam[k, t, "own", P.PRIMARY])[1] for k in ("partner", a))), draws)
                                     for a in P.ARMS if a.startswith("only")},
            "without a projection": {k: {p: np.round(by_family(rows[t], v, fs).mean(0), 5).tolist() for p, fs in P.PARTS.items()}
                                     for k, v in raw(data, t).items()}}
    pick = P.pick_setting(early)
    size = out["by setting"][pick["setting"]]["size"]
    need = max(size[k]["families"] for k in (size if pick["part 2"] == "confirmatory" else ("part 1",)))
    return {"decision": {**pick, "early accuracy": {t: dict(zip(("partner", "sense"), v)) for t, v in early.items()},
                         "families for the real test": need, "goes to John": need > P.ASK_JOHN,
                         "note": "P1 is not decided here. The gains below describe a pilot"},
            "surface only, partner": surface(), "places only, role": role_by_place(), **out}


# --- made-up states -----------------------------------------------------------------


def made_up(sents, layers=P.LAYERS, width=96, noise=0.6):
    """States with known answers. A person's state holds its name and place at every layer. From
    layer 1 it holds its role, and more with every layer a mark that it shares with its partner
    in this one sentence, and that no single word reveals. The target holds its sense, equally
    from layer 1 on, turned a little for each word. They say nothing about BERT."""
    fixed = lambda *k: np.random.default_rng(int(P.sha(k)[:12], 16))  # noqa: E731
    base = np.linalg.qr(np.random.default_rng(7).normal(size=(width, width)))[0]
    name, place, mark, role, sense, own = base[:24], base[24:32], base[32:48], base[48], base[49:51], base[51:75]
    link, H = np.linspace(0, 1, layers), np.empty((len(sents), 5, layers, width), dtype=np.float32)
    code, at = {}, P.inputs(sents)[1]                                                     # places in WordPieces, as BERT has them

    def of(kind, k, basis):
        if (kind, k) not in code:
            code[kind, k] = fixed(kind, k).normal(size=len(basis)) @ basis
        return code[kind, k]
    for i, s in enumerate(sents):
        g = fixed("noise", s.id)
        marks = g.normal(size=(2, len(mark))) @ mark
        spots = [s.target, *s.at]
        still = np.array([of("name", s.words[p], name) + of("place", q, place) for p, q in zip(spots, at[i])])
        eps = noise * g.normal(size=(5, layers, width))
        eps[:, 0] = 0
        moving = np.zeros((5, layers, width))
        for x in range(4):
            event = 0 if x in (0, s.partner[0]) else 1
            moving[1 + x] = link[:, None] * marks[event]
            moving[1 + x, 1:] += role * (1 if x in s.doers else -1)
        word = s.words[s.target]
        sign = 1 if s.sense == tuple(Q.SENSES[word])[0] else -1
        moving[0, 1:] = sign * (sense[0] + 0.3 * of("turn", word, own) / np.sqrt(len(own)))
        H[i] = still[:, None] + moving + eps
    return H


# --- the run ------------------------------------------------------------------------


def commit(play):
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True)  # noqa: E731
    at, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    if play:
        return None
    if at.returncode or dirty.returncode or dirty.stdout.strip():
        raise ValueError("the real run needs a clean checkout of one commit: put states, work and receipt outside it")
    return at.stdout.strip()


def code():
    """The digest of every module of this repository that is loaded."""
    root = HERE.parent
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if Path(getattr(m, "__file__", None) or ".").is_file()} | {Path(__file__).resolve()}
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files) if root in f.parents}


def facts(who, plan, settings, at):
    return json.loads(json.dumps({
        "format": "word_pair_pilot_receipt/1", "commit": at, "model": who, "plan_sha256": P.PLAN_SHA, "set_sha256": plan["set_sha256"],
        "inputs_sha256": plan["inputs_sha256"], "settings": settings, "threads": torch.get_num_threads(), "bounds": BOUNDS, "code_sha256": code(),
        "libraries": Pr.libraries()}))


def write_new(path, x):
    """Never over a file that is there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(x, sort_keys=True, allow_nan=False, indent=1) + "\n")


def real_model():
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"                  # only what is on this machine
    from transformers import AutoTokenizer
    pin = X.pinned()
    tok = AutoTokenizer.from_pretrained(pin["model"], revision=pin["revision"])
    model = Pr.from_checkpoint(pin["model"], pin["revision"]).base_model
    who = X.identity(model, tok, pin["model"], pin["revision"])
    wrong = [k for k in X.IDENTITY if who[k] != pin[k]]
    if wrong:
        raise ValueError(f"not the pinned model: {wrong}")
    return model, tok, who


def random_model(full):
    """Random weights: a tiny BERT, or one of BERT's real size, which tells time and memory and nothing else."""
    if not full:
        model, tok = Pr.tiny(None, layers=P.LAYERS - 1)
        model = model.base_model
    else:
        from transformers import BertConfig, BertModel
        _, tok = Pr.tiny(None, layers=1)
        torch.manual_seed(0)
        model = BertModel(BertConfig(vocab_size=len(tok))).eval()
    return model, tok, X.identity(model, tok, "random_bert", None)


def run(a, play, say):
    here, plan, sents = commit(play), P.check(), P.sentences()
    settings = {"lr": P.LR, "limit": P.LIMIT, "patience": P.PATIENCE}
    if play:
        settings["limit"] = a.limit or P.LIMIT
    receipt_at = Path(a.receipt or Path(a.work) / "receipt.json")
    machine = before_start(a.states or a.work, not play) if not a.start else None
    GUARD("the model")
    model, tok, who = (None, None, {"model": "made-up states"}) if a.made_up else random_model(a.full_size) if play else real_model()
    seqs, at = P.inputs(sents, None if tok is None else lambda text: tok(text, add_special_tokens=False)["input_ids"])
    now = facts(who, plan, settings, here)
    if a.start or (play and not receipt_at.exists()):
        Pr.write_receipt(receipt_at, now)
    receipt = Pr.check_receipt(receipt_at, now)
    if a.start:
        say(f"receipt {receipt}")
        return
    if not (a.states and Path(a.states).exists()):
        H, worst = (made_up(sents), 0.0) if a.made_up else states(model, seqs, at)
        came = {"receipt_sha256": receipt, "layer0_max_relative_deviation": worst}
        if a.states:
            save_states(a.states, H, came)
            del H
    del model
    if a.states:
        H, came = load_states(a.states, receipt)
    looked = check_states(H, seqs, at, who.get("hidden", H.shape[-1]))
    say(f"{len(sents)} sentences, states {H.shape}, {GUARD.used()}")
    data, h_sha = Data(sents, H, settings), digest(H)
    stamp = P.sha([receipt, h_sha])
    trained = train_all(data, a.work, stamp, log=say)
    scores = score_all(data, a.work, stamp, trained)
    recs = {n: r for n, (r, _) in trained.items()}
    GUARD("the report")
    got = report(data, scores, 1000 if play else 10000)
    write_new(a.out, {"format": "word_pair_pilot/1", "rehearsal": play, "rules": P.RULES, "receipt": now, "receipt_sha256": receipt,
                      "roster_sha256": fix_roster(a.work, stamp, trained), "H_sha256": h_sha, "machine": machine, "used": GUARD.used(),
                      "states": dict(looked, layer0_max_relative_deviation=came["layer0_max_relative_deviation"]), "fits": recs,
                      "layers that did not settle": {n: [k for k, ok in enumerate(r["settled"]) if not ok] for n, r in recs.items() if not all(r["settled"])},
                      "commands": (Path(a.work) / "commands.txt").read_text().splitlines(), **got})
    say(json.dumps({**got["decision"], "used": GUARD.used()}, indent=1))


def main(argv=None):
    global GUARD
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT of 13 layers of states")
    ap.add_argument("--full-size", action="store_true", help="rehearse with random weights at BERT's real size")
    ap.add_argument("--start", action="store_true", help="write the receipt and stop. No states may exist yet")
    ap.add_argument("--receipt", help="the receipt that --start wrote; a rehearsal keeps its own in the work folder")
    ap.add_argument("--states", help="where the exported states are kept, an .npy file")
    ap.add_argument("--work", help="a new folder: one file per trained readout, the roster, one file per scored one")
    ap.add_argument("--limit", type=int, help="fewer epochs, in a rehearsal only")
    ap.add_argument("--resume", action="store_true", help="go on in a work folder that is there. For the real run only on John's word")
    ap.add_argument("--out", help="the report, a new file")
    a = ap.parse_args(argv)
    play = a.made_up or a.tiny or a.full_size
    if a.made_up + a.tiny + a.full_size > 1 or (play and a.start):
        ap.error("one rehearsal at a time, and none needs --start")
    if not play and (not a.receipt or not a.states or a.limit):
        ap.error("the real run needs --receipt and --states, and no --limit")
    if a.states and not a.states.endswith(".npy"):
        ap.error("--states is an .npy file")
    if not a.start and not (a.work and a.out):
        ap.error("needs --work and --out")
    if a.start and (Path(a.receipt).exists() or Path(a.states).exists()):
        ap.error("the receipt comes first, once: a receipt or states are already there")
    if not a.start:
        if Path(a.out).exists():
            ap.error(f"{a.out} is there and is never written over")
        if not play and not Path(a.receipt).exists():
            ap.error("no receipt: start the run with --start")
        if not a.resume and (Path(a.work).exists() and any(Path(a.work).iterdir()) or a.states and Path(a.states).exists()):
            ap.error("the work folder and the states file must be new")
        Path(a.work).mkdir(parents=True, exist_ok=True)
        with open(Path(a.work) / "commands.txt", "a") as f:
            f.write(" ".join(["pair_run.py", *(sys.argv[1:] if argv is None else argv)]) + "\n")
    torch.set_num_threads(BOUNDS["threads"])
    GUARD = Guard(on=not play)

    def stop(*_):
        raise Stopped("the run was told to stop")
    if not play:
        signal.signal(signal.SIGTERM, stop)
    try:
        run(a, play, lambda s: print(s, flush=True))
    except BaseException as e:
        if a.work and not a.start:
            left = Path(a.work)
            at = next(p for p in (left / f"incomplete{n or ''}.json" for n in range(1000)) if not p.exists())
            write_new(at, {"format": "word_pair_pilot_incomplete/1", "why": f"{type(e).__name__}: {e}", "where": GUARD.where, "used": GUARD.used(),
                           "bounds": BOUNDS, "trained": sorted(p.name for p in left.glob("*.fit.npz")),
                           "roster": (left / "roster.json").exists(), "scored": sorted(p.name for p in left.glob("*.score.npz"))})
        if isinstance(e, Stopped):
            print(f"stopped: {e}", file=sys.stderr, flush=True)
            return 3
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

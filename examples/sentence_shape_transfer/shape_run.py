# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer test, from BERT's frozen states to its report, in two stages.

Every rule is in shape_plan.py and results/shape_plan_v1.json, pinned by digest. Each stage on the real
BERT needs John's own yes and its own open gate in shape_gate.json.

develop  BERT reads the training, selecting and development sentences. The 12 readouts are trained and
         listed by digest with the surface-only controls, then the two development kinds are scored. It
         decides nothing.
held     Once. BERT reads the held-out sentences and their copies with one name hidden. Nothing is
         trained: the readouts are those of the development run, by the digests in its committed report.

    python3 shape_run.py develop --made-up --work D1 --out D1/out.json               # known answers
    python3 shape_run.py held --made-up --work D2 --out D2/out.json --from D1 --developed D1/out.json
    ... --tiny, or --full-size --limit 10, in place of --made-up: a random BERT

    python3 shape_run.py develop --real
    python3 shape_run.py held --real

A real run takes no paths. Everything it writes is in REAL/<stage>: the receipt, a note that BERT has begun to
read, the states, the work folder and the report. Once that note is there, the stage is used up and can't start
again by itself. Going on after a stop is --resume, and only when shape_gate.json names that very stop, so an
approval is good for one more attempt.
The held stage rests on results/shape_development_v1.json as committed here, whose digest the gate names.
A rehearsal never tries a surface-only control on a held-out shape. If a run stops, it leaves incomplete.json
and no report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import softplus

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import interval as I  # noqa: E402
import shape_plan as P  # noqa: E402
import shape_pool as S  # noqa: E402
import pair_chunks as C  # noqa: E402  (the readouts, a few hundred sentences at a time)
import pair_run as R  # noqa: E402  (bounds, receipts, files and the frozen model, as in the pilot)
import shape_surface as F  # noqa: E402

BOUNDS = {"threads": 4, "load": 2.0, "free_memory_gb": 5.0, "free_disk_gb": 3.0, "memory_gb": 4.0, "minutes": 120}
R.BOUNDS = BOUNDS                                # the pilot's guard, with this run's bounds
DEVELOPED = HERE / "results" / "shape_development_v1.json"
REAL = Path.home() / "sentence_shape_run_v1"
SURFACE = "surface only"
ROLES = ("asks", "partner", "other candidate", "none of these")
# A twin swaps the partner and the other candidate, so those two groups of questions are only balanced together.
MATCHED = {"asks": (0,), "a candidate": (1, 2), "none of these": (3,)}


# --- states and rows ----------------------------------------------------------------


def check_states(H, seqs, at, width):
    """The states themselves: shape, type, finite, no zero state, and at layer 0 the very same numbers
    wherever the same WordPiece stands at the same place."""
    if H.shape != (len(seqs), 4, P.LAYERS, width) or H.dtype != np.float32:
        raise ValueError(f"states of shape {H.shape} and type {H.dtype}")
    for a in range(0, len(H), 512):
        R.X.check_states(H[a:a + 512])
    first = {}
    for i, (s, ps) in enumerate(zip(seqs, at)):
        for k, p in enumerate(ps):
            j = first.setdefault((s[p], p), (i, k))
            if not np.array_equal(H[i, k, 0], H[(*j, 0)]):
                raise ValueError("layer 0 differs for the same WordPiece at the same place")
    return {"states": 4 * len(H), "different at layer 0": len(first)}


class Rows:
    """One part's sentences, in the form that pair_chunks reads: labels in memory, states where they are."""

    def __init__(self, sents, H, part):
        self.at = np.array([i for i, s in enumerate(sents) if P.part(s) == part], dtype=int)
        self.sents, self.all = [sents[i] for i in self.at], H
        q = torch.tensor([[a[1:] for a in F.asks(s)] for s in self.sents])
        seen = {}                                                                             # which layer-0 states are one and the same
        self.same = torch.tensor([seen.setdefault(H[i, k, 0].tobytes(), 4 * n + k) for n, i in enumerate(self.at) for k in range(4)])
        self.labels = {"right": q[..., 0], "wrong": q[..., 1],
                       "role": torch.tensor([[1.0 if x in s.doers else -1.0 for x in range(4)] for s in self.sents])}

    def part(self, a, b, device="cpu"):
        h = torch.from_numpy(np.ascontiguousarray(self.all[self.at[a:b]])).to(device)
        return SimpleNamespace(H=h.permute(2, 0, 1, 3), n=torch.arange(len(h), device=device)[:, None],
                               **{k: v[a:b].to(device) for k, v in self.labels.items()})


class Scale:
    """Mean and SD of every coordinate, layer by layer, over the people of the training sentences."""

    def __init__(self, mean, sd):
        self.mean, self.sd = torch.as_tensor(mean), torch.as_tensor(sd)
        C.finite("the scale", self.mean, self.sd)

    @classmethod
    def of(cls, rows):
        if {P.part(s) for s in rows.sents} != {"train"}:
            raise ValueError("the scale comes from training sentences only")
        h = torch.from_numpy(np.ascontiguousarray(rows.all[rows.at])).permute(2, 0, 1, 3).flatten(1, 2)
        sd = h.std(1, keepdim=True, correction=0)
        return cls(h.mean(1, keepdim=True), sd.clamp_min(1e-6 * sd.mean(-1, keepdim=True) + 1e-12))

    def people(self, part):
        return (part.H.flatten(1, 2) - self.mean) / self.sd


# --- training, and the list of what was trained ---------------------------------------


def train(rows, work, stamp, settings, log):
    """{fit: (record, arrays)}, one file each: the readout at each layer's own epoch and at one epoch for all,
    the temperatures from the selecting sets, and the scale."""
    scale, out = Scale.of(rows["train"]), {}
    for name, a, seed in P.fits():
        R.GUARD(name)

        def make():
            if (Path(work) / "roster.json").exists():
                raise ValueError(f"{name}: no readout is trained after the roster is fixed")
            rec, got = C.fit(P.ARMS[a], seed, rows["train"], rows["select"], scale, 1, size=P.CHUNK, **settings)
            T = R.temperature(C.margins(P.ARMS[a], got["own"], rows["select"], scale, size=P.CHUNK))
            log(f"{name}: epochs {min(rec['epochs'])} to {max(rec['epochs'])}, {rec['seconds']} s")
            return rec, {**{f"{w}|{k}": v.numpy() for w, ws in got.items() for k, v in ws.items()},
                         "T": T.numpy(), "mean": scale.mean.numpy(), "sd": scale.sd.numpy()}
        out[name] = R.keep(R.file_of(work, name, "fit"), stamp, make)

    def controls():
        if (Path(work) / "roster.json").exists():
            raise ValueError("no control is trained after the roster is fixed")
        return {}, F.learn()
    R.GUARD(SURFACE)
    out[SURFACE] = R.keep(R.file_of(work, SURFACE, "fit"), stamp, controls)
    return out


def names():
    return [*(f[0] for f in P.fits()), SURFACE]


def roster(trained):
    if set(trained) != set(names()):
        raise ValueError("not every planned readout is trained: nothing is scored")
    return {n: R.Pr.digest_arrays(arrays) for n, (_, arrays) in trained.items()}


def fix_roster(work, stamp, trained):
    """Written once, before any score of a new kind. After it nothing is trained."""
    at, now = Path(work) / "roster.json", {"stamp": stamp, "fits": roster(trained)}
    if not at.exists():
        if list(Path(work).glob("*.score.npz")):
            raise ValueError("there are scores without a roster")
        R.write_new(at, now)
    if json.loads(at.read_text()) != now:
        raise ValueError("a trained readout is not the one in the roster")
    return now


def trained_before(folder, was):
    """The development run's readouts and controls, refused unless each is the one its report lists."""
    def gone():
        raise ValueError("a readout of the development run is missing")
    got = {n: R.keep(R.file_of(folder, n, "fit"), was["roster"]["stamp"], gone) for n in names()}
    if roster(got) != was["roster"]["fits"] or json.loads((Path(folder) / "roster.json").read_text()) != was["roster"]:
        raise ValueError("a readout is not the one in the development report")
    return got


# --- scores ---------------------------------------------------------------------------


def twins(sents):
    """-> (side, nested): the two sentences of every twin, same set, kind, order and hidden place."""
    at = {(s.family, s.kind, s.order, s.hidden, s.shape): i for i, s in enumerate(sents)}
    pairs = [(i, at.get((*k[:4], "nested"))) for k, i in at.items() if k[4] == "side"]
    if 2 * len(pairs) != len(sents) or len(at) != len(sents) or any(j is None for _, j in pairs):
        raise ValueError("a twin is missing")
    return tuple(map(list, zip(*pairs)))


def check_half(credit0, pairs, what):
    """Layer 0's shares right, (sentence, question): every twin and question by itself adds up to exactly one."""
    a, b = (np.asarray(credit0, dtype=float)[i] for i in pairs)
    if not np.array_equal(a + b, np.ones_like(a)):
        raise ValueError(f"layer 0 is not exactly one half: {what}")


def check_layer0(m, pairs, what):
    """m: layer 0's margins, (sentence, question). For the same person asked about, a twin has the same names at the same
    places and the other answer, so its two margins are opposite numbers and give one half exactly."""
    C.finite(f"layer 0 of {what}", torch.as_tensor(m))
    a, b = (torch.as_tensor(m)[i].double() for i in pairs)
    if float((a + b).abs().max()) > 1e-4 * float((a ** 2).mean().sqrt()) or float(a.abs().max()) == 0:
        raise ValueError(f"layer 0 is not exactly one half: {what}")
    check_half(R.credit(torch.as_tensor(m)), pairs, what)


def layer0(arm, prm, rows, scale):
    """Layer 0's partner margins once more, with each distinct state projected once. The same name at the same place is then
    the same number wherever it stands, and rounding inside a matrix product can't decide a question."""
    h = torch.from_numpy(np.ascontiguousarray(rows.all[rows.at][:, :, 0])).flatten(0, 1)
    z = [(((h - scale.mean[0]) / scale.sd[0]) @ prm[k][0])[rows.same].view(-1, 4, arm.rank) for k in ("ask", "cand")]
    n = torch.arange(len(rows.at))[:, None]
    return (z[0] * (z[1][n, rows.labels["right"]] - z[1][n, rows.labels["wrong"]])).sum(-1)


def score(rows, part, work, stamp, trained):
    """{fit: {"own", "one", "loss"}: (layer, sentence, question)}: share right, and log loss."""
    out, pairs = {}, twins(rows.sents)
    for name, a, _ in P.fits():
        R.GUARD(f"scores of {name}, {part}")
        arrays = trained[name][1]

        def make():
            got, scale = {}, Scale(arrays["mean"], arrays["sd"])
            for which in ("own", "one"):
                prm = {k.split("|")[1]: torch.from_numpy(w) for k, w in arrays.items() if k.startswith(f"{which}|")}
                m = C.margins(P.ARMS[a], prm, rows, scale, size=P.CHUNK)
                C.finite(f"a margin of {name}, {which}, {part}", m)                           # before it becomes a share right
                if P.ARMS[a].task == "partner":                                              # every arm, seed and readout by itself
                    zero = layer0(P.ARMS[a], prm, rows, scale)
                    if float((zero.flatten() - m[0]).abs().max()) > 1e-4 * float((zero ** 2).mean().sqrt()):
                        raise ValueError(f"layer 0 comes out in two ways: {name}, {which}, {part}")
                    check_layer0(zero, pairs, f"{name}, {which}, {part}")
                    m[0] = zero.flatten()
                got[which] = R.credit(m).view(len(m), -1, 4).numpy()
                if which == "own":
                    got["loss"] = softplus(-m.double() * torch.from_numpy(arrays["T"])[:, None]).view(len(m), -1, 4).numpy()
            return {}, got
        out[name] = R.keep(R.file_of(work, f"{name}, {part}", "score"), P.sha([stamp, part, R.Pr.digest_arrays(arrays)]), make)[1]
        if any(v.shape != (P.LAYERS, len(rows.sents), 4) or not np.isfinite(v).all() for v in out[name].values()):
            raise ValueError(f"{name}: a score is missing")
        if P.ARMS[a].task == "partner":                                                      # also for scores read back from a file
            for which in ("own", "one"):
                check_half(out[name][which][0], pairs, f"{name}, {which}, {part}")
    return out


def raw(rows, scale_of):
    """{task: (layer, sentence, question)} without a trained projection: the candidate whose state points more nearly the
    asker's way. scale_of: the development run's scale."""
    out = []
    for a in range(0, len(rows.at), P.CHUNK):
        part = rows.part(a, a + P.CHUNK)
        h = scale_of.people(part)
        u = (h / h.norm(dim=-1, keepdim=True)).view(len(h), -1, 4, h.shape[-1])
        out.append((u * (u[:, part.n, part.right] - u[:, part.n, part.wrong])).sum(-1))
    m = torch.cat(out, 1)
    C.finite("a margin without a projection", m)
    check_layer0(m[0], twins(rows.sents), "no projection")
    return R.credit(m).numpy()


# --- the report -----------------------------------------------------------------------


def cells(v, sents, kinds, sets, shape=None):
    """(layer, sentence[, question]) -> (kind, set, layer), each a plain mean over the sentences it holds."""
    v = v.mean(-1) if v.ndim == 3 else v
    at = {}
    for i, s in enumerate(sents):
        if shape in (None, s.shape):
            at.setdefault((s.kind, s.family), []).append(i)
    if len({len(x) for x in at.values()}) != 1 or set(at) != {(k, p) for k in kinds for p in sets}:
        raise ValueError("a kind, a set or a sentence is missing")
    return np.array([[v[:, at[k, p]].mean(1) for p in sets] for k in kinds])


def band(x, layers):
    return x[..., list(layers)].mean(-1)


def three(v):
    return [round(float(q), 5) for q in v]


def rule(c):
    """c: (kind, set, layer) -> the fixed rule on it, or on fewer kinds or sets where it only describes."""
    low, high = band(c, P.LOW), band(c, P.HIGH)
    one, two = I.parts(low, high)
    return {"low": round(float(low.mean()), 5), "high, 95% interval": three(I.interval(high)), "gain, 95% interval": three(I.interval(high - low)),
            "part 1": bool(one), "part 2": bool(two)}


def outcome(r):
    return {(True, True): "both hold: on these kinds a frozen readout carries over better from layers 8 to 10 than from 4 to 6",
            (False, True): "only part 2: it carries over, and the higher layers aren't shown to be better",
            (True, False): "only part 1: higher layers do better, but carrying over above chance isn't shown",
            (False, False): "neither: no support here, which doesn't disprove the idea"}[r["part 1"], r["part 2"]]


def by_shape(v, sents, kinds, sets):
    return {k: {sh: three(cells(v, sents, kinds, sets, sh)[i].mean(0)) for sh in S.SHAPES} for i, k in enumerate(kinds)}


def text_only(learned, use):
    def named(d):
        return {k if isinstance(k, str) else ", ".join(k): named(v) for k, v in d.items()} if isinstance(d, dict) else \
            three(d) if isinstance(d, list) else round(d, 5)
    return {"shapes of": use, **named(F.apply(learned, use))}


def report(rows, scores, trained, draws, surface_of):
    sents = rows.sents
    kinds, sets = list(dict.fromkeys(s.kind for s in sents)), sorted({s.family for s in sents})
    verb = {s.family: s.verb for s in sents}
    each = {(a, seed, w): cells(v, sents, kinds, sets) for name, a, seed in P.fits() for w, v in scores[name].items()}
    mean = {(a, w): np.mean([each[a, s, w] for s in P.SEEDS], 0) for a in P.ARMS for w in ("own", "one", "loss")}
    c, gain = mean["partner", "own"], lambda x: band(x, P.HIGH) - band(x, P.LOW)
    sayable = len(kinds) - 1 in I.T975                                                       # an interval needs four kinds
    full = (lambda x: rule(x)) if sayable else (lambda x: {"low": round(float(band(x, P.LOW).mean()), 5), "high": round(float(band(x, P.HIGH).mean()), 5),
                                                          "gain": round(float(gain(x).mean()), 5)})
    got = {"kinds": kinds, "sets": len(sets), "the rule": full(c)}
    by_kind = {k: {"low": round(float(band(c[i], P.LOW).mean()), 5), "high": round(float(band(c[i], P.HIGH).mean()), 5),
                   "gain, sets drawn again": R.number(gain(c[i]), draws)} for i, k in enumerate(kinds)}
    beside = {
        "these kinds only, sets drawn again": {"gain": R.number(gain(c).mean(0), draws), "high": R.number(band(c, P.HIGH).mean(0), draws)},
        "each seed": {str(s): full(each["partner", s, "own"]) for s in P.SEEDS},
        "one epoch for all layers": full(mean["partner", "one"]),
        "shares below one half counted as one half": full(np.maximum(c, 0.5)),
        "log loss saved": three(I.interval(-gain(mean["partner", "loss"]))) if sayable else round(float(-gain(mean["partner", "loss"]).mean()), 5),
        "by who does it": {what: {"kinds": ks, **{n: round(float(band(c[[kinds.index(k) for k in ks]], b).mean()), 5)
                                                  for n, b in (("low", P.LOW), ("high", P.HIGH))}}
                           for what, d in (("first and third", S.FIRST), ("second and fourth", S.SECOND))
                           for ks in [[k for k in kinds if S.EVERY[k].doers == d]] if ks},
        "partner gain minus role gain": three(I.interval(gain(c) - gain(mean["role", "own"]))) if sayable
        else round(float((gain(c) - gain(mean["role", "own"])).mean()), 5)}
    if sayable:
        beside["kinds and sets drawn again"] = {"gain": three(I.crossed_bootstrap(gain(c), draws)), "high": three(I.crossed_bootstrap(band(c, P.HIGH), draws))}
        beside["without one kind"] = {k: rule(np.delete(c, i, 0)) for i, k in enumerate(kinds)}
        beside["without one verb"] = {v: rule(c[:, [j for j, p in enumerate(sets) if verb[p] != v]]) for v in sorted(set(verb.values()))}
    first = trained[P.fits()[0][0]][1]
    return {**got, "by kind": by_kind, "beside the rule": beside, "every arm": {a: full(mean[a, "own"]) for a in P.ARMS},
            "share right by layer": {a: three(mean[a, "own"].mean((0, 1))) for a in P.ARMS},
            "share right by shape and layer": {a: by_shape(np.mean([scores[f"{a}, seed {s}"]["own"] for s in P.SEEDS], 0), sents, kinds, sets) for a in P.ARMS},
            "partner without a projection, by shape and layer": by_shape(raw(rows, Scale(first["mean"], first["sd"])), sents, kinds, sets),
            "without BERT": text_only(trained[SURFACE][1], surface_of)}


def hidden_part(s, x):
    """What the hidden person is to the question that person x is asked about."""
    a, right, wrong = F.asks(s)[x]
    return ROLES[(a, right, wrong).index(s.hidden) if s.hidden in (a, right, wrong) else 3]


def hidden_report(plain, hidden, whole, masked):
    """The partner with one name hidden, beside the same questions with nothing hidden. {arm: {role: [by layer]}}. That the
    hidden one is the partner, or that it is the other candidate, is not balanced: a taste for or against [MASK] shows there."""
    there = {(s.family, s.kind, s.shape, s.order): i for i, s in enumerate(plain.sents)}
    back = [there[s.family, s.kind, s.shape, s.order] for s in hidden.sents]
    which = np.array([[ROLES.index(hidden_part(s, x)) for x in range(4)] for s in hidden.sents])
    if any(sorted(w) != [0, 1, 2, 3] for w in which.tolist()):
        raise ValueError("the hidden person isn't once in every role of a sentence")
    n, out = np.arange(len(which)), {}
    for a in P.ARMS:
        if P.ARMS[a].task != "partner":
            continue
        m, w = (np.mean([v[f"{a}, seed {s}"]["own"] for s in P.SEEDS], 0) for v in (masked, whole))
        q = [np.argmax(which == j, 1) for j in range(4)]
        got = [(m[:, n, p], w[:, back][:, n, p]) for p in q]
        out[a] = {role: {"hidden": three(one.mean(1)), "nothing hidden": three(two.mean(1))} for role, (one, two) in zip(ROLES, got)}
        for what, js in MATCHED.items():
            pair = [np.mean([got[j][i] for j in js], 0) for i in (0, 1)]
            if max(abs(x[0].mean() - 0.5) for x in pair) > 1e-12:                            # every twin by itself is checked in score()
                raise ValueError(f"layer 0 is not exactly one half: {a}, hidden: {what}")
            out[a][what] = {"hidden": three(pair[0].mean(1)), "nothing hidden": three(pair[1].mean(1))}
    return out


# --- made-up states -------------------------------------------------------------------


def made_up(sents, world="high", layers=P.LAYERS, width=96, noise=0.6):
    """States with known answers. A person's state holds name and place at every layer, and from layer 1 a mark that it shares
    with one other person in this one sentence, which no single word reveals. In training shapes that is always the partner.
    In new shapes it is the partner in layers 7 to 12 only (world "high"), in every layer ("everywhere") or in none
    ("nowhere"): then each person has a mark of its own. They say nothing about BERT."""
    fixed = lambda *k: np.random.default_rng(int(P.sha(k)[:12], 16))  # noqa: E731
    base = np.linalg.qr(np.random.default_rng(7).normal(size=(width, width)))[0]
    name, place, mark, role = base[:24], base[24:32], base[32:48], base[48]
    H, code, at = np.empty((len(sents), 4, layers, width), dtype=np.float32), {}, P.inputs(sents)[1]

    def of(kind, k, basis):
        if (kind, k) not in code:
            code[kind, k] = fixed(kind, k).normal(size=len(basis)) @ basis
        return code[kind, k]
    for i, s in enumerate(sents):
        g = fixed("noise", s.id, s.hidden)
        shared, own = g.normal(size=(2, len(mark))) @ mark, g.normal(size=(4, len(mark))) @ mark
        knows = np.full(layers, S.EVERY[s.kind].use == "fit" or world == "everywhere")
        if world == "high":
            knows[7:] = True
        eps = noise * g.normal(size=(4, layers, width))
        eps[:, 0] = 0
        for x in range(4):
            event = shared[0 if x in (0, s.partner[0]) else 1]
            moving = np.where(knows[:, None], event, own[x]) + role * (1 if x in s.doers else -1)
            moving[0] = 0
            H[i, x] = of("name", s.words[s.at[x]], name) + of("place", at[i][x], place) + moving + eps[x]
    return H


# --- the run --------------------------------------------------------------------------


def git(*a):
    got = subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True)
    return got.stdout.strip() if got.returncode == 0 else None


def development(path, play, now, plan):
    """The finished development report that the held stage rests on: whole, of the same code, plan and model, and for a
    real run the very one that the gate names, committed here."""
    text = Path(path).read_bytes()
    was, sha = json.loads(text), hashlib.sha256(text).hexdigest()
    if was["format"] != "sentence_shape_development/1" or was["rehearsal"] != play:
        raise ValueError("this is not the development report")
    then = was["receipt"]
    other = [k for k in ("plan_sha256", "code_sha256", "libraries", "model", "settings", "threads") if then[k] != now[k]]
    if other:
        raise ValueError(f"the development run had another {', '.join(other)}")
    if was["receipt_sha256"] != P.sha(then) or then["stage"] != "develop" or then["inputs_sha256"] != plan["stages"]["develop"]["inputs_sha256"] \
            or was["roster"]["stamp"] != P.sha([was["receipt_sha256"], was["H_sha256"]]) or set(was["roster"]["fits"]) != set(names()):
        raise ValueError("the development report doesn't fit together")
    if not play:
        gate = P.V.gate_of("held")
        if sha != gate["development_sha256"] or then["commit"] != gate["commit"]:
            raise ValueError("this is not the development report that was approved")
        if git("ls-files", "--error-unmatch", str(path)) is None or git("merge-base", "--is-ancestor", then["commit"], "HEAD") is None:
            raise ValueError("the development report or its commit isn't part of this checkout")
    return was, sha


def places(stage):
    """Where a real run writes, and nowhere else."""
    at = REAL / stage
    return {"receipt": at / "receipt.json", "began": at / "bert_began_to_read.json", "states": at / "states.npy", "work": at / "work",
            "out": at / f"shape_{'development' if stage == 'develop' else 'held'}_v1.json"}


def attempt(stage):
    """What an approval to go on must name: the receipt and every trace of what has been tried. Going on leaves a new trace,
    so one approval is good for one attempt."""
    at = places(stage)
    left = sorted([*at["work"].parent.glob("bert_began_*.json"), *at["work"].parent.glob("resumed_*.json"), *at["work"].glob("incomplete*.json")])
    return P.sha([P.sha(json.loads(at["receipt"].read_text())), [[p.name, hashlib.sha256(p.read_bytes()).hexdigest()] for p in left]])


def open_folder(a):
    """A real run's first steps: gate, clean checkout, a stage that BERT hasn't begun, and a free machine."""
    gate = P.V.gate_of(a.stage)
    if gate is None:
        raise SystemExit(f"no run: the {a.stage} stage is shut")
    R.commit(False)
    at = places(a.stage)
    if a.resume:
        now = attempt(a.stage) if at["receipt"].exists() else None
        if now is None or gate.get("resume") != now:
            raise SystemExit(f"no run: going on after this stop needs John's word, as resume = {now} in shape_gate.json")
    elif at["began"].exists() or at["states"].exists() or at["out"].exists():
        raise SystemExit(f"no run: BERT has read this stage already, see {at['began']}. It isn't started twice")
    if at["out"].exists():
        raise SystemExit("no run: this stage is finished")
    a.machine = R.before_start(REAL, True)
    if a.resume:                                                                              # the approval is used up here
        n = len(list(at["work"].parent.glob("resumed_*.json"))) + 1
        R.write_new(at["work"].parent / f"resumed_{n}.json", {"approval": gate["resume"], "commit": git("rev-parse", "HEAD")})
    a.receipt, a.states, a.work, a.out = (str(at[k]) for k in ("receipt", "states", "work", "out"))
    a.source, a.developed = str(places("develop")["work"]), str(DEVELOPED)
    at["work"].mkdir(parents=True, exist_ok=True)


def run(a, play, say):
    here, plan = R.commit(play), P.check()
    sents = P.sentences(a.stage, rehearsal=play)
    settings = {"lr": P.LR, "limit": (play and a.limit) or P.LIMIT, "patience": P.PATIENCE}
    receipt_at = Path(a.receipt or Path(a.work) / "receipt.json")
    machine = R.before_start(a.states or a.work, False) if play else a.machine
    R.GUARD("the model")
    model, tok, who = (None, None, {"model": "made-up states", "world": a.world}) if a.made_up else \
        R.random_model(a.full_size) if play else R.real_model()
    seqs, at = P.inputs(sents, None if tok is None else lambda text: tok(text, add_special_tokens=False)["input_ids"])
    planned = plan["stages"][a.stage]
    if P.sha([seqs, at]) != planned["inputs_sha256"] or P.sha([s.id for s in sents]) != planned["sentence_ids_sha256"]:
        raise ValueError("these inputs are not the planned ones")
    gate = {} if play else {k: v for k, v in P.V.gate_of(a.stage).items() if k != "resume"}
    now = json.loads(json.dumps({
        "format": "sentence_shape_receipt/1", "stage": a.stage, "commit": here, "model": who, "plan_sha256": P.PLAN_SHA,
        "inputs_sha256": planned["inputs_sha256"], "settings": settings, "threads": torch.get_num_threads(), "bounds": BOUNDS, "gate": gate,
        "places": {} if play else {k: str(v) for k, v in places(a.stage).items()}, "code_sha256": R.code(), "libraries": R.Pr.libraries()}))
    was = None
    if a.stage == "held":
        was, now["development_sha256"] = development(a.developed, play, now, plan)
    trained = trained_before(a.source, was) if was else None                                  # before a receipt and before BERT
    if not receipt_at.exists():
        R.Pr.write_receipt(receipt_at, now)
    elif a.resume and not play:                                                               # the gate's new commit is the one change
        now["commit"] = json.loads(receipt_at.read_text())["commit"]
    receipt = R.Pr.check_receipt(receipt_at, now)
    if not (a.states and Path(a.states).exists()):
        if not play:
            began, n = places(a.stage)["began"], 1
            while a.resume and began.exists():                                                # one note for every approved time
                n += 1
                began = began.with_name(f"bert_began_to_read_{n}.json")
            R.write_new(began, {"receipt_sha256": receipt, "stage": a.stage, "inputs_sha256": planned["inputs_sha256"]})
        H, worst = (made_up(sents, a.world), 0.0) if a.made_up else R.states(model, seqs, at)
        came = {"receipt_sha256": receipt, "layer0_max_relative_deviation": worst}
        if a.states:
            R.save_states(a.states, H, came)
            del H
    del model
    if a.states:
        H, came = R.load_states(a.states, receipt)
    looked = check_states(H, seqs, at, who.get("hidden", H.shape[-1]))
    say(f"{len(sents)} sentences, states {H.shape}, {R.GUARD.used()}")
    h_sha = R.digest(H)
    stamp, rows = P.sha([receipt, h_sha]), {k: Rows(sents, H, k) for k in P.STAGES[a.stage]}
    if was is None:
        trained = train(rows, a.work, stamp, settings, say)
        listed = fix_roster(a.work, stamp, trained)
    draws = 1000 if play else 10000
    scores = {k: score(rows[k], k, a.work, stamp, trained) for k in P.STAGES[a.stage] if k not in ("train", "select")}
    R.GUARD("the report")
    main_part = "develop" if was is None else "held"
    got = report(rows[main_part], scores[main_part], trained, draws, "held" if was and not play else "develop")
    if was is None:
        got["note"] = "the development kinds decide nothing"
        recs = {f[0]: trained[f[0]][0] for f in P.fits()}
        got.update({"roster": listed, "fits": recs,
                    "layers that did not settle": {n: [k for k, ok in enumerate(r["settled"]) if not ok] for n, r in recs.items() if not all(r["settled"])}})
    else:
        got["outcome"] = outcome(got["the rule"])
        got["one name hidden"] = hidden_report(rows["held"], rows["hidden"], scores["held"], scores["hidden"])
    name = "development" if was is None else "held"
    R.write_new(a.out, {"format": f"sentence_shape_{name}/1", "rehearsal": play, "rules": P.RULES, "receipt": now, "receipt_sha256": receipt,
                        "H_sha256": h_sha, "machine": machine, "used": R.GUARD.used(),
                        "states": dict(looked, layer0_max_relative_deviation=came["layer0_max_relative_deviation"]),
                        "commands": (Path(a.work) / "commands.txt").read_text().splitlines(), **got})
    say(json.dumps({"the rule": got["the rule"], "by kind": got["by kind"], "outcome": got.get("outcome", got.get("note")), "used": R.GUARD.used()}, indent=1))


def options(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=tuple(P.STAGES))
    ap.add_argument("--real", action="store_true", help="the real BERT, in the fixed places. Takes no other option but --resume")
    ap.add_argument("--resume", action="store_true", help="go on in a folder that is there. For a real run only as shape_gate.json says")
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--world", choices=("high", "everywhere", "nowhere"), default="high", help="what the made-up states hold")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT")
    ap.add_argument("--full-size", action="store_true", help="rehearse with random weights at BERT's real size")
    ap.add_argument("--states", help="rehearsal: where the states are kept, an .npy file")
    ap.add_argument("--work", help="rehearsal: a new folder for everything that is trained and scored")
    ap.add_argument("--from", dest="source", help="rehearsal of the held stage: the development stage's work folder")
    ap.add_argument("--developed", help="and its report")
    ap.add_argument("--limit", type=int, help="rehearsal: fewer epochs")
    ap.add_argument("--out", help="rehearsal: the report, a new file")
    a = ap.parse_args(argv)
    a.receipt = None
    if a.real + a.made_up + a.tiny + a.full_size != 1:
        ap.error("one of --real, --made-up, --tiny and --full-size")
    if a.real:
        if a.states or a.work or a.source or a.developed or a.limit or a.out or a.world != "high":
            ap.error("a real run has its own fixed places and settings")
        return a, False
    if a.states and not a.states.endswith(".npy"):
        ap.error("--states is an .npy file")
    if not (a.work and a.out):
        ap.error("needs --work and --out")
    if (a.stage == "held") != bool(a.source and a.developed) or (a.stage == "develop" and (a.source or a.developed)):
        ap.error("--from and --developed belong to the held stage, which needs both")
    if Path(a.out).exists():
        ap.error(f"{a.out} is there and is never written over")
    if not a.resume and (Path(a.work).exists() and any(Path(a.work).iterdir()) or a.states and Path(a.states).exists()):
        ap.error("the work folder and the states file must be new")
    return a, True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a, play = options(argv)
    torch.set_num_threads(BOUNDS["threads"])
    R.GUARD = R.Guard(on=not play, bounds=BOUNDS)
    if not play:
        try:
            open_folder(a)
        except R.Stopped as e:                                                               # a busy machine uses nothing up
            print(f"not started: {e}", file=sys.stderr, flush=True)
            return 3
    Path(a.work).mkdir(parents=True, exist_ok=True)
    with open(Path(a.work) / "commands.txt", "a") as f:
        f.write(" ".join(["shape_run.py", *argv]) + (f" at {git('rev-parse', 'HEAD')}" if not play else "") + "\n")

    def stop(*_):
        raise R.Stopped("the run was told to stop")
    if not play:
        signal.signal(signal.SIGTERM, stop)
    try:
        run(a, play, lambda s: print(s, flush=True))
    except BaseException as e:
        left = Path(a.work)
        at = next(p for p in (left / f"incomplete{n or ''}.json" for n in range(1000)) if not p.exists())
        R.write_new(at, {"format": "sentence_shape_incomplete/1", "why": f"{type(e).__name__}: {e}", "where": R.GUARD.where, "used": R.GUARD.used(),
                         "bounds": BOUNDS, "trained": sorted(p.name for p in left.glob("*.fit.npz")),
                         "roster": (left / "roster.json").exists(), "scored": sorted(p.name for p in left.glob("*.score.npz"))})
        if isinstance(e, R.Stopped):
            print(f"stopped: {e}", file=sys.stderr, flush=True)
            return 3
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer test, from BERT's frozen states to its report, in two stages.

Every rule is in shape_plan.py and results/shape_plan_v1.json, pinned by digest. Each stage on real
states needs John's own yes.

develop  BERT reads the training, selecting and development sentences. The 12 readouts are trained and
         listed by digest, then the two development kinds are scored. It decides nothing.
held     Once. BERT reads the held-out sentences and their copies with one name hidden. Nothing is
         trained: the readouts are those of the development run, by the digests in its committed report.

    python3 shape_run.py develop --made-up --work D1 --out D1/out.json               # known answers
    python3 shape_run.py held --made-up --work D2 --out D2/out.json --from D1 --developed D1/out.json
    ... --tiny, or --full-size --limit 10, in place of --made-up: a random BERT

    python3 shape_run.py develop --start --receipt R.json --states S.npy
    python3 shape_run.py develop --receipt R.json --states S.npy --work DIR --out DIR/shape_development_v1.json

The held stage is the same two commands with `held` and --from DIR. It reads the development report from
results/shape_development_v1.json in this clean checkout, and no other. A rehearsal never tries a
surface-only model on a held-out shape. If a run stops, it leaves incomplete.json and no report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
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
ROLES = ("asks", "partner", "other candidate", "none of these")
# A twin swaps the partner and the other candidate, so only these three groups of questions are exactly one half at layer 0.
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
    return out


def roster(trained):
    if set(trained) != {f[0] for f in P.fits()}:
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
    """The development run's readouts, refused unless each is the one its report lists."""
    def gone():
        raise ValueError("a readout of the development run is missing")
    got = {n: R.keep(R.file_of(folder, n, "fit"), was["roster"]["stamp"], gone) for n, *_ in P.fits()}
    if roster(got) != was["roster"]["fits"]:
        raise ValueError("a readout is not the one in the development report")
    return got


# --- scores ---------------------------------------------------------------------------


def score(rows, part, work, stamp, trained):
    """{fit: {"own", "one", "loss"}: (layer, sentence, question)}: share right, and log loss."""
    out = {}
    for name, a, _ in P.fits():
        R.GUARD(f"scores of {name}, {part}")
        arrays = trained[name][1]

        def make():
            got, scale = {}, Scale(arrays["mean"], arrays["sd"])
            for which in ("own", "one"):
                prm = {k.split("|")[1]: torch.from_numpy(w) for k, w in arrays.items() if k.startswith(f"{which}|")}
                m = C.margins(P.ARMS[a], prm, rows, scale, size=P.CHUNK)
                got[which] = R.credit(m).view(len(m), -1, 4).numpy()
                if which == "own":
                    got["loss"] = softplus(-m.double() * torch.from_numpy(arrays["T"])[:, None]).view(len(m), -1, 4).numpy()
            return {}, got
        out[name] = R.keep(R.file_of(work, f"{name}, {part}", "score"), P.sha([stamp, part, R.Pr.digest_arrays(arrays)]), make)[1]
        if any(v.shape != (P.LAYERS, len(rows.sents), 4) or not np.isfinite(v).all() for v in out[name].values()):
            raise ValueError(f"{name}: a score is missing")
    return out


def raw(rows, scale_of):
    """{task: (layer, sentence, question)} without a trained projection: the candidate whose state points more nearly the
    asker's way. scale_of: the development run's scale."""
    out = []
    for a in range(0, len(rows.at), P.CHUNK):
        part = rows.part(a, a + P.CHUNK)
        h = scale_of.people(part)
        u = (h / h.norm(dim=-1, keepdim=True)).view(len(h), -1, 4, h.shape[-1])
        out.append(R.credit((u * (u[:, part.n, part.right] - u[:, part.n, part.wrong])).sum(-1)))
    return torch.cat(out, 1).numpy()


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


def check_layer0(c, what):
    if np.abs(c[..., 0] - 0.5).max() > 1e-12:
        raise ValueError(f"layer 0 is not exactly one half: {what}")


def by_shape(v, sents, kinds, sets):
    return {k: {sh: three(cells(v, sents, kinds, sets, sh)[i].mean(0)) for sh in S.SHAPES} for i, k in enumerate(kinds)}


def text_only(use):
    (strong, seeds), name = F.strong(use), lambda d: {f"{k}, {sh}": round(v, 5) for (k, sh), v in d.items()}
    return {"simple": name(F.simple(use)), "strong": name(strong), "strong, mean over the new shapes by seed": seeds,
            "role from places": {k: name(v) for k, v in F.role_by_place(use).items()}}


def report(rows, part, scores, trained, draws, surface_of):
    sents = rows.sents
    kinds, sets = list(dict.fromkeys(s.kind for s in sents)), sorted({s.family for s in sents})
    verb = {s.family: s.verb for s in sents}
    each = {(a, seed, w): cells(v, sents, kinds, sets) for name, a, seed in P.fits() for w, v in scores[name].items()}
    for (a, seed, w), c in each.items():
        if P.ARMS[a].task == "partner" and w != "loss":
            check_layer0(c, f"{a}, seed {seed}, {part}")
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
            "without BERT": {"shapes of": surface_of, **text_only(surface_of)}}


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
    kinds, sets, out = list(dict.fromkeys(s.kind for s in hidden.sents)), sorted({s.family for s in hidden.sents}), {}
    n = np.arange(len(which))
    for a in P.ARMS:
        if P.ARMS[a].task != "partner":
            continue
        m, w = (np.mean([v[f"{a}, seed {s}"]["own"] for s in P.SEEDS], 0) for v in (masked, whole))
        q = [np.argmax(which == j, 1) for j in range(4)]
        got = [(m[:, n, p], w[:, back][:, n, p]) for p in q]
        out[a] = {role: {"hidden": three(one.mean(1)), "nothing hidden": three(two.mean(1))} for role, (one, two) in zip(ROLES, got)}
        for what, js in MATCHED.items():
            pair = [np.mean([got[j][i] for j in js], 0) for i in (0, 1)]
            for x in pair:
                check_layer0(cells(x, hidden.sents, kinds, sets), f"{a}, hidden: {what}")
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


def development(path, play, now):
    """The development report that the held stage rests on."""
    text = Path(path).read_bytes()
    was = json.loads(text)
    if was["format"] != "sentence_shape_development/1" or was["rehearsal"] != play:
        raise ValueError("this is not the development report")
    other = [k for k in ("plan_sha256", "code_sha256", "libraries", "model", "settings", "threads") if was["receipt"][k] != now[k]]
    if other:
        raise ValueError(f"the development run had another {', '.join(other)}")
    return was, hashlib.sha256(text).hexdigest()


def run(a, play, say):
    here, plan = R.commit(play), P.check()
    sents = P.sentences(a.stage, rehearsal=play)
    settings = {"lr": P.LR, "limit": (play and a.limit) or P.LIMIT, "patience": P.PATIENCE}
    receipt_at = Path(a.receipt or Path(a.work) / "receipt.json")
    machine = R.before_start(a.states or a.work, not play) if not a.start else None
    R.GUARD("the model")
    model, tok, who = (None, None, {"model": "made-up states", "world": a.world}) if a.made_up else \
        R.random_model(a.full_size) if play else R.real_model()
    seqs, at = P.inputs(sents, None if tok is None else lambda text: tok(text, add_special_tokens=False)["input_ids"])
    planned = plan["stages"][a.stage]
    if P.sha([seqs, at]) != planned["inputs_sha256"]:
        raise ValueError("these inputs are not the planned ones")
    now = json.loads(json.dumps({
        "format": f"sentence_shape_receipt/1, {a.stage}", "commit": here, "model": who, "plan_sha256": P.PLAN_SHA, "inputs_sha256": planned["inputs_sha256"],
        "settings": settings, "threads": torch.get_num_threads(), "bounds": BOUNDS, "code_sha256": R.code(), "libraries": R.Pr.libraries()}))
    was = None
    if a.stage == "held":
        was, now["development_sha256"] = development(a.developed or DEVELOPED, play, now)
    if a.start or (play and not receipt_at.exists()):
        R.Pr.write_receipt(receipt_at, now)
    receipt = R.Pr.check_receipt(receipt_at, now)
    if a.start:
        say(f"receipt {receipt}")
        return
    trained = trained_before(a.source, was) if was else None                                  # before BERT reads anything
    if not (a.states and Path(a.states).exists()):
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
    got = report(rows[main_part], main_part, scores[main_part], trained, draws, "held" if was and not play else "develop")
    if was is None:
        got["note"] = "the development kinds decide nothing"
        recs = {n: r for n, (r, _) in trained.items()}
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
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--world", choices=("high", "everywhere", "nowhere"), default="high", help="what the made-up states hold")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT")
    ap.add_argument("--full-size", action="store_true", help="rehearse with random weights at BERT's real size")
    ap.add_argument("--start", action="store_true", help="write the receipt and stop. No states may exist yet")
    ap.add_argument("--receipt", help="the receipt that --start wrote; a rehearsal keeps its own in the work folder")
    ap.add_argument("--states", help="where the states are kept, an .npy file")
    ap.add_argument("--work", help="a new folder for everything that is trained and scored")
    ap.add_argument("--from", dest="source", help="held: the development run's work folder")
    ap.add_argument("--developed", help="held, in a rehearsal only: its development report")
    ap.add_argument("--limit", type=int, help="fewer epochs, in a rehearsal only")
    ap.add_argument("--resume", action="store_true", help="go on in a work folder that is there. For a real run only on John's word")
    ap.add_argument("--out", help="the report, a new file")
    a = ap.parse_args(argv)
    play = a.made_up or a.tiny or a.full_size
    if a.made_up + a.tiny + a.full_size > 1 or (play and a.start):
        ap.error("one rehearsal at a time, and none needs --start")
    if not play and (not a.receipt or not a.states or a.limit or a.developed):
        ap.error("the real run needs --receipt and --states, and takes no --limit and no --developed")
    if a.states and not a.states.endswith(".npy"):
        ap.error("--states is an .npy file")
    if not a.start and not (a.work and a.out):
        ap.error("needs --work and --out")
    if a.stage == "held" and not a.start and not a.source or a.stage == "develop" and (a.source or a.developed):
        ap.error("--from belongs to the held stage, which needs it")
    if play and a.stage == "held" and not a.developed:
        ap.error("a rehearsal of the held stage needs --developed")
    if a.start and (Path(a.receipt).exists() or Path(a.states).exists()):
        ap.error("the receipt comes first, once: a receipt or states are already there")
    if not a.start:
        if Path(a.out).exists():
            ap.error(f"{a.out} is there and is never written over")
        if not play and not Path(a.receipt).exists():
            ap.error("no receipt: start the run with --start")
        if not a.resume and (Path(a.work).exists() and any(Path(a.work).iterdir()) or a.states and Path(a.states).exists()):
            ap.error("the work folder and the states file must be new")
    return a, play


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a, play = options(argv)
    if not a.start:
        Path(a.work).mkdir(parents=True, exist_ok=True)
        with open(Path(a.work) / "commands.txt", "a") as f:
            f.write(" ".join(["shape_run.py", *argv]) + "\n")
    torch.set_num_threads(BOUNDS["threads"])
    R.GUARD = R.Guard(on=not play, bounds=BOUNDS)

    def stop(*_):
        raise R.Stopped("the run was told to stop")
    if not play:
        signal.signal(signal.SIGTERM, stop)
    try:
        run(a, play, lambda s: print(s, flush=True))
    except BaseException as e:
        if not a.start:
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

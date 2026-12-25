# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A development pilot: all 13 layers on the sentences that are already used up.

It checks the export end to end and shows whether word and sense can be read at
all, layer by layer. It is NOT evidence for or against H1 or any other
hypothesis of the design: every sentence was seen in Part A, and without clue
marks the partly masked conditions C3 to C5 cannot be run. Nothing in it may
change delta, the layer weights or the locked rule.

Fixed here before any state was computed:

  sentences   corpus_v2 with Part A's train, val and test parts, plus the
              crossed_v4 set as a second test set that is never trained on
  rows        every sense row, and up to CAP rows per part for each other word:
              the first by hash, where the word is one WordPiece and stands
              once in its sentence
  dictionary  the checked 435 entries plus every such word, halfway, tau 0.025
  held out    one word in five, by hash, never trained on as a target
  inputs      C1 whole, C2 target hidden, C6 all context hidden
  arms        ARMS; one epoch for all layers, picked on the C1 validation loss
  scores      per layer, a mean over families with equal weight, and a
              bootstrap over families that is descriptive only

    python3 examples/layerwise_word_sense/layer_pilot.py --tiny --out /tmp/pilot.json
    python3 examples/layerwise_word_sense/layer_pilot.py \\
        --states /tmp/layer_pilot_states.npz --v1-features /tmp/masked_sense_locked_features.npz \\
        --out examples/layerwise_word_sense/results/layer_pilot_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dictionary as D  # noqa: E402
import dictionary_check as DC  # noqa: E402
import export_layers as X  # noqa: E402
import lens as Ln  # noqa: E402
import masking as M  # noqa: E402
import metrics as Me  # noqa: E402
import words as W  # noqa: E402
import corpus_v2 as C  # noqa: E402
import crossed_run as XR  # noqa: E402
import locked_run as L  # noqa: E402

TAU, EPOCHS, LR, SEED, CAP, DRAWS = 0.025, 200, 0.05, 0, 2, 2000
INPUTS = ("C1", "C2", "C6")
_S = sum(M.MIXTURE[c] for c in INPUTS)
MIXED = {c: M.MIXTURE[c] / _S for c in INPUTS}      # John's shares, without the three we cannot run yet
ARMS = {"halfway/intact": ("halfway", M.INTACT, None),
        "halfway/mixed": ("halfway", MIXED, None),
        "rotation/mixed": ("rotation_free", MIXED, None),
        "halfway/mixed/rank64": ("halfway", MIXED, 64)}
SHOWN = ("word", "sense", "joint", "margin_deg", "margin_norm", "gold_deg", "sense_conf", "log_loss_sense")


def order(*key):
    return hashlib.sha256("|".join(key).encode()).hexdigest()


def held_out(word):
    return int(order("held out", word)[:8], 16) % 5 == 0


def sentences():
    """[(id, text, word, sense, family, part)] of every used sentence. can and fly
    have no anchored sense, so the dictionary holds them as plain words, and their
    sentences count as word rows only."""
    split = {w for w, ss in DC.senses().items() if any(c in C.CONCEPT_ANCHOR for _, c in ss)}
    fz, _ = L.load_locked()
    XR.load_crossed()
    out = [(f"v2/{i}", r["text"], r["word"], r["sense"] if r["word"] in split else None, r["family"], r["part"])
           for i, r in enumerate(fz["rows"]) if r["part"] in ("train", "val", "test")]
    return out + [(f"x4/{i}", s.text, s.word, s.sense, "x4/" + s.family, "crossed")
                  for i, s in enumerate(XR.X.sentences())]


def build_rows(tok):
    """-> (rows, {rid: part}, plain words). The whole context is the one declared
    clue set: the reviewers judged that each whole sentence settles its sense."""
    single = {}

    def one_piece(w):
        if w not in single:
            single[w] = w.isalpha() and tok.tokenize(w) == [w]
        return single[w]
    rows, parts, spare = [], {}, {}
    for sid, text, word, sense, fam, part in sentences():
        ws = tuple(DC.split_words(text))
        t = ws.index(word)
        rows.append(M.check_row(M.Row(sid, ws, t, word, sense, fam,
                                      (tuple(i for i in range(len(ws)) if i != t),))))
        parts[sid] = part
        for i, w in enumerate(ws):
            if part != "crossed" and w not in DC.senses() and ws.count(w) == 1 and one_piece(w):
                spare.setdefault((part, w), []).append((order(sid, w), sid, ws, i, fam))
    for (part, w), found in sorted(spare.items()):
        if part != "test" and held_out(w):
            continue
        for _, sid, ws, i, fam in sorted(found)[:CAP]:
            rows.append(M.check_row(M.Row(f"{sid}/{i}", ws, i, w, None, fam)))
            parts[rows[-1].rid] = part
    return rows, parts, sorted({w for _, w in spare})


def build_dictionary(tok, E, plain, kind):
    others = [w for w in W.OTHER_WORDS if tok.tokenize(w) == [w]]
    others += [w for w in plain if w not in others]
    entries = D.make_entries(DC.senses(), C.CONCEPT_ANCHOR, others)
    lex = {e.word: np.asarray(E[tok.convert_tokens_to_ids(e.word)], dtype=np.float64) for e in entries}
    return D.Dictionary(entries, lex, C.CONCEPT_ANCHOR, kind)


def every_input(rows, pieces):
    """{condition: [Masked]} for the whole set; a plain word is never hidden,
    because no reviewer has listed what else could stand there."""
    return {c: [M.verify(r, p, M.apply(r, p, c, None)) for r, p in zip(rows, pieces)
                if c != "C2" or r.sense is not None] for c in INPUTS}


def by_family(values, fams):
    acc = {}
    for v, f in zip(values, fams):
        acc.setdefault(f, []).append(v)
    return np.array([np.mean(acc[f], axis=0) for f in sorted(acc)])


def boot(F, draws):
    mean, lo, hi, _ = Me.paired_bootstrap(F, draws=draws, seed=SEED)
    r = lambda a: np.round(np.atleast_1d(a), 5).tolist()  # noqa: E731
    return {"mean": r(mean), "low": r(lo), "high": r(hi), "families": len(F)}


def raw_centroids(H, words, senses, Ht, wt, st):
    """No projection: each layer's own state against the training mean of each
    sense of the word. -> (L, n) tie-free credit."""
    out = np.zeros((H.shape[0], len(wt)))
    unit = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)  # noqa: E731
    H, Ht = unit(H), unit(Ht)
    for w in set(wt):
        names = sorted({s for x, s in zip(words, senses) if x == w})
        K = np.stack([unit(H[:, [i for i, (x, y) in enumerate(zip(words, senses)) if (x, y) == (w, s)]].mean(1))
                      for s in names])                                       # (S, L, h)
        for i in [i for i, x in enumerate(wt) if x == w]:
            best = np.einsum("slh,lh->sl", K, Ht[:, i]).argmax(0)
            out[:, i] = [names[b] == st[i] for b in best]
    return out


def run(tok, E, store, rows, parts, plain, *, arms=ARMS, epochs=EPOCHS, draws=DRAWS, log=print):
    pieces = {r.rid: X.tokenize(tok, r)[1] for r in rows}
    of = {p: [r for r in rows if parts[r.rid] == p] for p in ("train", "val", "test", "crossed")}
    pc = {p: [pieces[r.rid] for r in rs] for p, rs in of.items()}
    inp = {p: every_input(of[p], pc[p]) for p in of}
    row = {r.rid: r for r in rows}
    trained = {r.word for r in of["train"]}
    cells = {}
    for p, name in (("test", "corpus_v2"), ("crossed", "crossed_v4")):
        for c in INPUTS:
            cells[f"{name}/{c}/sense words"] = [m for m in inp[p][c] if row[m.rid].sense is not None]
    for c in ("C1", "C6"):
        plain_rows = [m for m in inp["test"][c] if row[m.rid].sense is None]
        cells[f"corpus_v2/{c}/other words, trained"] = [m for m in plain_rows if row[m.rid].word in trained]
        cells[f"corpus_v2/{c}/other words, never trained"] = [m for m in plain_rows
                                                              if row[m.rid].word not in trained]
    out = {"counts": {p: {"sense_rows": sum(r.sense is not None for r in rs), "families": len({r.family for r in rs}),
                          "other_rows": sum(r.sense is None for r in rs),
                          "other_words": len({r.word for r in rs if r.sense is None})} for p, rs in of.items()},
           "words_never_trained_in_test": len({r.word for r in of["test"]} - trained), "arms": {}, "controls": {}}
    shared = {k: sorted({store.seq[m.key] for m in v} & {store.seq[m.key] for m in inp["train"]["C6"]})
              for k, v in cells.items() if "/C6/" in k}
    out["context_free_inputs_also_in_training"] = {k: len(v) for k, v in shared.items()}

    joint = {}
    for arm, (kind, mixture, rank) in arms.items():
        t0 = time.time()
        dic = build_dictionary(tok, E, plain, kind)
        if "dictionary" not in out:
            K = dic.keys({})
            p = D.sitting_probability(K, dic.n_senses, TAU)
            low = np.argsort(p)[:12]
            out["dictionary"] = {"entries": len(dic), "words": len(dic.words), "tau": TAU,
                                 "lowest_probability_on_an_entry": [[dic.entries[i].eid, round(float(p[i]), 4)]
                                                                    for i in low],
                                 "below_0.9": int((p < 0.9).sum())}

        def block(ms):
            return store.get(ms), Ln.targets(dic, [row[m.rid] for m in ms], ms)
        whole = block(inp["train"]["C1"])

        def batch(t):
            if mixture is M.INTACT:
                return whole
            ms = M.epoch(of["train"], pc["train"], mixture, SEED, t)
            return block([m for m in ms if m.word_loss or m.sense_loss])
        model = Ln.Lens(dic, store.H.shape[1], store.H.shape[2], tau=TAU, seed=SEED, rank=rank, dtype=np.float32)
        hist = model.fit(batch, [(1.0, *block(inp["val"]["C1"]))], epochs=epochs, lr=LR)
        rec = {"best_epoch": model.best_epoch, "each_layers_own_best_epoch": model.layer_best_epoch,
               "validation_loss_at_best": np.round(hist[model.best_epoch - 1][1], 5).tolist(),
               "params": model.param_counts(), "scalars": dic.scalars(model.params), "cells": {}}
        if kind == "rotation_free":
            rec["angle_alpha_past_anchor_deg"] = {k: np.round(v, 3).tolist() for k, v in dic.angles(model.params).items()}
        for name, ms in cells.items():
            rs = [row[m.rid] for m in ms]
            S = Me.score_layers(model, store.get(ms), [r.word for r in rs], [r.sense for r in rs])
            fams = [r.family for r in rs]
            got = {"rows": len(rs)}
            for k in SHOWN:
                ok = np.isfinite(S[k]).all(0)
                if ok.any():
                    got[k] = boot(by_family(S[k].T[ok], [f for f, o in zip(fams, ok) if o]), draws)
            joint[arm, name] = {k: by_family(S[k].T, fams) for k in ("joint", "sense", "word")}
            if rs[0].sense is not None:
                per = {}
                for i, r in enumerate(rs):
                    per.setdefault(f"{r.word}/{r.sense}", []).append(S["sense"][:, i])
                got["sense_each_sense_equal"] = np.round(np.mean([np.mean(v, 0) for v in per.values()], 0), 5).tolist()
            rec["cells"][name] = got
        rec["seconds"] = round(time.time() - t0, 1)
        out["arms"][arm] = rec
        log(f"{arm}: best epoch {model.best_epoch}, {rec['seconds']} s")

    if {"halfway/mixed", "halfway/intact"} <= set(arms):
        out["mixed_minus_intact"] = {}
        for name in cells:
            for k in ("word", "sense", "joint"):
                d = joint["halfway/mixed", name][k] - joint["halfway/intact", name][k]
                if np.isfinite(d).all() and (k == "word" or "sense words" in name):
                    avg = d[:, 1:].mean(1)
                    out["mixed_minus_intact"][f"{name}/{k}"] = dict(
                        boot(d, draws), layers_1_up=boot(avg[:, None], draws),
                        family_sd_layers_1_up=round(float(avg.std(ddof=1)), 5))

    tr = {c: [m for m in inp["train"][c] if row[m.rid].sense is not None] for c in INPUTS}
    for name, ms in cells.items():
        if "sense words" not in name:
            continue
        c = name.split("/")[1]
        ws, ss, wt, st = ([getattr(row[m.rid], k) for m in v] for v in (tr[c], ms) for k in ("word", "sense"))
        fams = [row[m.rid].family for m in ms]

        def feats(v):
            return Me.shortcut_features([sum(pieces[m.rid]) for m in v],
                                        [sum(pieces[m.rid][:row[m.rid].target]) for m in v], [m.hidden for m in v])
        raw = raw_centroids(store.get(tr[c]), ws, ss, store.get(ms), wt, st)
        base = Me.simple_baseline(feats(tr[c]), ws, ss, feats(ms), wt, st)
        out["controls"][name] = {"sense_from_raw_state_centroids": boot(by_family(raw.T, fams), draws),
                                 "sense_from_position_length_and_mask": boot(by_family(base[:, None], fams), draws)}
    return out


class Store(Ln.Store):
    def __init__(self, man, H):
        super().__init__([(r, tuple(h)) for r, h in man["keys"]], H)
        self.seq = {(r, tuple(h)): (tuple(s), p)
                    for (r, h), s, p in zip(man["keys"], man["sequences"], man["positions"])}


def check_against_v1(path, rows, store):
    """The last layer with the target hidden is what Part A exported: same inputs,
    another program. -> the largest difference."""
    import export_features as Xf
    fz, rk = L.load_locked()
    items = L.feature_items(fz, rk)
    H, _, meta = Xf.load(path, texts=[t for t, _ in items], words=[w for _, w in items], inv=L.inventory(),
                         revision=L.PINNED["revision"])
    L.check_pinned(meta, fz, rk)
    at = {(t, w): i for i, (t, w) in enumerate(items)}
    text = {s[0]: (s[1], s[2]) for s in sentences()}
    ms = [k for k in store.index if len(k[1]) == 1 and k[0].startswith("v2/") and k[0].count("/") == 1]
    d = [np.abs(store.H[store.index[k]][-1] - H[at[text[k[0]]]]).max() for k in ms]
    return {"states": len(d), "largest_difference": float(max(d)), "typical_size": float(np.abs(H).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="random tiny BERT, short fits: a smoke test")
    ap.add_argument("--states", help="where to keep the exported states; reused if it is already there")
    ap.add_argument("--v1-features", help="Part A's features, to compare the last layer with")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.tiny:
        texts = [s[1] for s in sentences()] + sorted(W.OTHER_WORDS) + sorted(DC.all_words())
        model, tok = L.tiny_bert(texts, hidden=32, layers=2)
        name, rev = "tiny_random_bert", None
        expect = X.identity(model, tok, name, rev)
    else:
        if not a.states:
            ap.error("--states is needed")
        from transformers import AutoModel, AutoTokenizer
        expect = X.pinned()
        name, rev = expect["model"], expect["revision"]
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        model = AutoModel.from_pretrained(name, revision=rev)
    rows, parts, plain = build_rows(tok)
    pieces = [X.tokenize(tok, r)[1] for r in rows]
    keys = M.variants([m for ms in every_input(rows, pieces).values() for m in ms])
    man = X.manifest(tok, rows, parts, keys)
    t0 = time.time()
    if a.states and Path(a.states).exists():
        _, H, _ = X.load(a.states, man, expect=expect, locked=man["sha256"])
    elif a.states:
        X.export(a.states, model, tok, name, rev, man, expect=expect, locked=man["sha256"])
        _, H, _ = X.load(a.states, man, expect=expect, locked=man["sha256"])
    else:
        H = X.layer_states(model, tok.pad_token_id, man)
    print(f"{len(keys)} inputs, {man['distinct_inputs']} distinct, {time.time() - t0:.0f} s", flush=True)
    store = Store(man, H)
    E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    out = {"format": "layerwise_pilot/1", "development_only": True, "evidence": False, "model": expect,
           "manifest_sha256": man["sha256"], "H_sha256": X.sha(H), "inputs": len(keys),
           "distinct_inputs": man["distinct_inputs"], "context_free_in_several_parts": man["context_free_in_several_parts"],
           "settings": {"tau": TAU, "epochs": 4 if a.tiny else EPOCHS, "lr": LR, "seed": SEED, "cap": CAP, "dtype": "float32",
                        "mixed": MIXED, "arms": {k: [v[0], sorted(v[1]), v[2]] for k, v in ARMS.items()}}}
    if a.v1_features:
        out["last_layer_against_part_a"] = check_against_v1(a.v1_features, rows, store)
        print(out["last_layer_against_part_a"], flush=True)
        if out["last_layer_against_part_a"]["largest_difference"] > 1e-3:
            raise SystemExit("the last layer does not match Part A's export")
    arms = {k: (v[0], v[1], v[2] and 8) for k, v in ARMS.items()} if a.tiny else ARMS
    out.update(run(tok, E, store, rows, parts, plain, arms=arms, epochs=4 if a.tiny else EPOCHS,
                   draws=100 if a.tiny else DRAWS, log=lambda s: print(s, flush=True)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

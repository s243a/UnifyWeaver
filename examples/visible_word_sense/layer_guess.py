# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Why does what *sick* adds turn negative only at the last layer? Exploratory.

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md §9. In the frozen run the masked
shift of *sick* jumps from layer 11 to 12. One explanation: at the last layer the
[MASK] position becomes a guess of the missing word, and the reference words' own
vectors do too, so the two line up. This reads BERT's word guesses off the states
that sense_run.py already saved. No sentence goes through BERT again, and nothing
here can change the frozen result.

    python3 examples/visible_word_sense/layer_guess.py --study frozen \\
        --states DIR_F --lock-sha DIGEST --out guess_frozen.json

    guess(x)    = log p(literal reference word) - log p(praise reference word)
    guess shift = guess(literal sentence) - guess(praise sentence)    per family
    step        = masked cosine shift at the last layer, minus the layer before
    tracks      = correlation of step with the masked last-layer guess shift, over families

BERT's word-guess head was only trained on the last layer. So the reading uses it
there and nowhere else. Its output at earlier layers is a rough description.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import sense_run as R
import sense_score as S

TOP = 10


# ---------------------------------------------------------------------------
# The head
# ---------------------------------------------------------------------------

def load_head(identity, tiny=False):
    """-> (head, tokenizer, sha256 of the head). The head belongs to the pinned
    checkpoint, and the model around it must be the one that made the states."""
    import torch
    from transformers import AutoModelForMaskedLM, BertForMaskedLM
    base, tok, who = R.load_model("trained", R.tiny_texts() if tiny else None)
    if who != identity:
        wrong = sorted(k for k in who if who[k] != identity.get(k))
        raise ValueError(f"this isn't the model that made the states: {wrong}")
    if tiny:
        torch.manual_seed(7)
        full = BertForMaskedLM(base.config)
        full.bert.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("pooler.")})
    else:
        full, info = AutoModelForMaskedLM.from_pretrained(R.MODEL, revision=R.REVISION, output_loading_info=True)
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"the checkpoint doesn't fill the head: {sorted(info['missing_keys'])}")
    full = full.float().eval()
    check_head(full, base)
    h = hashlib.sha256()
    for k, v in sorted(full.cls.state_dict().items()):
        h.update(f"{k} {tuple(v.shape)}\n".encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return full.cls, tok, h.hexdigest()


def check_head(full, base):
    """Same encoder as the states' model, and output words tied to its input words."""
    import torch
    mine, theirs = full.bert.state_dict(), base.state_dict()
    if set(mine) != {k for k in theirs if not k.startswith("pooler.")} or \
            any(not torch.equal(v, theirs[k]) for k, v in mine.items()):
        raise ValueError("the head's encoder isn't the model that made the states")
    if not torch.equal(full.cls.predictions.decoder.weight, base.get_input_embeddings().weight):
        raise ValueError("the head's output words aren't the encoder's input words")


def read_out(head, H, rows, word_ids):
    """Log probabilities of the given words, (rows, layers, words); the overlap of each
    layer's guess with the last layer's, 0 to 1; and the last layer's full guess."""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(H[rows]))
    with torch.no_grad():
        last = head(x[:, -1]).double().softmax(-1)
        picks, same = [], []
        for layer in range(x.shape[1]):
            lp = head(x[:, layer]).double().log_softmax(-1)
            picks.append(lp[:, word_ids].numpy())
            same.append(torch.minimum(lp.exp(), last).sum(-1).numpy())
    picks = np.stack(picks, 1)
    if not np.all(np.isfinite(picks)):
        raise ValueError("a word guess is not finite")
    return picks, np.stack(same, 1), last.numpy()


# ---------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------

def correlation(x, y, W):
    """Pearson correlation over families, with its paired family-bootstrap interval."""
    def corr(w):
        mx, my = w @ x, w @ y
        vx, vy = w @ (x * x) - mx ** 2, w @ (y * y) - my ** 2
        if np.any(vx <= 1e-15) or np.any(vy <= 1e-15):
            raise ValueError("no spread between families")
        return (w @ (x * y) - mx * my) / np.sqrt(vx * vy)
    lo, hi = np.quantile(corr(W), [0.025, 0.975])
    return {"mean": float(corr(np.full((1, len(x)), 1 / len(x)))[0]), "low": float(lo), "high": float(hi)}


def read(step, guess, tracks, n, min_groups):
    """Written down before any word guess was seen. It can say that the explanation
    survives, not that it is the cause."""
    if n < min_groups:
        return "too few families"
    if step["low"] <= 0:
        return "no step to explain"
    if guess["low"] <= 0:
        return "does not fit: the guess doesn't follow the sense"
    if tracks["low"] <= 0:
        return "open: the guess follows the sense, but the step isn't tied to it"
    return "fits: the step is larger where the guess follows the sense more"


def score(study, man, H, head, tok, min_groups, draws, seed):
    index = {(x["id"], x["arm"]): n for n, x in enumerate(man["inputs"])}
    out = {}
    for word, w in study["words"].items():
        fams, refs = w["sets"]["main"], w["references"]
        W = S.weights(len(fams), draws, seed)
        sides = {side: [p[k] for prs in fams.values() for p in prs] for k, side in enumerate(("literal", "praise"))}
        ids = sides["literal"] + sides["praise"]
        names = [word] + [refs[r][s][0] for r in ("main", "check") for s in ("literal", "praise")]
        vocab = [man["word_ids"][x] for x in names]
        G, res = {}, {"families": len(fams), "layers": {}, "word_probability": {}, "same_guess_as_last_layer": {}}
        for arm in S.ARMS:
            G[arm], same, last = read_out(head, H, [index[i, arm] for i in ids], vocab)
            res["word_probability"][arm] = np.exp(G[arm][..., 0]).mean(0).tolist()
            res["same_guess_as_last_layer"][arm] = same.mean(0).tolist()
            if arm == "masked":
                half = len(ids) // 2
                res["top_guesses"] = {s: top(p, tok) for s, p in (("literal", last[:half]), ("praise", last[half:]))}
        at = {i: n for n, i in enumerate(ids)}

        def guess_shift(arm, lit, praise):
            g = G[arm][..., names.index(lit)] - G[arm][..., names.index(praise)]
            return np.array([np.mean([g[at[a]] - g[at[b]] for a, b in prs], axis=0) for prs in fams.values()])

        for role in ("main", "check"):
            (lit, li), (praise, pi) = refs[role]["literal"], refs[role]["praise"]
            d = S.reference(H[[index[i, "visible"] for i in li]]) - S.reference(H[[index[i, "visible"] for i in pi]])
            cos = {a: S.shifts(H, index, fams, a, d) for a in S.ARMS}
            guess = {a: guess_shift(a, lit, praise) for a in S.ARMS}
            step = cos["masked"][:, -1] - cos["masked"][:, -2]
            one = {"words": [lit, praise],
                   "cosine": {a: S.interval(v, W) for a, v in cos.items()},
                   "guess": {a: S.interval(v, W) for a, v in guess.items()},
                   "step": pick(S.interval(step[:, None], W), 0),
                   "tracks": correlation(step, guess["masked"][:, -1], W),
                   # A strong context could drive both. Then the layer before tracks the guess too.
                   "layer_before_tracks": correlation(cos["masked"][:, -2], guess["masked"][:, -1], W),
                   "by_family": {f: {"step": float(step[k]), "guess": float(guess["masked"][k, -1])}
                                 for k, f in enumerate(fams)}}
            one["reading"] = read(one["step"], pick(one["guess"]["masked"], -1), one["tracks"], len(fams), min_groups)
            res["layers"][role] = one
        out[word] = res
    return out


def pick(iv, layer):
    return {k: v[layer] for k, v in iv.items()}


def top(p, tok):
    p = p.mean(0)
    best = np.argsort(-p, kind="stable")[:TOP]
    return [[t, round(float(p[i]), 4)] for t, i in zip(tok.convert_ids_to_tokens(best.tolist()), best)]


def run(name, folder, lock_sha=None):
    study, man, models, metas = R.load_states(folder, name)
    who, tiny = metas["trained"], metas["trained"]["tiny"]
    if not tiny:
        if name == "frozen":
            R.check_exported(R.read_lock(lock_sha), man, metas)
        published = json.loads((R.HERE / "results" / f"{name}_v1.json").read_text())
        if {n: m["arrays_sha256"] for n, m in metas.items()} != \
                {n: m["arrays_sha256"] for n, m in published["models"].items()}:
            raise ValueError("these aren't the states behind the published result")
    head, tok, head_sha = load_head(who["identity"], tiny)
    b = study["rules"]["bootstrap"]
    words = score(study, man, models["trained"]["token"], head, tok, study["rules"]["min_groups"],
                  b["draws"], b["seed"])
    return {"format": "visible_word_guess/1", "study": name, "kind": "rehearsal" if tiny else "exploratory",
            "words": words, "manifest_sha256": man["sha256"], "head_sha256": head_sha,
            "states_sha256": who["arrays_sha256"]["token"],
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "identity": who["identity"], "bootstrap": b}


def summary(rep):
    r = lambda v: [round(v[k], 4) for k in ("mean", "low", "high")]   # noqa: E731
    out = {"study": rep["study"], "kind": rep["kind"]}
    for word, w in rep["words"].items():
        for role, x in w["layers"].items():
            out[f"{word}/{role}"] = {"families": w["families"], "step": r(x["step"]),
                                     "guess_masked": r(pick(x["guess"]["masked"], -1)),
                                     "tracks": r(x["tracks"]), "layer_before_tracks": r(x["layer_before_tracks"]),
                                     "reading": x["reading"]}
        out[f"{word}/top"] = {s: " ".join(t for t, _ in v) for s, v in w["top_guesses"].items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=R.STUDIES, required=True)
    ap.add_argument("--states", required=True, help="a folder that sense_run.py export wrote")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock-sha", help="the published lock digest, for the frozen study")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    rep = run(a.study, a.states, a.lock_sha)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary(rep), indent=1))


if __name__ == "__main__":
    main()

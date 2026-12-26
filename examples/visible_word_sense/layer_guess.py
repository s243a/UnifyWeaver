# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Why does what *sick* adds turn negative only at the last layer? Exploratory.

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md §9. In the frozen run the masked
shift of *sick* jumps from layer 11 to 12. One explanation: at the last layer the
[MASK] position turns into a guess of the missing word. This reads BERT's word
guesses off the states that sense_run.py already saved. No sentence goes through
BERT again, and nothing here can change the frozen result.

    python3 examples/visible_word_sense/layer_guess.py --study frozen \\
        --states DIR_F --lock-sha DIGEST --out guess_frozen.json

    guess(x)    = log p(literal reference word) - log p(praise reference word)
    guess shift = guess(literal sentence) - guess(praise sentence)    per family
    step        = masked cosine shift at the last layer, minus the layer before
    tracks      = correlation of step with the masked last-layer guess shift, over families
    before      = the same correlation for the shift at the layer before

BERT's word-guess head was only trained on the last layer. So the reading uses it
there and nowhere else. Its output at earlier layers is a rough description. A guess
is a relative preference: both words can be unlikely, so their probabilities are
reported too.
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
    """-> (head, tokenizer, where the head comes from). The head belongs to the pinned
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
    commit = getattr(full.config, "_commit_hash", None)
    if not tiny and commit != identity["resolved_commit"]:
        raise ValueError("the head comes from another commit than the states' model")
    h = hashlib.sha256()
    for k, v in sorted(full.cls.state_dict().items()):
        h.update(f"{k} {tuple(v.shape)}\n".encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return full.cls, tok, {"sha256": h.hexdigest(), "model": who["model"], "resolved_commit": commit}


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

def _corr(x, y, w):
    """Weighted correlation, one per row of w. NaN where a draw has no spread."""
    mx, my = w @ x, w @ y
    v = (w @ (x * x) - mx ** 2) * (w @ (y * y) - my ** 2)
    return (w @ (x * y) - mx * my) / np.sqrt(np.where(v > 1e-20, v, np.nan))


def link(step, before, guess, W):
    """How the step follows the guess over families, and how the layer before does. All
    four from the same family draws. None where a correlation isn't defined, in the
    families as they are or in any draw: then nothing is claimed either way."""
    def numbers(w):
        sg, bg, sb = _corr(step, guess, w), _corr(before, guess, w), _corr(step, before, w)
        rest = (1 - bg ** 2) * (1 - sb ** 2)
        return {"tracks": sg, "before": bg, "tracks_minus_before": sg - bg,
                "tracks_given_before": (sg - bg * sb) / np.sqrt(np.where(rest > 1e-12, rest, np.nan))}
    drawn, out = numbers(W), {}
    for k, v in numbers(np.full((1, len(step)), 1 / len(step))).items():
        ok = np.isfinite(v[0]) and np.all(np.isfinite(drawn[k]))
        lo, hi = np.quantile(drawn[k], [0.025, 0.975]) if ok else (0, 0)
        out[k] = {"mean": float(v[0]), "low": float(lo), "high": float(hi)} if ok else None
    return out


def read(step, guess, links, n, min_groups):
    """Written down before any word guess was seen. Even the last line says only that
    the explanation survives: step and guess share the last layer's state."""
    if n < min_groups:
        return "not read: too few families"
    if step["low"] <= 0:
        return "no clear positive step"
    if guess["high"] <= 0:
        return "does not fit: the guess shift isn't positive"
    if guess["low"] <= 0:
        return "unresolved: the guess shift isn't separated from 0"
    if links["tracks"] is None or links["tracks"]["low"] <= 0:
        return "open: the guess follows the sense, but the step isn't tied to it"
    if links["tracks_minus_before"] is None or links["tracks_minus_before"]["low"] <= 0:
        return "compatible: the step is larger where the guess follows the sense more"
    return "specific: the step follows the guess more closely than the layer before does"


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
        G, res = {}, {"families": len(fams), "layers": {}, "last_layer_probability": {}, "same_guess_as_last_layer": {}}
        for arm in S.ARMS:
            G[arm], same, last = read_out(head, H, [index[i, arm] for i in ids], vocab)
            half = len(ids) // 2
            res["last_layer_probability"][arm] = {
                side: dict(zip(names, np.exp(g[:, -1]).mean(0).tolist()))
                for side, g in (("literal", G[arm][:half]), ("praise", G[arm][half:]))}
            res["same_guess_as_last_layer"][arm] = same.mean(0).tolist()
            if arm == "masked":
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
            before, step = cos["masked"][:, -2], cos["masked"][:, -1] - cos["masked"][:, -2]
            # The step has two parts: the masked states move, and so do the references.
            fixed = S.shifts(H, index, fams, "masked", np.broadcast_to(d[-1], d.shape))
            moved = fixed[:, -1] - fixed[:, -2]
            own = {x: float(np.exp(read_out(head, H, [index[i, "visible"] for i in rows], [man["word_ids"][x]])[0]
                                   [:, -1]).mean()) for x, rows in ((lit, li), (praise, pi))}
            one = {"words": [lit, praise],
                   "cosine": {a: S.interval(v, W) for a, v in cos.items()},
                   "guess": {a: S.interval(v, W) for a, v in guess.items()},
                   "step": pick(S.interval(step[:, None], W), 0),
                   "step_from_states": pick(S.interval(moved[:, None], W), 0),
                   "step_from_references": pick(S.interval((step - moved)[:, None], W), 0),
                   "reference_own_word_mean_probability": own,
                   **link(step, before, guess["masked"][:, -1], W),
                   "by_family": {f: {"step": float(step[k]), "before": float(before[k]), "guess": float(guess["masked"][k, -1])}
                                 for k, f in enumerate(fams)}}
            one["reading"] = read(one["step"], pick(one["guess"]["masked"], -1), one, len(fams), min_groups)
            res["layers"][role] = one
        out[word] = res
    return out


def pick(iv, layer):
    return {k: v[layer] for k, v in iv.items()}


def top(p, tok):
    p = p.mean(0)
    best = np.argsort(-p, kind="stable")[:TOP]
    return [[t, round(float(p[i]), 4)] for t, i in zip(tok.convert_ids_to_tokens(best.tolist()), best)]


def check_published(name, study, man, metas, lock_sha, path=None):
    """These are the states behind the published report, and their code, inputs and
    models are the ones in the published lock. -> the report"""
    lock = R.read_lock(lock_sha)
    rep = json.loads(Path(path or R.HERE / "results" / f"{name}_v1.json").read_text())
    if name == "frozen":
        R.check_exported(lock, man, metas)
    elif lock["pilot"]["report_sha256"] != R.sha(rep):
        raise ValueError("this isn't the pilot report in the lock")
    mine = {"study": name, "source_sha256": study["source_sha256"], "manifest_sha256": man["sha256"],
            "code_sha256": metas["trained"]["code_sha256"],
            "models": {n: {k: m[k] for k in ("identity", "arrays_sha256")} for n, m in metas.items()}}
    wrong = [k for k, v in mine.items() if rep[k] != v]
    if wrong or rep["code_sha256"] != lock["code_sha256"]:
        raise ValueError(f"these aren't the states behind the published report: {wrong}")
    return rep


def check_cosines(study, man, H, published):
    """The published masked and visible shifts, found again before any word guess."""
    index = {(x["id"], x["arm"]): n for n, x in enumerate(man["inputs"])}
    for word, w in study["words"].items():
        want = published["words"][word]["sets"]["main"]
        for role, part in (("main", "layers"), ("check", "check_references")):
            lit, praise = (S.reference(H[[index[i, "visible"] for i in w["references"][role][s][1]]])
                           for s in ("literal", "praise"))
            for arm in S.ARMS:
                got = S.shifts(H, index, w["sets"]["main"], arm, lit - praise).mean(0)
                if not np.allclose(got, want[part][arm]["mean"], rtol=0, atol=1e-9):
                    raise ValueError(f"{word}, {role}, {arm}: not the published shifts")


def run(name, folder, lock_sha=None):
    study, man, models, metas = R.load_states(folder, name)
    who, H = metas["trained"], models["trained"]["token"]
    if not who["tiny"]:
        check_cosines(study, man, H, check_published(name, study, man, metas, lock_sha))
    head, tok, origin = load_head(who["identity"], who["tiny"])
    b = study["rules"]["bootstrap"]
    words = score(study, man, H, head, tok, study["rules"]["min_groups"], b["draws"], b["seed"])
    return {"format": "visible_word_guess/1", "study": name, "kind": "rehearsal" if who["tiny"] else "exploratory",
            "words": words, "manifest_sha256": man["sha256"], "head": origin, "lock_sha256": lock_sha,
            "states_sha256": who["arrays_sha256"]["token"],
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "identity": who["identity"], "bootstrap": b}


def summary(rep):
    r = lambda v: v and [round(v[k], 4) for k in ("mean", "low", "high")]   # noqa: E731
    out = {"study": rep["study"], "kind": rep["kind"]}
    for word, w in rep["words"].items():
        for role, x in w["layers"].items():
            out[f"{word}/{role}"] = {"families": w["families"], "reading": x["reading"],
                                     "guess_masked": r(pick(x["guess"]["masked"], -1)),
                                     **{k: r(x[k]) for k in (
                                         "step", "step_from_states", "step_from_references", "tracks", "before",
                                         "tracks_minus_before", "tracks_given_before")}}
        out[f"{word}/top"] = {s: " ".join(t for t, _ in v) for s, v in w["top_guesses"].items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=R.STUDIES, required=True)
    ap.add_argument("--states", required=True, help="a folder that sense_run.py export wrote")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock-sha", help="the published lock digest; only a rehearsal goes without")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    rep = run(a.study, a.states, a.lock_sha)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary(rep), indent=1))


if __name__ == "__main__":
    main()

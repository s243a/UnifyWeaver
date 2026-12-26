# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Runner of the visible-word sense test: export states, lock, score.

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md §3 and §7. In this order:

    R=examples/visible_word_sense/sense_run.py
    python3 $R export --study pilot  --out DIR_P         four models, CPU is enough
    python3 $R score  --study pilot  --states DIR_P --out pilot.json
    python3 $R lock   --states DIR_P --report pilot.json writes results/runner_lock_v1.json once
    (commit the lock and publish its digest)
    python3 $R export --study frozen --lock-sha DIGEST --out DIR_F
    python3 $R score  --study frozen --lock-sha DIGEST --states DIR_F --out frozen.json

Two studies, kept in separate folders with separate manifests:

  pilot   the crossed set of #4600, exploratory. It uses reference frames of its own,
          so that no frozen sentence meets a model before the runner is locked.
  frozen  the families and frames in results/freeze_v1.json. The only one that decides.

--tiny replaces BERT by tiny random models for a rehearsal. It is never evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CROSSED = HERE.parent / "masked_sense_mapping"
sys.path.insert(0, str(HERE))
sys.path.append(str(CROSSED))

import pairs_v1 as V1  # noqa: E402
import review  # noqa: E402
import sense_score as S  # noqa: E402

# Written down here, outside the files they pin.
FREEZE_SHA = "4d562c7399405555e3f3fb152e2c3a671586c70db9d96a89173d4582444e0eae"
CROSSED_SHA = "ad1d51840d8cb4f5c74a50d85e710c291a4a70ace12fb7fd9423b623bf902153"
MODEL = "bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
PINNED = {"model": MODEL, "revision": REVISION, "resolved_commit": REVISION, "layers": 13, "hidden": 768,
          "vocab_sha256": "a240c9abbd82e5b969f5681fb7c3f633609db3e4383964ade85bd16f03fbda9b"}
SEEDS = (0, 1, 2)
MODELS = ("trained",) + tuple(f"random_{s}" for s in SEEDS)
ARCH = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "vocab_size",
        "hidden_act", "max_position_embeddings", "type_vocab_size", "layer_norm_eps")
LOCK = HERE / "results" / "runner_lock_v1.json"
# All code and data that decide what is run, how it is grouped and how it is scored.
LOCKED_FILES = tuple(HERE / f for f in (
    "sense_run.py", "sense_score.py", "freeze.py", "pairs_v1.py", "pairs_v3.py", "review.py",
    "review_pairs_v1_claude.jsonl", "review_pairs_v3_claude.jsonl", "review_pairs_v3_gemini.jsonl",
    "results/freeze_v1.json")) + tuple(CROSSED / f for f in (
        "crossed_v1.py", "crossed_v2.py", "crossed_v3.py", "crossed_v4.py", "results/crossed_freeze_v4.json"))
FORMAT = "visible_word_states/1"

PILOT_FRAMES = {
    "cool": ["the porch was {W}.", "the evening was {W}.", "everyone said the place was {W}.",
             "it was {W} by the river.", "the stream looked {W}.", "it felt {W} in there.",
             "the weekend was {W}.", "we thought the house was {W}."],
    "sick": ["my sister felt {W} today.", "he felt {W} this morning.", "i felt {W} all week.",
             "she said she felt {W}.", "my dad felt {W} on sunday.", "they both felt {W} after class.",
             "we all felt {W} that day.", "the teacher felt {W} at noon."],
}


def sha(x):
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Studies: rows to run, and which rows make a family
# ---------------------------------------------------------------------------

def load_freeze():
    """The frozen table, rebuilt from its sources and checked against FREEZE_SHA.
    Loaded by path: masked_sense_mapping has a freeze.py too."""
    spec = importlib.util.spec_from_file_location("visible_word_freeze", HERE / "freeze.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    z = F.verify()
    if z["locked_sha256"] != FREEZE_SHA:
        raise ValueError("this is not the frozen table that the runner was written for")
    r = z["rules"]
    if (r["model"], r["revision"], tuple(r["random_weight_seeds"]), r["primary_layer"]) != (
            MODEL, REVISION, SEEDS, PINNED["layers"] - 1):
        raise ValueError("the frozen rules name other models")
    return z, F.T


def _references(rows, frames):
    """{role: {side: (word, [row ids])}} over the kept frames, for one target word."""
    out = {}
    for r in rows:
        if r["frame"] in frames:
            w, ids = out.setdefault(r["role"], {}).setdefault(r["side"], (r["word"], []))
            if w != r["word"]:
                raise ValueError("a reference side mixes words")
            ids.append(r["id"])
    for role in ("main", "check"):
        if any(len(out[role][s][1]) != len(frames) for s in ("literal", "praise")):
            raise ValueError("a reference frame is incomplete")
    return out


def frozen_study():
    z, T = load_freeze()
    broad = review.support(V1.pairs(), V1.references(), V1.PASSES)
    words, keep = {}, set()
    refs = T.references()
    for word, w in z["words"].items():
        if len(set(w["scene_groups"].values())) != len(w["families"]):
            raise ValueError("families share a scene group: this runner resamples families")
        b = broad[word]
        gone = set(b["dropped"] + b["unmatched"])
        v1 = sorted({r["family"] for r in V1.pairs() if r["word"] == word} - gone)
        pair = lambda f: [(f + "/literal", f + "/praise")]   # noqa: E731
        words[word] = {"sets": {"main": {f: pair(f) for f in w["families"]}, "broad_v1": {f: pair(f) for f in v1}},
                       "references": _references([r for r in refs if r["target"] == word], w["reference_frames"])}
        keep |= set(w["families"]) | set(v1)
    rows = [_row(r) for r in T.pairs() + V1.pairs() if r["family"] in keep]
    used = {i for w in words.values() for role in w["references"].values() for _, ids in role.values() for i in ids}
    rows += [_row(r, ref=True) for r in refs if r["id"] in used]
    return {"name": "frozen", "source_sha256": FREEZE_SHA, "controlled": ["main"], "rules": z["rules"],
            "words": words, "rows": rows}


def pilot_study():
    import crossed_v4 as X
    stored = json.loads((CROSSED / "results" / "crossed_freeze_v4.json").read_text())
    body = {k: v for k, v in stored.items() if k != "locked_sha256"}
    if not sha(body) == stored["locked_sha256"] == CROSSED_SHA or X.digest() != stored["digest"]:
        raise ValueError("this is not the frozen crossed set of #4600")
    z, T = load_freeze()
    frozen_text = {r["text"] for r in T.pairs() + T.references() + V1.pairs() + V1.references()}
    refs = V1.references(PILOT_FRAMES)
    side = {w: dict(zip(s, ("literal", "praise"))) for w, s in V1.SENSES.items()}
    rows, fams = [], {}
    for s in X.sentences():
        if stored["status"][s.family] == "reading_fail":
            continue
        k = side[s.word][s.sense]
        i = f"{s.family}/{s.topic}/{k}"
        rows.append({"id": i, "word": s.word, "text": s.text, "ref": False})
        fams.setdefault(s.word, {}).setdefault(s.family, {}).setdefault(s.topic, {})[k] = i
    rows += [_row(r, ref=True) for r in refs]
    if frozen_text & {r["text"] for r in rows}:
        raise ValueError("the pilot holds a sentence of the frozen test")
    words = {}
    for word, fs in fams.items():
        sets = {f: [(p["literal"], p["praise"]) for p in t.values()] for f, t in fs.items()}
        words[word] = {"sets": {"main": {f: p for f, p in sets.items() if stored["status"][f] == "matched"},
                                "reading_pass": sets},
                       "references": _references([r for r in refs if r["target"] == word],
                                                 range(len(PILOT_FRAMES[word])))}
    return {"name": "pilot", "source_sha256": CROSSED_SHA, "controlled": [], "rules": z["rules"],
            "words": words, "rows": rows}


def _row(r, ref=False):
    return {"id": r["id"], "word": r["word"], "text": r["text"], "ref": ref}


STUDIES = {"pilot": pilot_study, "frozen": frozen_study}


def structure_sha(study):
    """Families, scenes, pair sides, reference roles and rules, in their order. The
    encoded rows alone don't say which rows are paired or which reference is used."""
    return hashlib.sha256(json.dumps([study["words"], study["controlled"], study["rules"]]).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Manifest: every encoded input, fixed before a model runs
# ---------------------------------------------------------------------------

def expected_keys(study):
    """References are only ever read with their word in place."""
    return [(r, a) for r in study["rows"] for a in (S.ARMS[:1] if r["ref"] else S.ARMS)]


def build_manifest(tok, study):
    special = {k: getattr(tok, k + "_token_id") for k in ("cls", "sep", "mask", "unk")}
    word_ids = {}
    for w in sorted({r["word"] for r in study["rows"]}):
        p = tok.convert_tokens_to_ids(tok.tokenize(w))
        if len(p) != 1:
            raise ValueError(f"{w!r} is not one WordPiece")
        word_ids[w] = p[0]
    inputs = []
    for r, arm in expected_keys(study):
        ids = list(tok(r["text"])["input_ids"])
        at = [i for i, t in enumerate(ids) if t == word_ids[r["word"]]]
        if len(at) != 1:
            raise ValueError(f"{r['id']}: the target occurs {len(at)} times")
        if arm == "masked":
            ids[at[0]] = special["mask"]
        inputs.append({"id": r["id"], "arm": arm, "word": r["word"], "text": r["text"], "ids": ids, "pos": at[0]})
    man = {"format": FORMAT, "study": study["name"], "source_sha256": study["source_sha256"],
           "structure_sha256": structure_sha(study),
           "special": special, "word_ids": word_ids, "inputs": inputs}
    man["sha256"] = sha(man)
    check_manifest(study, man)
    return man


def check_manifest(study, man):
    """Everything about the inputs that can be checked without a tokenizer. Refuses
    missing, extra, repeated, reordered or altered rows. -> {(row id, arm): position}"""
    if man["sha256"] != sha({k: v for k, v in man.items() if k != "sha256"}) or man["format"] != FORMAT:
        raise ValueError("the manifest was altered")
    if (man["study"], man["source_sha256"], man["structure_sha256"]) != (
            study["name"], study["source_sha256"], structure_sha(study)):
        raise ValueError("the manifest belongs to another study or another grouping")
    want = [(r["id"], a, r["word"], r["text"]) for r, a in expected_keys(study)]
    if [(x["id"], x["arm"], x["word"], x["text"]) for x in man["inputs"]] != want or len({w[:2] for w in want}) != len(want):
        raise ValueError("the manifest's rows are not the study's rows")
    sp, by = man["special"], {}
    for x in man["inputs"]:
        ids, p = x["ids"], x["pos"]
        mid = ids[1:-1]
        if ids[0] != sp["cls"] or ids[-1] != sp["sep"] or not 0 < p < len(ids) - 1 or sp["unk"] in ids \
                or {sp["cls"], sp["sep"]} & set(mid):
            raise ValueError(f"{x['id']}: bad encoding")
        if ids[p] != (sp["mask"] if x["arm"] == "masked" else man["word_ids"][x["word"]]):
            raise ValueError(f"{x['id']}: the target isn't at its position")
        if ids.count(sp["mask"]) != (x["arm"] == "masked"):
            raise ValueError(f"{x['id']}: a stray [MASK]")
        by[x["id"], x["arm"]] = (ids, p)
    if len({(tuple(i), p) for i, p in by.values()}) != len(by):
        raise ValueError("two rows encode to the same input")
    for (i, arm), (ids, p) in by.items():
        if arm == "masked":
            v, q = by[i, "visible"]
            if q != p or v[:p] + v[p + 1:] != ids[:p] + ids[p + 1:]:
                raise ValueError(f"{i}: the masked sentence differs beyond the target")
    for a, b in controlled_pairs(study):
        for arm in S.ARMS:
            (x, p), (y, q) = by[a, arm], by[b, arm]
            if p != q or x[:p + 1] != y[:q + 1] or x == y:
                raise ValueError(f"{a}: the sentences don't share everything up to the target")
    return {(x["id"], x["arm"]): n for n, x in enumerate(man["inputs"])}


def check_overlap(a, b):
    """No encoded input, visible or masked, may be in both studies."""
    if a["special"] != b["special"] or {tuple(x["ids"]) for x in a["inputs"]} & {tuple(x["ids"]) for x in b["inputs"]}:
        raise ValueError("the pilot and the frozen test share an encoded sentence")


def controlled_pairs(study):
    return [p for w in study["words"].values() for name in study["controlled"]
            for prs in w["sets"][name].values() for p in prs]


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

def states(model, man, batch_size=32):
    """-> {"token", "pooled"}: (inputs, layers + 1, hidden) float32. Token is the
    target's position, pooled the mean over the sentence without [CLS] and [SEP].
    Inputs of one length share a batch, so nothing is ever padded."""
    import torch
    model.eval()
    by_len = {}
    for n, x in enumerate(man["inputs"]):
        by_len.setdefault(len(x["ids"]), []).append(n)
    out = {}
    for rows in by_len.values():
        for a in range(0, len(rows), batch_size):
            part = rows[a:a + batch_size]
            ids = torch.tensor([man["inputs"][n]["ids"] for n in part])
            at = torch.tensor([man["inputs"][n]["pos"] for n in part])
            with torch.no_grad():
                hs = model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids),
                           output_hidden_states=True).hidden_states
            h = torch.stack(hs, dim=1).float()          # batch, layer, position, hidden
            got = {"token": h[torch.arange(len(part)), :, at], "pooled": h[:, :, 1:-1].mean(2)}
            for k, v in got.items():
                if k not in out:
                    out[k] = np.full((len(man["inputs"]),) + tuple(v.shape[1:]), np.nan, dtype=np.float32)
                out[k][part] = v.numpy()
    return out


def check_states(study, index, arrays, who):
    """Finite, not zero, one row per input. In a controlled pair the word and its
    position are the same, so layer 0 must agree to the last bit in both arms."""
    for k in ("token", "pooled"):
        H = arrays[k]
        if H.dtype != np.float32 or H.shape != (len(index), who["layers"], who["hidden"]):
            raise ValueError(f"{k}: states of shape {H.shape}, {H.dtype}")
        S.unit(H)
    H = arrays["token"]
    for a, b in controlled_pairs(study):
        for arm in S.ARMS:
            if not np.array_equal(H[index[a, arm], 0], H[index[b, arm], 0]):
                raise ValueError(f"{a}: layer 0 differs within a pair, {arm}")


def vocab_sha(tok):
    return sha(sorted(tok.get_vocab().items()))


def tiny_texts():
    """Both studies, so that a tiny tokenizer can encode either."""
    return [r["text"] for f in STUDIES.values() for r in f()["rows"]]


def tiny_bert(texts, seed, hidden=32, layers=2):
    """Tiny random BERT whose vocabulary covers the texts. Tests and rehearsals only."""
    import os
    import re
    import tempfile
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    ws = sorted({w for t in texts for w in re.findall(r"[a-z0-9]+|[^\sa-z0-9]", t.lower())})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + ws
    path = os.path.join(tempfile.mkdtemp(prefix="tinybert_"), "vocab.txt")
    Path(path).write_text("\n".join(vocab) + "\n")
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if len(tok) != len(vocab):      # transformers 4.x reads a file
        tok = BertTokenizerFast(vocab_file=path, do_lower_case=True)
    if len(tok) != len(vocab):
        raise RuntimeError("the tiny tokenizer did not load its vocabulary")
    torch.manual_seed(seed)
    return BertModel(BertConfig(vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=layers,
                                num_attention_heads=2, intermediate_size=2 * hidden,
                                max_position_embeddings=64)), tok


def load_model(name, tiny_texts=None):
    """-> (model, tokenizer, its identity). Random copies as in #4579: the pinned
    config, weights drawn after torch.manual_seed(seed)."""
    import tokenizers
    import torch
    import transformers
    seed = None if name == "trained" else int(name.split("_")[1])
    if tiny_texts is not None:
        model, tok = tiny_bert(tiny_texts, seed=100 if seed is None else seed)
        base = {"model": "tiny_random_bert", "revision": None, "resolved_commit": None}
    else:
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        cfg = AutoConfig.from_pretrained(MODEL, revision=REVISION)
        base = {"model": MODEL, "revision": REVISION, "resolved_commit": getattr(cfg, "_commit_hash", None)}
        if seed is None:
            model, info = AutoModel.from_pretrained(MODEL, revision=REVISION, output_loading_info=True)
            if info["missing_keys"] or info.get("mismatched_keys"):
                raise ValueError("the checkpoint doesn't fill the model")
            if getattr(model.config, "_commit_hash", None) != base["resolved_commit"]:
                raise ValueError("weights and config come from different commits")
        else:
            torch.manual_seed(seed)
            model = AutoModel.from_config(cfg)
    model = model.float().eval()
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(f"{k} {tuple(v.shape)}\n".encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return model, tok, dict(base, name=name, seed=seed, vocab_sha256=vocab_sha(tok), weights_sha256=h.hexdigest(),
                            arch={k: getattr(model.config, k) for k in ARCH},
                            attention=getattr(model.config, "_attn_implementation", None),
                            layers=model.config.num_hidden_layers + 1, hidden=model.config.hidden_size,
                            versions={m.__name__: m.__version__ for m in (np, tokenizers, torch, transformers)})


def check_models(whos, tiny):
    """The four models that belong together: one tokenizer and architecture, four
    different sets of weights, and the pinned checkpoint unless this is a rehearsal."""
    if tuple(whos) != MODELS or any(w["name"] != n for n, w in whos.items()):
        raise ValueError(f"need exactly {MODELS}")
    if [whos[n]["seed"] for n in MODELS] != [None, *SEEDS]:
        raise ValueError("wrong seeds")
    shared = ("model", "revision", "resolved_commit", "vocab_sha256", "arch", "attention", "layers", "hidden",
              "versions")
    if any(w[k] != whos["trained"][k] for w in whos.values() for k in shared):
        raise ValueError("the models differ in more than their weights")
    if len({w["weights_sha256"] for w in whos.values()}) != len(MODELS):
        raise ValueError("two models have the same weights")
    wrong = {k: whos["trained"][k] for k, v in PINNED.items() if whos["trained"][k] != v}
    if not tiny and wrong:
        raise ValueError(f"not the pinned model: {wrong}")
    if tiny and whos["trained"]["model"] != "tiny_random_bert":
        raise ValueError("a rehearsal takes tiny models only")


# ---------------------------------------------------------------------------
# Lock: the code and the inputs, fixed before the frozen sentences are run
# ---------------------------------------------------------------------------

def code_sha():
    return {str(f.relative_to(HERE.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in LOCKED_FILES}


def make_lock(pilot_dir, report, rehearsal=False):
    """report: the pilot's scored report. It is scored again here and must match."""
    _, man, _, metas = load_states(pilot_dir, "pilot")
    if metas["trained"]["tiny"] and not rehearsal:
        raise ValueError("a rehearsal can't lock the runner")
    if metas["trained"]["code_sha256"] != code_sha():
        raise ValueError("the runner changed after the pilot: export the pilot again")
    if not Path(report).exists():
        raise ValueError("the pilot hasn't been scored")
    rep = json.loads(Path(report).read_text())
    if rep != json.loads(json.dumps(score("pilot", pilot_dir))):
        raise ValueError("the report isn't the score of these pilot states")
    study = frozen_study()
    frozen = json.loads((Path(pilot_dir) / "frozen_manifest.json").read_text())
    check_manifest(study, frozen)
    check_overlap(man, frozen)
    body = {"format": "visible_word_runner_lock/1", "rehearsal": metas["trained"]["tiny"],
            "code_sha256": code_sha(), "freeze_locked_sha256": FREEZE_SHA,
            "frozen_manifest_sha256": frozen["sha256"], "frozen_structure_sha256": structure_sha(study),
            "pilot": {"manifest_sha256": man["sha256"], "report_sha256": sha(rep),
                      "states_sha256": {n: m["arrays_sha256"] for n, m in metas.items()}},
            "models": {n: m["identity"] for n, m in metas.items()}}
    return {**body, "locked_sha256": sha(body)}


def read_lock(published, path=None, rehearsal=False):
    """published: the lock's digest as written down outside the file."""
    path = LOCK if path is None else path
    if not path.exists():
        raise ValueError("the runner isn't locked: the frozen sentences wait for the pilot and the lock")
    lock = json.loads(path.read_text())
    if not published == lock["locked_sha256"] == sha({k: v for k, v in lock.items() if k != "locked_sha256"}):
        raise ValueError("this is not the published lock")
    if lock["rehearsal"] != rehearsal:
        raise ValueError("this lock comes from a rehearsal")
    if lock["code_sha256"] != code_sha() or lock["freeze_locked_sha256"] != FREEZE_SHA:
        raise ValueError("the runner or the table changed after the lock")
    return lock


def check_lock(lock, man, whos):
    if (man["sha256"], man["structure_sha256"]) != (lock["frozen_manifest_sha256"], lock["frozen_structure_sha256"]):
        raise ValueError("the encoded sentences or their grouping aren't the locked ones")
    if any(who != lock["models"][n] for n, who in whos.items()):
        raise ValueError("a model isn't the one the pilot used")


def check_exported(lock, man, metas):
    """What scoring needs: these states came from the locked code, inputs and models."""
    check_lock(lock, man, {n: m["identity"] for n, m in metas.items()})
    if any(m["lock_sha256"] != lock["locked_sha256"] or m["code_sha256"] != lock["code_sha256"]
           for m in metas.values()):
        raise ValueError("these states weren't exported under this lock")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def export(name, out, tiny=False, lock_sha=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} isn't empty: every export gets its own folder")
    study = STUDIES[name]()
    lock = read_lock(lock_sha) if name == "frozen" and not tiny else None
    texts = tiny_texts() if tiny else None
    whos, man = {}, None
    for n in MODELS:
        model, tok, who = load_model(n, texts)
        if man is None:
            man = build_manifest(tok, study)
            out.mkdir(parents=True, exist_ok=True)
            (out / "manifest.json").write_text(json.dumps(man, sort_keys=True) + "\n")
            if name == "pilot":     # encoded only, no model reads it
                frozen = build_manifest(tok, frozen_study())
                check_overlap(man, frozen)
                (out / "frozen_manifest.json").write_text(json.dumps(frozen, sort_keys=True) + "\n")
        if not tiny and any(who[k] != v for k, v in PINNED.items()):
            raise ValueError("not the pinned model")
        if lock:
            check_lock(lock, man, {n: who})
        arrays = states(model, man)
        del model
        check_states(study, check_manifest(study, man), arrays, who)
        meta = {"format": FORMAT, "study": name, "tiny": tiny, "manifest_sha256": man["sha256"], "identity": who,
                "code_sha256": code_sha(), "lock_sha256": lock["locked_sha256"] if lock else None,
                "arrays_sha256": {k: sha(v) for k, v in arrays.items()}}
        np.savez(out / f"{n}.npz", meta=np.array(json.dumps(meta)), **arrays)
        whos[n] = who
    check_models(whos, tiny)
    return {"study": name, "tiny": tiny, "inputs": len(man["inputs"]), "manifest_sha256": man["sha256"]}


def load_states(folder, name):
    """-> (study, manifest, {model: arrays}, {model: meta}), all checked again."""
    folder, study = Path(folder), STUDIES[name]()
    man = json.loads((folder / "manifest.json").read_text())
    index = check_manifest(study, man)
    if {p.stem for p in folder.glob("*.npz")} != set(MODELS):
        raise ValueError(f"the folder must hold exactly {MODELS}")
    models, metas = {}, {}
    for n in MODELS:
        with np.load(folder / f"{n}.npz", allow_pickle=False) as z:
            if set(z.files) != {"meta", "token", "pooled"}:
                raise ValueError(f"{n}: unexpected arrays {sorted(z.files)}")
            m, arrays = json.loads(str(z["meta"])), {k: z[k] for k in ("token", "pooled")}
        if (m["format"], m["study"], m["manifest_sha256"]) != (FORMAT, name, man["sha256"]):
            raise ValueError(f"{n}: these states belong to other inputs")
        if m["arrays_sha256"] != {k: sha(v) for k, v in arrays.items()}:
            raise ValueError(f"{n}: the states were altered")
        check_states(study, index, arrays, m["identity"])
        models[n], metas[n] = arrays, m
    for k in ("tiny", "code_sha256", "lock_sha256"):
        if any(m[k] != metas["trained"][k] for m in metas.values()):
            raise ValueError(f"the models come from different exports: {k}")
    check_models({n: m["identity"] for n, m in metas.items()}, metas["trained"]["tiny"])
    return study, man, models, metas


def score(name, folder, lock_sha=None):
    study, man, models, metas = load_states(folder, name)
    tiny = metas["trained"]["tiny"]
    if name == "frozen" and not tiny:
        check_exported(read_lock(lock_sha), man, metas)
    kind = "rehearsal" if tiny else "confirmatory" if name == "frozen" else "exploratory"
    b, layer = study["rules"]["bootstrap"], metas["trained"]["identity"]["layers"] - 1
    index = {(x["id"], x["arm"]): n for n, x in enumerate(man["inputs"])}
    words = S.score(study, models, index, layer=layer, draws=b["draws"], seed=b["seed"],
                    min_groups=study["rules"]["min_groups"], decision=kind == "confirmatory")
    rep = {"format": "visible_word_report/1", "study": name, "kind": kind, "layer": layer, "words": words,
           "source_sha256": study["source_sha256"], "manifest_sha256": man["sha256"], "bootstrap": b,
           "code_sha256": code_sha(), "models": {n: {k: m[k] for k in ("identity", "arrays_sha256")}
                                                 for n, m in metas.items()}}
    if kind == "confirmatory":
        rep["both_words"] = all(w["decision"]["status"] == "supported" for w in words.values())
    return rep


def summary(rep):
    out = {"study": rep["study"], "kind": rep["kind"], "layer": rep["layer"]}
    for word, w in rep["words"].items():
        for name, s in w["sets"].items():
            at = {k: [round(v[x][rep["layer"]], 4) for x in ("mean", "low", "high")]
                  for k, v in s["layers"].items() if k in ("visible", "masked", "added_by_word", "visible_minus_random")}
            out[f"{word}/{name}"] = {"families": s["families"], **at}
        if "decision" in w:
            out[f"{word}/decision"] = w["decision"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("--study", choices=STUDIES, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tiny", action="store_true", help="tiny random models, a rehearsal")
    p.add_argument("--lock-sha", help="the published lock digest, for the frozen study")
    p = sub.add_parser("score")
    p.add_argument("--study", choices=STUDIES, required=True)
    p.add_argument("--states", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lock-sha", help="the published lock digest, for the frozen study")
    p = sub.add_parser("lock")
    p.add_argument("--states", required=True, help="the pilot's folder")
    p.add_argument("--report", required=True, help="the pilot's scored report")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        print(json.dumps(export(a.study, a.out, a.tiny, a.lock_sha), indent=1))
    elif a.cmd == "score":
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists")
        rep = score(a.study, a.states, a.lock_sha)
        Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps(summary(rep), indent=1))
    else:
        if LOCK.exists():
            raise SystemExit("already locked")
        lock = make_lock(a.states, a.report)
        LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
        print(lock["locked_sha256"])


if __name__ == "__main__":
    main()

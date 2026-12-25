# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Export the masked-slot states and the frozen input lexical rows.

One frozen BERT pass per sentence, with the target word replaced by [MASK]
at its own position. Saved: the last-layer state at the masked slot and the
input word-embedding rows E[w] for the inventory's words and anchors, with
hashes, shapes and dtypes. Nothing else: no unmasked state, no pooled
vector, no label. Made-up sentences only.

Usage (needs torch + transformers):
    # CPU smoke run, tiny random-weight BERT (no download; not evidence):
    python3 examples/masked_sense_mapping/export_features.py --tiny --out /tmp/msm.npz
    # Pinned run on John's PC (CPU is enough):
    python3 examples/masked_sense_mapping/export_features.py \\
        --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \\
        --out examples/masked_sense_mapping/results/features_compat.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "observed_word_sense"))

import head as Hd  # noqa: E402

FORMAT = "masked_sense_features/1"
DTYPE = np.float32


def sha(x):
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def word_id(tok, word):
    pieces = tok.tokenize(word)
    if len(pieces) != 1:
        raise ValueError(f"{word!r} is {len(pieces)} WordPieces, not one: {pieces}")
    wid = tok.convert_tokens_to_ids(pieces[0])
    if wid == tok.unk_token_id:
        raise ValueError(f"{word!r} is not in the vocabulary")
    return wid


def inventory_sha(inv):
    return sha([[s.word, s.name, s.concept] for s in inv.senses] + [sorted(inv.anchors.items())])


def masked_states(model, tok, texts, words, *, layer=-1, batch_size=32):
    """-> ((n, H) float32 state at the masked slot, [sha256 of each masked id
    sequence]). The unmasked sentence is never run through the model."""
    import torch
    model.eval()
    if tok.mask_token_id is None:
        raise ValueError("tokenizer has no [MASK] token")
    out, seqs = [], []
    for i in range(0, len(texts), batch_size):
        bt, bw = texts[i:i + batch_size], words[i:i + batch_size]
        enc = tok(bt, padding=True, return_tensors="pt", return_special_tokens_mask=True)
        ids, att = enc["input_ids"], enc["attention_mask"]
        content = att.bool() & ~enc["special_tokens_mask"].bool()
        pos = []
        for j, w in enumerate(bw):
            hits = (ids[j] == word_id(tok, w)).nonzero().flatten().tolist()
            if len(hits) != 1:
                raise ValueError(f"{w!r} occurs {len(hits)} times in {bt[j]!r}")
            if not bool(content[j, hits[0]]):
                raise ValueError(f"{w!r} is at a special position in {bt[j]!r}")
            pos.append(hits[0])
        rows = torch.arange(len(bt))
        masked = ids.clone()
        masked[rows, torch.tensor(pos)] = tok.mask_token_id
        for j in range(len(bt)):
            seqs.append(sha(masked[j][att[j].bool()].tolist()))
        extra = {k: enc[k] for k in ("token_type_ids",) if k in enc}
        with torch.no_grad():
            o = model(input_ids=masked, attention_mask=att, output_hidden_states=True, **extra)
        h = o.hidden_states[layer][rows, torch.tensor(pos)]
        out.append(h.float().cpu().numpy())
    return np.concatenate(out).astype(DTYPE), seqs


def lexical_rows(model, tok, words):
    """-> (len(words), D) float32: the frozen input word-embedding rows."""
    E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    return np.stack([E[word_id(tok, w)] for w in words]).astype(DTYPE)


def compat_items():
    import corpus as C
    return C.build_corpus()


def export(path, model, tok, items, inv, meta):
    texts = [it.text for it in items]
    words = [it.word for it in items]
    H, seqs = masked_states(model, tok, texts, words, layer=meta.get("layer", -1))
    lex_words = inv.words()
    E = lexical_rows(model, tok, lex_words)
    for name, a in (("H", H), ("E", E)):
        if a.dtype != DTYPE or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} is not finite {DTYPE.__name__}")
    rec = dict(meta, format=FORMAT, n=len(items), hidden=int(H.shape[1]), lex_dim=int(E.shape[1]),
               dtype=DTYPE.__name__, lex_words=lex_words, words=words,
               corpus_sha256=sha(texts), items_sha256=sha([[t, w] for t, w in zip(texts, words)]),
               masked_seq_sha256=seqs, H_sha256=sha(H), E_sha256=sha(E),
               inventory_sha256=inventory_sha(inv))
    np.savez(path, H=H, E=E, meta=np.array(json.dumps(rec)))
    return rec


def load(path, *, texts=None, words=None, inv=None, revision=None):
    """-> (H, {word: E row}, meta). Checks format, shapes, dtypes and array
    hashes, and binds the features to the consumer's inputs: the ordered
    (text, target word) items, the inventory and its lexical row order, and
    the model revision, each when given."""
    z = np.load(path, allow_pickle=False)
    if set(z.files) != {"H", "E", "meta"}:
        raise ValueError(f"unexpected arrays {sorted(z.files)}")
    meta = json.loads(str(z["meta"]))
    H, E = z["H"], z["E"]
    if meta.get("format") != FORMAT:
        raise ValueError(f"format {meta.get('format')!r}")
    if H.shape != (meta["n"], meta["hidden"]) or E.shape != (len(meta["lex_words"]), meta["lex_dim"]):
        raise ValueError("shape mismatch")
    if H.dtype != DTYPE or E.dtype != DTYPE:
        raise ValueError("dtype mismatch")
    if sha(H) != meta["H_sha256"] or sha(E) != meta["E_sha256"]:
        raise ValueError("array hash mismatch")
    if len(meta.get("masked_seq_sha256", [])) != meta["n"]:
        raise ValueError("masked sequence hashes missing")
    if texts is not None and sha(list(texts)) != meta["corpus_sha256"]:
        raise ValueError("corpus hash mismatch")
    if words is not None:
        if texts is None:
            raise ValueError("pass texts with words")
        if sha([[t, w] for t, w in zip(texts, words)]) != meta["items_sha256"]:
            raise ValueError("(text, target word) items mismatch")
    if inv is not None:
        if inventory_sha(inv) != meta["inventory_sha256"]:
            raise ValueError("inventory mismatch")
        if inv.words() != meta["lex_words"]:
            raise ValueError("lexical row order mismatch")
    if revision is not None and revision != meta.get("revision"):
        raise ValueError(f"revision {meta.get('revision')!r}, expected {revision!r}")
    return H.astype(np.float64), dict(zip(meta["lex_words"], E.astype(np.float64))), meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="tiny random-weight BERT (smoke test)")
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--locked", action="store_true",
                    help="export the locked corpus_v2 + ranking items (locked_run.feature_items)")
    ap.add_argument("--crossed", action="store_true",
                    help="export the frozen crossed_v4 sentences (crossed_run.feature_items)")
    a = ap.parse_args(argv)
    if a.crossed and a.locked:
        ap.error("--crossed and --locked are exclusive: export them separately")
    if a.crossed:
        import crossed_run as XR
        import locked_run as L
        cf = XR.load_crossed()
        inv = L.inventory()
        items = [L.Item(t, w) for t, w in XR.feature_items()]
    elif a.locked:
        import locked_run as L
        fz, rk = L.load_locked()
        inv = L.inventory()
        items = [L.Item(t, w) for t, w in L.feature_items(fz, rk)]
    else:
        inv = Hd.compat_inventory()
        items = compat_items()
    if (a.locked or a.crossed) and not a.tiny and (a.model, a.revision, a.layer) != (
            L.PINNED["model"], L.PINNED["revision"], L.PINNED["layer"]):
        ap.error("--locked exports only the pinned model, revision and last layer")
    if a.tiny and (a.locked or a.crossed):
        model, tok = L.tiny_bert([it.text for it in items] + inv.words(), seed=0)
        meta = {"model": "tiny_random_bert", "revision": None, "seed": 0}
    elif a.tiny:
        import observed_sense as O
        model, tok = O.tiny_bert(seed=0)
        meta = {"model": "tiny_random_bert", "revision": None, "seed": 0}
    else:
        if not a.revision:
            ap.error("--revision is required for a real model")
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        model = AutoModel.from_pretrained(a.model, revision=a.revision)
        meta = {"model": a.model, "revision": a.revision,
                "resolved_commit": getattr(model.config, "_commit_hash", None),
                "vocab_sha256": sha(sorted(tok.get_vocab().items()))}
    import torch
    import transformers
    meta.update(layer=a.layer, torch=torch.__version__, transformers=transformers.__version__)
    if a.crossed:
        meta.update(crossed_locked_sha256=cf["locked_sha256"], crossed_digest=cf["digest"])
    if a.locked:
        meta.update(freeze_locked_sha256=fz["locked_sha256"], ranking_locked_sha256=rk["locked_sha256"])
    rec = export(a.out, model, tok, items, inv, meta)
    print(json.dumps({k: rec[k] for k in ("model", "revision", "n", "hidden", "lex_dim",
                                          "corpus_sha256", "H_sha256", "E_sha256")}, indent=1))


if __name__ == "__main__":
    main()

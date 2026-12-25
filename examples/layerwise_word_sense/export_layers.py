# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Export the target position's state at every layer for each distinct input.

BERT is frozen, so every distinct masked sentence is run once. For each variant
key (row, hidden WordPiece positions) this saves the states at the target's
position after the embedding layer (layer 0) and after each encoder layer.
Hidden WordPieces are replaced by [MASK]; [CLS] and [SEP] never are.

Only functions here: the runner that names a corpus, a schedule and the pinned
model comes with the locked corpus. Tests use a tiny random-weight BERT.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

FORMAT = "layerwise_states/1"
DTYPE = np.float32


def sha(x):
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def tokenize(tok, row):
    """-> (WordPiece ids of the sentence, pieces per word). Each word is tokenized
    on its own; the result must equal tokenizing the joined sentence."""
    per = [tok.convert_tokens_to_ids(tok.tokenize(w)) for w in row.words]
    if any(not p for p in per):
        raise ValueError(f"{row.rid}: a word has no WordPiece")
    ids = [i for p in per for i in p]
    if ids != tok(row.text, add_special_tokens=False)["input_ids"]:
        raise ValueError(f"{row.rid}: the words do not tokenize like the sentence")
    if tok.unk_token_id in ids:
        raise ValueError(f"{row.rid}: unknown WordPiece")
    if len(per[row.target]) != 1:
        raise ValueError(f"{row.rid}: the target is not one WordPiece")
    return ids, [len(p) for p in per]


def layer_states(model, tok, rows, keys, *, batch_size=64):
    """keys: distinct (rid, hidden positions). -> (V, L + 1, hidden) float32 and the
    hash of each model input, in the order of keys."""
    import torch
    model.eval()
    by_id = {r.rid: r for r in rows}
    if len(by_id) != len(rows) or len(set(keys)) != len(keys):
        raise ValueError("row ids and variant keys must be distinct")
    enc = {rid: tokenize(tok, by_id[rid]) for rid in {k[0] for k in keys}}
    seqs, pos = [], []
    for rid, hidden in keys:
        ids, pieces = enc[rid]
        if any(not 0 <= p < len(ids) for p in hidden) or len(set(hidden)) != len(hidden):
            raise ValueError(f"{rid}: bad hidden positions {hidden}")
        gone = set(hidden)
        seqs.append([tok.cls_token_id] + [tok.mask_token_id if p in gone else i for p, i in enumerate(ids)]
                    + [tok.sep_token_id])
        pos.append(1 + sum(pieces[:by_id[rid].target]))
    order = sorted(range(len(keys)), key=lambda i: len(seqs[i]))   # little padding per batch
    out = None
    for a in range(0, len(order), batch_size):
        part = order[a:a + batch_size]
        width = max(len(seqs[i]) for i in part)
        ids = torch.full((len(part), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(part), width), dtype=torch.long)
        for j, i in enumerate(part):
            ids[j, :len(seqs[i])] = torch.tensor(seqs[i])
            att[j, :len(seqs[i])] = 1
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        at = torch.tensor([pos[i] for i in part])
        h = torch.stack([x[torch.arange(len(part)), at] for x in hs], dim=1).float().cpu().numpy()
        if out is None:
            out = np.empty((len(keys),) + h.shape[1:], dtype=DTYPE)
        out[part] = h
    if not np.all(np.isfinite(out)):
        raise ValueError("a state is not finite")
    return out, [sha(s) for s in seqs]


def save(path, keys, H, seqs, meta):
    rec = dict(meta, format=FORMAT, variants=len(keys), layers=int(H.shape[1]), hidden=int(H.shape[2]),
               keys_sha256=sha([[k[0], list(k[1])] for k in keys]), H_sha256=sha(H), sequence_sha256=seqs)
    np.savez(path, H=H, keys=np.array(json.dumps([[k[0], list(k[1])] for k in keys])),
             meta=np.array(json.dumps(rec)))
    return rec


def load(path, **expected):
    """-> (keys, H, meta), refusing a changed array, key list or expected meta field."""
    z = np.load(path, allow_pickle=False)
    meta, raw, H = json.loads(str(z["meta"])), json.loads(str(z["keys"])), z["H"]
    if meta.get("format") != FORMAT:
        raise ValueError(f"format {meta.get('format')!r}")
    if H.dtype != DTYPE or H.shape != (meta["variants"], meta["layers"], meta["hidden"]):
        raise ValueError("shape or dtype mismatch")
    if sha(raw) != meta["keys_sha256"] or sha(H) != meta["H_sha256"]:
        raise ValueError("hash mismatch")
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"{k} is {meta.get(k)!r}, expected {v!r}")
    return [(r, tuple(h)) for r, h in raw], H, meta

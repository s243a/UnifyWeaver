# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Export the target position's state at every layer for each distinct input.

BERT is frozen, so every distinct masked sentence is run once. For each variant
key (row, hidden WordPiece positions) this saves the states at the target's
position after the embedding layer (layer 0) and after each encoder layer.
Hidden WordPieces are replaced by [MASK]; [CLS] and [SEP] never are.

The input manifest is built from the tokenizer before the model runs, and the
file is bound to it: at load, the encoded inputs, target positions, model
identity and states must all match again. An input may not appear in two parts
(train, validation, test ...), even under different row ids.

Only functions here: the command that names a corpus and a schedule comes with
the locked corpus. Tests use a tiny random-weight BERT.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "layerwise_states/1"
DTYPE = np.float32
CHECK = Path(__file__).resolve().parent / "results" / "dictionary_check_v1.json"
CHECKED = ("model", "revision", "resolved_commit", "vocab_sha256", "embedding_sha256")
IDENTITY = CHECKED + ("layers", "hidden")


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


def pinned():
    """The model that the dictionary check ran on: 13 states of 768 numbers."""
    r = json.loads(CHECK.read_text())
    return dict({k: r[k] for k in CHECKED}, layers=13, hidden=768)


def identity(model, tok, name, revision):
    """What this model and tokenizer actually are, not what was asked for."""
    E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    return {"model": name, "revision": revision,
            "resolved_commit": getattr(model.config, "_commit_hash", None),
            "vocab_sha256": sha(sorted(tok.get_vocab().items())), "embedding_sha256": sha(E),
            "layers": model.config.num_hidden_layers + 1, "hidden": model.config.hidden_size}


def manifest(tok, rows, parts, keys, *, identical=()):
    """parts: {row id: part name}. keys: distinct (row id, hidden positions).
    -> the encoded input and target position of every variant, before any model
    runs. Refuses one encoded sentence in two parts, whatever its target word. The
    one exception is an input with no context left (C6): any two sentences of one
    length give the same one, so these are counted instead.

    identical: pairs of keys that must be one input, down to the target's position.
    The attention mask, segments and position ids follow from the length alone."""
    by_id = {r.rid: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate row id")
    if set(parts) != set(by_id):
        raise ValueError("every row needs exactly one part")
    keys = [(r, tuple(int(p) for p in h)) for r, h in keys]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate variant key")
    if {k[0] for k in keys} - set(by_id):
        raise ValueError("a variant names an unknown row")
    enc = {rid: tokenize(tok, by_id[rid]) for rid in {k[0] for k in keys}}
    seqs, pos, where, bare = [], [], {}, {}   # encoded sentence -> its parts
    for rid, hidden in keys:
        ids, pieces = enc[rid]
        if any(not 0 <= p < len(ids) for p in hidden) or list(hidden) != sorted(set(hidden)):
            raise ValueError(f"{rid}: bad hidden positions {hidden}")
        gone = set(hidden)
        seqs.append([tok.cls_token_id] + [tok.mask_token_id if p in gone else i for p, i in enumerate(ids)]
                    + [tok.sep_token_id])
        pos.append(1 + sum(pieces[:by_id[rid].target]))
        free = len(hidden) == len(ids) - 1 and pos[-1] - 1 not in gone
        (bare if free else where).setdefault(tuple(seqs[-1]), set()).add(parts[rid])
    shared = [v for v in where.values() if len(v) > 1]
    if shared:
        raise ValueError(f"{len(shared)} encoded sentences appear in more than one part, first in {sorted(shared[0])}")
    at = {k: i for i, k in enumerate(keys)}
    for a, b in identical:
        i, j = at[a], at[b]
        if (seqs[i], pos[i]) != (seqs[j], pos[j]):
            raise ValueError(f"{a[0]} and {b[0]} should be one input and are not")
    out = {"keys": [[r, list(h)] for r, h in keys], "sequences": seqs, "positions": pos,
           "parts": [parts[r] for r, _ in keys], "distinct_inputs": len({(tuple(s), p) for s, p in zip(seqs, pos)}),
           "context_free_in_several_parts": sum(len(v) > 1 for v in bare.values())}
    if identical:
        out["identical_pairs"] = len(identical)
    out["sha256"] = sha(out)
    return out


def layer_states(model, pad_id, man, *, batch_size=64, info=None):
    """-> (V, L + 1, hidden) float32, in the order of the manifest's keys. Each
    distinct encoded input is run once, whatever rows it came from. info: a dict
    that gets the largest layer-0 deviation as the model gave it, before equal cases
    are given one state."""
    import torch
    model.eval()
    first, uniq, of = {}, [], []
    for s, p in zip(man["sequences"], man["positions"], strict=True):
        k = (tuple(s), p)
        if k not in first:
            first[k] = len(uniq)
            uniq.append(k)
        of.append(first[k])
    order = sorted(range(len(uniq)), key=lambda i: len(uniq[i][0]))   # little padding per batch
    out = None
    for a in range(0, len(order), batch_size):
        part = order[a:a + batch_size]
        width = max(len(uniq[i][0]) for i in part)
        ids = torch.full((len(part), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(part), width), dtype=torch.long)
        for j, i in enumerate(part):
            n = len(uniq[i][0])
            ids[j, :n] = torch.tensor(uniq[i][0])
            att[j, :n] = 1
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=att, token_type_ids=torch.zeros_like(ids),
                       position_ids=torch.arange(width).expand(len(part), width),
                       output_hidden_states=True).hidden_states
        at = torch.tensor([uniq[i][1] for i in part])
        h = torch.stack([x[torch.arange(len(part)), at] for x in hs], dim=1).float().cpu().numpy()
        if out is None:
            out = np.empty((len(uniq),) + h.shape[1:], dtype=DTYPE)
        out[part] = h
    check_states(out)
    worst = one_layer0(uniq, out)
    if info is not None:
        info["layer0_max_relative_deviation"] = worst
    return out[of]


def check_same(man, H):
    """Exact equality in the states themselves, for a file that was made earlier: one
    state per distinct input at every layer, and one layer-0 state per token and
    position. A file's own hash says only that it did not change since."""
    if len(H) != len(man["sequences"]):
        raise ValueError("another number of states than inputs")
    whole, first = {}, {}
    for i, (s, p) in enumerate(zip(man["sequences"], man["positions"], strict=True)):
        if not np.array_equal(H[i], H[whole.setdefault((tuple(s), p), i)]):
            raise ValueError("one input has two different states")
        if not np.array_equal(H[i, 0], H[first.setdefault((s[p], p), i), 0]):
            raise ValueError("layer 0 differs for the same token at the same position")
    return {"inputs": len(H), "distinct_inputs": len(whole), "layer0_states": len(first)}


def one_layer0(uniq, H, tol=1e-5):
    """At layer 0 a state depends on its own token, position and segment only. Check
    that over all inputs, then give equal cases the very same numbers, so that
    rounding in a batch can't break a tie. -> the largest relative difference."""
    first, worst = {}, 0.0
    for i, (s, p) in enumerate(uniq):
        j = first.setdefault((s[p], p), i)
        d = float(np.abs(H[i, 0] - H[j, 0]).max() / np.abs(H[j, 0]).max())
        worst = max(worst, d)
        if d > tol:
            raise ValueError("layer 0 differs for the same token at the same position")
        H[i, 0] = H[j, 0]
    return worst


def check_manifest(man, locked):
    """locked: the digest written down when the manifest was locked, kept outside the
    manifest. A manifest that only agrees with its own digest proves nothing."""
    if not man["sha256"] == locked == sha({k: v for k, v in man.items() if k != "sha256"}):
        raise ValueError("this is not the locked manifest")


def check_states(H):
    if H.dtype != DTYPE or not np.all(np.isfinite(H)):
        raise ValueError("a state is not finite float32")
    if np.any(np.linalg.norm(H, axis=-1) == 0):
        raise ValueError("a state is zero")


def export(path, model, tok, name, revision, man, *, expect, locked, note=None):
    """expect: the pinned identity (pinned()), checked before the model runs.
    locked: see check_manifest. note: more to write down with the states."""
    check_manifest(man, locked)
    who = identity(model, tok, name, revision)
    wrong = {k: (who[k], expect.get(k)) for k in IDENTITY if who[k] != expect.get(k)}
    if wrong:
        raise ValueError(f"not the pinned model: {wrong}")
    info = {}
    H = layer_states(model, tok.pad_token_id, man, info=info)
    if H.shape != (len(man["keys"]), who["layers"], who["hidden"]):
        raise ValueError(f"states of shape {H.shape}")
    meta = dict(note or {}, **info, **who, format=FORMAT, manifest_sha256=man["sha256"], H_sha256=sha(H), shape=list(H.shape),
                distinct_inputs=man["distinct_inputs"])
    np.savez(path, H=H, meta=np.array(json.dumps(meta)))
    return meta


def load(path, man, *, expect, locked):
    """-> (keys, H, meta). man must be rebuilt by the caller from the tokenizer and
    its own rows, so a changed sentence, mask, order or part is refused here."""
    check_manifest(man, locked)
    z = np.load(path, allow_pickle=False)
    if set(z.files) != {"H", "meta"}:
        raise ValueError(f"unexpected arrays {sorted(z.files)}")
    meta, H = json.loads(str(z["meta"])), z["H"]
    if meta.get("format") != FORMAT:
        raise ValueError(f"format {meta.get('format')!r}")
    wrong = [k for k in IDENTITY if meta.get(k) != expect.get(k)]
    if wrong:
        raise ValueError(f"not the pinned model: {wrong}")
    if meta["manifest_sha256"] != man["sha256"]:
        raise ValueError("these states belong to other inputs")
    if list(H.shape) != [len(man["keys"]), expect["layers"], expect["hidden"]] or sha(H) != meta["H_sha256"]:
        raise ValueError("the states were changed")
    check_states(H)
    return [(r, tuple(h)) for r, h in man["keys"]], H, meta

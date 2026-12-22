#!/usr/bin/env python3
"""Build the sweep fixture with a different frozen encoder.

Same tree, text and split as build_data.py (WordNet 3.0 nouns under one
root, first hypernym as parent); only the vectors change. The MiniLM
fixture from build_data.py is the reference row.

Encoders (Hugging Face model id, query prefix, folder prefix):

  e5          intfloat/e5-base-v2              "query: "         "passage: "
  e5small     intfloat/e5-small-v2             "query: "         "passage: "
  nomic       nomic-ai/nomic-embed-text-v1.5   "search_query: "  "search_document: "
  modernbert  answerdotai/ModernBERT-base      (none)            (none)
  bert        bert-base-uncased                (none)            (none)
  minilm      sentence-transformers/all-MiniLM-L6-v2  (none)     (none)
  qwen        Qwen/Qwen2.5-Coder-0.5B          (none)            (none)

qwen is a decoder-only code model used frozen as an encoder: the last
hidden state (after its final norm), mean pooled over the mask like the
others. #4486's frozen pooler comparison found masked mean level with
position-weighted pooling and well ahead of the last token.

minilm is the reference encoder run through this script instead of the
ONNX copy build_data.py uses, so all rows of the comparison come from
the same code path.

e5 and nomic are trained sentence embedders and use the prefixes their
model cards ask for. ModernBERT-base and bert-base-uncased are plain
masked-language models with no sentence training: they are mean pooled
as they are, to show what an untuned encoder gives the student.

All vectors: mean pooling over the attention mask, then L2 normalized,
at most 256 tokens. nomic also applies the layer norm its card uses
before normalizing. CPU is enough; --device cuda if available.

Writes one .npz in the same layout as build_data.py, plus `encoder`.
No private data is read.
"""
import argparse
import hashlib
import json
import time

import numpy as np

from build_data import definition, load_nouns, subtree


def def_mask(n, fraction=1.0, seed=0):
    """Which folders get their definition under --folder-text title_def.
    fraction 1 (the default) gives every folder one, as every earlier
    title_def fixture had; below 1, round(fraction * n) folders are drawn
    uniformly with the given seed and the rest keep their lemmas only."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"def fraction {fraction} is outside 0..1")
    if fraction >= 1.0:
        return np.ones(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(seed).permutation(n)[:round(fraction * n)]] = True
    return mask


def folder_texts(syn, folders, mode="title", def_fraction=1.0, def_seed=0):
    """Unprefixed folder texts: lemmas, plus ': ' and the folder's own
    definition for the folders def_mask picks when mode is title_def."""
    has_def = (def_mask(len(folders), def_fraction, def_seed) if mode == "title_def"
               else np.zeros(len(folders), dtype=bool))
    return [", ".join(syn[f][0]) + (": " + definition(syn[f][1]) if d else "")
            for f, d in zip(folders, has_def)], has_def

ENCODERS = {
    "e5": ("intfloat/e5-base-v2", "query: ", "passage: ", {}),
    "e5small": ("intfloat/e5-small-v2", "query: ", "passage: ", {}),
    "nomic": ("nomic-ai/nomic-embed-text-v1.5", "search_query: ",
              "search_document: ", {"trust_remote_code": True,
                                    "layer_norm": True}),
    "modernbert": ("answerdotai/ModernBERT-base", "", "", {}),
    "bert": ("bert-base-uncased", "", "", {}),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", "", {}),
    "qwen": ("Qwen/Qwen2.5-Coder-0.5B", "", "", {}),
}


def resolved_revision(model_id, revision):
    """The commit the local cache resolves this model to, for the record."""
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(model_id, revision=revision,
                                 local_files_only=True)
        return path.rstrip("/").rsplit("/", 1)[-1]
    except Exception as err:                          # recorded, not fatal
        return f"unresolved: {type(err).__name__}"


def embed(texts, model_id, opts, device, revision=None, batch=32,
          max_tokens=256):
    """Returns (vectors, number of texts cut at max_tokens)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    remote = opts.get("trust_remote_code", False)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                        trust_remote_code=remote)
    model = AutoModel.from_pretrained(model_id, revision=revision,
                                      trust_remote_code=remote)
    model.to(device).eval()
    truncated = sum(len(tok(t, truncation=False)["input_ids"]) > max_tokens
                    for t in texts)
    out = None
    order = np.argsort([len(t) for t in texts])      # similar lengths together
    with torch.inference_mode():
        for s in range(0, len(texts), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=max_tokens, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * m).sum(1) / m.sum(1)
            if opts.get("layer_norm"):
                pooled = torch.nn.functional.layer_norm(
                    pooled, normalized_shape=(pooled.shape[1],))
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            if out is None:
                out = np.zeros((len(texts), pooled.shape[1]), dtype=np.float32)
            out[idx] = pooled.cpu().numpy()
    return out, truncated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wordnet-noun", required=True, help="path to data.noun")
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--root", default="00003553",
                    help="root synset offset (default: whole.n.02)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-remote-code", action="store_true",
                    help="load nomic without trust_remote_code (needs a "
                         "transformers that has the architecture built in)")
    ap.add_argument("--revision", default=None,
                    help="model commit to load (default: what the cache resolves)")
    ap.add_argument("--folder-text", choices=("title", "title_def"), default="title",
                    help="title: the folder's lemmas (every earlier fixture); title_def: "
                         "lemmas, ': ' and the folder's own WordNet definition, in the "
                         "same form as query text")
    ap.add_argument("--def-fraction", type=float, default=1.0,
                    help="with title_def: the share of folders, drawn uniformly, that get "
                         "their definition; the rest keep lemmas only (default 1, every folder)")
    ap.add_argument("--def-seed", type=int, default=0,
                    help="seed for the folders --def-fraction picks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model_id, q_prefix, f_prefix, opts = ENCODERS[a.encoder]
    if a.no_remote_code:
        opts = dict(opts, trust_remote_code=False)
    syn = load_nouns(a.wordnet_noun)
    nodes, kids = subtree(syn, a.root)
    folders = [n for n in nodes if n in kids]            # breadth-first order
    leaves = [n for n in nodes if n not in kids]
    row = {f: i for i, f in enumerate(folders)}

    parent = np.full(len(folders), -1, dtype=np.int32)
    depth = np.zeros(len(folders), dtype=np.int32)
    for f in folders[1:]:
        parent[row[f]] = row[syn[f][2][0]]
        depth[row[f]] = depth[parent[row[f]]] + 1
    true_folder = np.array([row[syn[q][2][0]] for q in leaves], dtype=np.int32)

    # The hashed text is the text before prefixes, so every fixture built
    # from the same WordNet subtree has the same text_sha256 as MiniLM's.
    if a.def_fraction < 1.0 and a.folder_text != "title_def":
        raise SystemExit("--def-fraction needs --folder-text title_def")
    folder_text, has_def = folder_texts(syn, folders, a.folder_text, a.def_fraction, a.def_seed)
    query_text = [", ".join(syn[q][0]) + ": " + definition(syn[q][1])
                  for q in leaves]

    t0 = time.time()
    revision = resolved_revision(model_id, a.revision)
    title_vec, title_cut = embed([f_prefix + t for t in folder_text],
                                 model_id, opts, a.device, a.revision)
    q_vec, q_cut = embed([q_prefix + t for t in query_text],
                         model_id, opts, a.device, a.revision)
    secs = time.time() - t0

    text_hash = hashlib.sha256(
        json.dumps([folder_text, query_text]).encode()).hexdigest()
    np.savez(a.out, title_vec=title_vec, q_vec=q_vec, parent=parent,
             depth=depth, true_folder=true_folder,
             folder_id=np.array(folders), query_id=np.array(leaves),
             text_sha256=text_hash, root=a.root, folder_text_mode=a.folder_text,
             def_fraction=a.def_fraction, def_seed=a.def_seed, has_def=has_def, encoder=model_id,
             revision=revision, remote_code=bool(opts.get("trust_remote_code")),
             truncated_folders=title_cut,
             truncated_queries=q_cut)
    print(f"{a.encoder} ({model_id}): dim {title_vec.shape[1]}  "
          f"folders {len(folders)}  queries {len(leaves)}  embed {secs:.0f}s")
    print("revision      :", revision)
    print(f"truncated     : {title_cut} of {len(folder_text)} folders, "
          f"{q_cut} of {len(query_text)} queries at 256 tokens")
    print(f"definitions   : {int(has_def.sum())} of {len(folders)} folders")
    print("text sha256   :", text_hash)


if __name__ == "__main__":
    main()

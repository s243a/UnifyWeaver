#!/usr/bin/env python3
"""Build the public fixture for the top-k mixing-layer sweep.

Tree and text: WordNet 3.0 nouns (data.noun), the subtree under one root
synset, with each synset's first hypernym as its parent. A synset with
hyponyms is a folder. A synset without is a query, filed in its parent.

Vectors: all-MiniLM-L6-v2 (ONNX), mean pooling over the attention mask,
L2 normalized, at most 256 tokens.

Writes one .npz. No private data is read.
"""
import argparse
import collections
import hashlib
import json
import time

import numpy as np


def load_nouns(path):
    syn = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("  "):
                continue
            head, _, gloss = line.partition(" | ")
            f = head.split()
            n_words = int(f[3], 16)
            words = [f[4 + 2 * i].replace("_", " ") for i in range(n_words)]
            p = 4 + 2 * n_words
            n_ptr = int(f[p])
            p += 1
            hyper = [f[p + 4 * i + 1] for i in range(n_ptr)
                     if f[p + 4 * i] == "@" and f[p + 4 * i + 2] == "n"]
            syn[f[0]] = (words, gloss.strip(), hyper)
    return syn


def subtree(syn, root):
    kids = collections.defaultdict(list)
    for off, (_, _, hyper) in syn.items():
        if hyper:
            kids[hyper[0]].append(off)
    order, i = [root], 0
    while i < len(order):
        order.extend(sorted(kids.get(order[i], [])))
        i += 1
    return order, kids


def definition(gloss):
    return gloss.split('; "')[0].strip()


def embed(texts, model_dir, batch=64, max_tokens=256):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tok.enable_truncation(max_length=max_tokens)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    sess = ort.InferenceSession(f"{model_dir}/model.onnx",
                                providers=["CPUExecutionProvider"])
    out = np.zeros((len(texts), 384), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])      # similar lengths together
    for s in range(0, len(texts), batch):
        idx = order[s:s + batch]
        enc = tok.encode_batch([texts[i] for i in idx])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        hidden = sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                 "token_type_ids": np.zeros_like(ids)})[0]
        m = mask[:, :, None].astype(np.float32)
        pooled = (hidden * m).sum(1) / m.sum(1)
        out[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wordnet-noun", required=True, help="path to data.noun")
    ap.add_argument("--model-dir", required=True,
                    help="directory with model.onnx and tokenizer.json")
    ap.add_argument("--root", default="00003553",
                    help="root synset offset (default: whole.n.02)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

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

    folder_text = [", ".join(syn[f][0]) for f in folders]
    query_text = [", ".join(syn[q][0]) + ": " + definition(syn[q][1])
                  for q in leaves]

    t0 = time.time()
    title_vec = embed(folder_text, a.model_dir)
    q_vec = embed(query_text, a.model_dir)
    secs = time.time() - t0

    text_hash = hashlib.sha256(
        json.dumps([folder_text, query_text]).encode()).hexdigest()
    np.savez(a.out, title_vec=title_vec, q_vec=q_vec, parent=parent,
             depth=depth, true_folder=true_folder,
             folder_id=np.array(folders), query_id=np.array(leaves),
             text_sha256=text_hash, root=a.root)
    print(f"folders {len(folders)}  queries {len(leaves)}  "
          f"max depth {int(depth.max())}  embed {secs:.0f}s")
    print("example query :", query_text[0])
    print("its folder    :", folder_text[true_folder[0]])
    print("text sha256   :", text_hash)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A unit vector for each category title, for meaning_run.py. CPU. From the repo root:

    E=examples/ptx_category_neighbours/encode_titles.py
    python3 $E --out titles_e5.npz                       # the pinned e5, from the local Hugging Face cache only
    python3 $E --onnx DIR --out titles_minilm.npz        # all-MiniLM-L6-v2 as ONNX: exploratory, not the plan's encoder
    python3 $E --fake --out titles_fake.npz              # words hashed into 64 numbers, to try the code

Titles go in sorted, with underscores as spaces and, for e5, `query: ` in front of every
one, so that the distance is the same both ways. Nothing is downloaded.
--onnx needs onnxruntime and tokenizers before version 1.
"""

import argparse
import hashlib
import json
import os
import sys

import categories as C
import numpy as np

GRAPHS = "wide_enwiki,wide_simplewiki"
MODEL = "intfloat/e5-small-v2"
REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"


def e5(texts, batch):
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(C.REPO / "prototypes" / "gating_topk_coverage"))
    import topk_coverage
    encode, sha = topk_coverage.load_encoder(MODEL, REVISION)
    return encode(["query: " + t for t in texts], batch), {"encoder": MODEL, "revision": sha, "prefix": "query: "}


def fake(texts, batch):
    sys.path.insert(0, str(C.REPO / "prototypes" / "gating_topk_coverage"))
    import topk_coverage
    return topk_coverage.fake_embed(texts, 64), {"encoder": "fake", "revision": None, "prefix": ""}


def onnx(folder):
    def run(texts, batch):
        import onnxruntime
        import tokenizers
        with open(os.path.join(folder, "model.onnx"), "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        tok = tokenizers.Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        tok.enable_truncation(256)
        tok.enable_padding()
        model = onnxruntime.InferenceSession(os.path.join(folder, "model.onnx"), providers=["CPUExecutionProvider"])
        out = []
        for i in range(0, len(texts), batch):
            enc = tok.encode_batch(texts[i:i + batch])
            ids, mask = (np.array([getattr(e, a) for e in enc], dtype=np.int64) for a in ("ids", "attention_mask"))
            h = model.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            out.append((h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True))
        v = np.concatenate(out)
        return v / np.linalg.norm(v, axis=1, keepdims=True), {
            "encoder": "all-MiniLM-L6-v2, ONNX, mean pooled", "revision": f"model.onnx sha256 {sha}", "prefix": ""}
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=GRAPHS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--onnx", metavar="DIR", help="a folder with model.onnx and tokenizer.json")
    how.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    titles = sorted({t for name in args.data.split(",") for t in C.load(name).names})
    encode = fake if args.fake else onnx(args.onnx) if args.onnx else e5
    vectors, about = encode([t.replace("_", " ") for t in titles], args.batch)
    vectors = np.asarray(vectors, dtype=np.float32)
    about.update(titles=len(titles), numbers=int(vectors.shape[1]),
                 titles_sha256=hashlib.sha256("\n".join(titles).encode()).hexdigest(),
                 vectors_sha256=hashlib.sha256(vectors.tobytes()).hexdigest())
    np.savez_compressed(args.out, titles=np.array(titles), vectors=vectors, about=json.dumps(about))
    print(json.dumps(about))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A unit vector for each category title, for meaning_run.py. CPU only. From the repo root:

    E=examples/ptx_category_neighbours/encode_titles.py
    python3 $E --out titles_e5.npz                       # the pinned e5, from the local Hugging Face cache only
    python3 $E --onnx DIR --out titles_minilm.npz        # all-MiniLM-L6-v2 as ONNX: exploratory, not the plan's encoder
    python3 $E --fake --out titles_fake.npz              # words hashed into 64 numbers, to try the code

Titles go in sorted, with underscores as spaces and, for e5, `query: ` in front of every
one, so that the distance is the same both ways. Nothing is downloaded, no code from a
model's folder is run, and the GPU is hidden. --onnx needs onnxruntime and tokenizers
before version 1. The file says how it was made; ``load`` checks it before use.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import categories as C
import numpy as np

GRAPHS = ("wide_enwiki", "wide_simplewiki")
MODEL = "intfloat/e5-small-v2"
REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
PREFIX = "query: "
NUMBERS = 384


class BadTitles(ValueError):
    """The vectors are not what they say, or not what is needed."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def graph_hashes():
    return {name: digest((C.REPO / "data" / "benchmark" / name / "category_parent.tsv").read_bytes())
            for name in GRAPHS}


def git_head():
    """The commit, and whether a tracked file differs from it."""
    def git(*args):
        return subprocess.run(["git", "-C", str(C.REPO), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "changed_files": len(git("status", "--porcelain", "-uno").splitlines())}


def versions(*names):
    out = {"python": platform.python_version()}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def files_of(folder):
    """The SHA-256 of every file of a model, by its path in the folder."""
    return {str(p.relative_to(folder)): digest(p.read_bytes()) for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def all_titles():
    return sorted({t for name in GRAPHS for t in C.load(name).names})


def e5(texts, batch, at_once=None, files=None):
    """All in one call, or ``at_once`` texts at a time, saying after each how far it is. ``files`` are the
    hashes the model's files must have; they are looked at before it is loaded."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    folder = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    if os.path.basename(os.path.normpath(folder)) != REVISION:
        raise BadTitles("the local snapshot is not the pinned revision")
    if files is not None and files_of(folder) != files:
        raise BadTitles("the model's files are not those of the earlier run")
    model = SentenceTransformer(folder, device="cpu", trust_remote_code=False)
    devices = sorted({p.device.type for p in model.parameters()})
    if devices != ["cpu"]:
        raise BadTitles(f"the model is on {devices}, not on the CPU alone")
    out, start = [], time.perf_counter()
    for i in range(0, max(len(texts), 1), at_once or max(len(texts), 1)):
        some = [PREFIX + t for t in texts[i:i + (at_once or len(texts))]]
        out.append(model.encode(some, batch_size=batch, device="cpu", convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False))
        if at_once:
            print(f"  {i + len(some)} of {len(texts)} titles, {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
    return np.concatenate(out), {"encoder": MODEL, "revision": REVISION, "prefix": PREFIX, "device": "cpu", "files": files_of(folder),
               "versions": versions("numpy", "torch", "transformers", "sentence-transformers", "tokenizers")}


def fake(texts, batch):
    sys.path.insert(0, str(C.REPO / "prototypes" / "gating_topk_coverage"))
    import topk_coverage
    return topk_coverage.fake_embed(texts, 64), {"encoder": "fake", "revision": None, "prefix": "", "device": "cpu",
                                                 "files": {}, "versions": versions("numpy")}


def onnx(folder):
    def run(texts, batch):
        import onnxruntime
        import tokenizers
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
            "encoder": "all-MiniLM-L6-v2, ONNX, mean pooled", "revision": None, "prefix": "", "device": "cpu",
            "files": files_of(folder), "versions": versions("numpy", "onnxruntime", "tokenizers")}
    return run


def save(path, titles, vectors, about):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    about = {**about, "titles": len(titles), "numbers": int(vectors.shape[1]), "graphs": graph_hashes(),
             "titles_sha256": digest("\n".join(titles).encode()), "vectors_sha256": digest(vectors.tobytes())}
    np.savez_compressed(path, titles=np.array(titles), vectors=vectors, about=json.dumps(about))
    return about


def load(path, planned=False):
    """(titles, vectors, about), checked: the hashes, before anything is converted; the
    titles, which must be exactly the graphs'; the shape; and that every number is finite.
    ``planned`` also asks for the plan's encoder, revision, prefix and size, on the CPU,
    from an unchanged commit, and for vectors of length 1."""
    with np.load(path, allow_pickle=False) as z:
        titles, vectors, about = z["titles"].tolist(), z["vectors"], json.loads(str(z["about"]))

    def need(fine, why):
        if not fine:
            raise BadTitles(why)
    need(vectors.dtype == np.float32 and vectors.ndim == 2, "the vectors are not a table of 32-bit numbers")
    need(digest(np.ascontiguousarray(vectors).tobytes()) == about.get("vectors_sha256"), "the vectors were changed")
    need(digest("\n".join(titles).encode()) == about.get("titles_sha256"), "the titles were changed")
    need(vectors.shape == (len(titles), about.get("numbers")), "not one vector for each title")
    need(about.get("graphs") == graph_hashes(), "made from other graphs")
    need(titles == all_titles(), "not exactly the graphs' titles, sorted")
    need(np.isfinite(vectors).all(), "a number is not finite")
    if planned:
        for key, want in (("encoder", MODEL), ("revision", REVISION), ("prefix", PREFIX), ("numbers", NUMBERS),
                          ("device", "cpu")):
            need(about.get(key) == want, f"{key} is not the plan's")
        need(about.get("files"), "no record of the model's files")
        need(about.get("versions", {}).get("torch"), "no record of the versions")
        git = about.get("git", {})
        need(git.get("commit") and git.get("changed_files") == 0, "not made from a clean commit")
        need(abs(np.linalg.norm(vectors.astype(np.float64), axis=1) - 1).max() < 1e-3, "a vector's length is not 1")
    return titles, vectors, about


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--onnx", metavar="DIR", help="a folder with model.onnx and tokenizer.json")
    how.add_argument("--fake", action="store_true")
    args = ap.parse_args(argv)
    titles = all_titles()
    encode, which = (fake, "--fake") if args.fake else (onnx(args.onnx), "--onnx") if args.onnx else (e5, "")
    vectors, about = encode([t.replace("_", " ") for t in titles], args.batch)
    about.update(git=git_head(), command=f"encode_titles.py {which} --batch {args.batch}".replace("  ", " "))
    print(json.dumps(save(args.out, titles, vectors, about)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

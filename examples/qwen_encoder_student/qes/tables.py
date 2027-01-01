# SPDX-License-Identifier: MIT OR Apache-2.0
"""Frozen encoders and frozen-vector tables (#4478 `frozen_vector/2`).

A table is an fp32 [N, D] array plus a manifest: encoder name, weight
and tokenizer hashes, role, contract hash (which covers the centering
vector hash), hash of the ordered IDs and texts, model dtype, the
quantization field (proposal: "the table manifest gains a quantization
field"), truncation fraction, and the table's own hash. Tables are
stored as .npy (read with allow_pickle=False, so reading cannot run
code) plus a JSON manifest. Reading a table whose manifest disagrees
with what the caller expects fails.
"""

import json
from pathlib import Path

import numpy as np

from .common import sha256_array, sha256_json, write_json
from . import contract as C
from .models import load_model, load_tokenizer, resolve_source
from .quantize import quant_manifest


class FrozenEncoder:
    """One encoder under one contract, dtype and quantization."""

    def __init__(self, name, source_cfg, contract, dtype="fp32", quantization=None,
                 device="cpu", texts_for_tiny=(), cache_dir=None, encode_batch=64):
        import torch
        self.name = name
        self.encode_batch = int(encode_batch)   # texts per forward pass (no gradient)
        self.contract = contract
        self.dtype = dtype
        self.quantization = quant_manifest(quantization)
        self.device = torch.device(device)
        self.local, self.source = resolve_source(source_cfg, texts_for_tiny, cache_dir)
        self.tokenizer = load_tokenizer(self.local)
        self.model = load_model(self.local, dtype, quantization, self.device)
        hidden = self.model.config.hidden_size
        if hidden != contract.dim:
            raise ValueError(f"contract dim {contract.dim} != model hidden size {hidden}")
        self.attn_implementation = getattr(self.model.config, "_attn_implementation", None)
        self.centers = {}

    def release(self):
        """Drop the model (tables, hashes and centers stay) and free device memory."""
        import gc
        import torch
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # -- tokens and forward ------------------------------------------------
    def tokens(self, texts, role):
        return C.tokenize(self.contract, self.tokenizer, texts, role)

    def pooled(self, table, rows=None, batch_size=None, capture_absmax=False):
        """Raw pooled fp32 vectors (before centering/L2), no gradient."""
        import torch
        batch_size = batch_size or self.encode_batch
        rows = np.arange(len(table.ids)) if rows is None else np.asarray(rows)
        out, absmax, nonfinite = [], None, None
        with torch.no_grad():
            for s in range(0, len(rows), batch_size):
                r = rows[s:s + batch_size]
                ids, mask, pos = C.batch_tensors(self.contract, table, r, self.device)
                p, cap = C.forward_pooled(self.contract, self.model, ids, mask, pos,
                                          capture_absmax=capture_absmax)
                out.append(p.cpu().numpy().astype(np.float32))
                if capture_absmax:
                    absmax = cap.absmax if absmax is None else [max(a, b) for a, b in zip(absmax, cap.absmax)]
                    nonfinite = cap.nonfinite if nonfinite is None else [a or b for a, b in zip(nonfinite, cap.nonfinite)]
        vecs = np.concatenate(out) if out else np.zeros((0, self.contract.dim), np.float32)
        return vecs, {"absmax_per_layer": absmax, "nonfinite_per_layer": nonfinite}

    # -- centering ---------------------------------------------------------
    def fit_centering(self, texts_by_role):
        """One fixed mean vector per role, from training texts only.

        query: the train_query texts; document: the folder texts. Fixed at
        the base model's values for the rest of a run (also during tuning).
        """
        for role, texts in texts_by_role.items():
            raw, _ = self.pooled(self.tokens(texts, role))
            self.centers[role] = raw.astype(np.float64).mean(0).astype(np.float32)
        return self.centers

    def center_hashes(self):
        return {r: sha256_array(v) for r, v in sorted(self.centers.items())}

    def contract_hash(self):
        return self.contract.contract_hash(self.center_hashes())

    def normalize(self, raw, role):
        import torch
        center = self.centers.get(role)
        return C.normalize(self.contract, torch.as_tensor(raw), center).numpy()

    # -- tables ------------------------------------------------------------
    def table(self, ids, texts, role, dataset, batch_size=None):
        """`dataset`: {'sha256': fixture hash, 'visibility': ...} of the
        dataset the texts come from; written to the manifest so a public
        run can check every table came from the same public dataset."""
        tok = self.tokens(texts, role)
        raw, _ = self.pooled(tok, batch_size=batch_size)
        vecs = self.normalize(raw, role).astype(np.float32)
        manifest = {
            "encoder": self.name, "role": role,
            "dataset_sha256": dataset["sha256"], "dataset_visibility": dataset["visibility"],
            "weights_sha256": self.source["sha256"],
            "tokenizer_sha256": self.source["tokenizer_sha256"],
            "contract": self.contract.to_dict(),
            "contract_hash": self.contract_hash(),
            "centering_sha256": self.center_hashes().get(role),
            "ids_texts_sha256": sha256_json({"ids": list(ids), "texts": list(texts)}),
            "model_dtype": self.dtype, "vector_dtype": "float32",
            "quantization": self.quantization,
            "truncation_fraction": tok.truncation_fraction,
            "token_table_sha256": tok.table_hash(),
            "shape": list(vecs.shape),
            "sha256": sha256_array(vecs),
        }
        return FrozenTable(vecs, manifest)


class FrozenTable:
    def __init__(self, vectors, manifest):
        self.vectors = vectors
        self.manifest = manifest

    def manifest_hash(self):
        return sha256_json(self.manifest)

    def save(self, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.save(stem.with_suffix(".npy"), self.vectors, allow_pickle=False)
        write_json(stem.with_suffix(".manifest.json"), self.manifest)
        return stem


def load_table(stem, expect=None):
    stem = Path(stem)
    vecs = np.load(stem.with_suffix(".npy"), allow_pickle=False)
    manifest = json.loads(stem.with_suffix(".manifest.json").read_text())
    if sha256_array(vecs) != manifest["sha256"]:
        raise ValueError(f"{stem}: table hash does not match its manifest")
    for k, v in (expect or {}).items():
        if manifest.get(k) != v:
            raise ValueError(f"{stem}: manifest {k}={manifest.get(k)!r}, expected {v!r}")
    return FrozenTable(vecs, manifest)


def cosine_spread(vectors, max_pairs=20000, seed=0):
    """Mean and std of pairwise cosines between distinct rows (unit or not)."""
    v = np.asarray(vectors, dtype=np.float64)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    n = len(v)
    if n < 2:
        return {"mean": float("nan"), "std": float("nan"), "pairs": 0}
    iu = np.triu_indices(n, 1)
    if len(iu[0]) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(iu[0]), max_pairs, replace=False)
        iu = (iu[0][pick], iu[1][pick])
    c = (v[iu[0]] * v[iu[1]]).sum(1)
    return {"mean": float(c.mean()), "std": float(c.std()), "pairs": int(len(c))}

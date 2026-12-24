# SPDX-License-Identifier: MIT OR Apache-2.0
"""The sampler-only export (proposal, "Sampling in the tuned runner").

The [steps, B] int32 training-row sequence for a seed, written without a
training run and hashed. Rows index the TRAINING rows only (0 .. Q_train-1),
whole queries, with replacement (#4474's first `batch/1` rule).

PRNG. #4474's loop splits a JAX key each step and draws B rows on the
device; its exact draw (`jax.random` function, key-splitting order) is
not specified in #4474 yet ("The device step", step 1), so this export
cannot reproduce it. Implemented here: `numpy_pcg64`, NumPy's PCG64
seeded by the run seed, one `integers(0, Q, size=B)` call per step. The
PRNG name is part of the export and its hash. `jax_threefry` raises
NotImplementedError until #4474 fixes the draw.
"""

import json
from pathlib import Path

import numpy as np

from .common import sha256_array, sha256_json, write_json

PRNGS = ("numpy_pcg64", "jax_threefry")


def export_rows(seed, q_train, batch, steps, prng="numpy_pcg64"):
    if prng == "jax_threefry":
        raise NotImplementedError(
            "jax_threefry sampler: waits on #4474 (RESIDENT_TRAINING_LOOP_PROPOSAL.md, "
            "'The device step', step 1) to fix the key split and draw")
    if prng != "numpy_pcg64":
        raise ValueError(f"prng must be one of {PRNGS}")
    if q_train < 1 or batch < 1 or steps < 1:
        raise ValueError("need q_train, batch and steps >= 1")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    rows = np.empty((steps, batch), dtype=np.int32)
    for s in range(steps):
        rows[s] = rng.integers(0, q_train, size=batch)
    return rows


class SamplerExport:
    def __init__(self, rows, seed, q_train, prng, fixture_hash):
        rows = np.asarray(rows)
        if rows.dtype != np.int32 or rows.ndim != 2:
            raise TypeError("sampler export must be int32 [steps, B]")
        if rows.size and (rows.min() < 0 or rows.max() >= q_train):
            raise ValueError("sampler export indexes outside the training rows")
        self.rows, self.seed, self.q_train = rows, int(seed), int(q_train)
        self.prng, self.fixture_hash = prng, fixture_hash

    @property
    def steps(self):
        return self.rows.shape[0]

    @property
    def batch(self):
        return self.rows.shape[1]

    def meta(self):
        return {"seed": self.seed, "q_train": self.q_train, "prng": self.prng,
                "steps": self.steps, "batch": self.batch,
                "fixture_sha256": self.fixture_hash,
                "rows_sha256": sha256_array(self.rows)}

    def export_hash(self):
        return sha256_json(self.meta())

    def save(self, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.save(stem.with_suffix(".npy"), self.rows, allow_pickle=False)
        write_json(stem.with_suffix(".json"), dict(self.meta(), sha256=self.export_hash()))
        return stem

    @classmethod
    def load(cls, stem):
        stem = Path(stem)
        rows = np.load(stem.with_suffix(".npy"), allow_pickle=False)
        meta = json.loads(stem.with_suffix(".json").read_text())
        exp = cls(rows, meta["seed"], meta["q_train"], meta["prng"], meta["fixture_sha256"])
        if exp.export_hash() != meta["sha256"]:
            raise ValueError(f"{stem}: sampler export hash mismatch")
        return exp


def make_export(fixture, seed, batch, steps, prng="numpy_pcg64"):
    q_train = len(fixture.rows("train"))
    return SamplerExport(export_rows(seed, q_train, batch, steps, prng), seed, q_train,
                         prng, fixture.fixture_hash())

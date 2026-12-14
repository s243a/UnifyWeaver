# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fixtures, exact integer tree distances and the teacher.

A fixture is a forest of folders (title and contents text each), and
queries (text, true folder) split by the data provider into three
disjoint sets: train, validation and held-out (proposal, "Validation set
(new)"). The split is made here, before anything is uploaded, so it is
part of the fixture hash and the sampler indexes the training rows only.

Distances follow `anc_spec_dist/4` as #4474 describes it: roots are at
depth 0 under a virtual NONE, so a cross-tree pair is depth(A) +
depth(B) + 2. Distances stay int32 until divided by tau.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import sha256_json
from .privacy import VISIBILITIES, check_dataset_visibility

SPLITS = ("train", "validation", "heldout")


def chain(parents, v):
    out = [v]
    while v != 0:
        v = parents[v - 1]
        out.append(v)
    return out


def depths_of(parents):
    return [len(chain(parents, v)) - 2 for v in range(1, len(parents) + 1)]


def tree_dist(parents, a, b):
    """Exact hop count with NONE (0) as a virtual super-root."""
    ca, cb = chain(parents, a), chain(parents, b)
    shared = len(set(ca) & set(cb))
    return len(ca) + len(cb) - 2 * shared


def validate_forest(parents):
    for v, p in enumerate(parents, 1):
        if type(p) is not int or not 0 <= p < v:
            raise ValueError(f"folder {v}: parent {p!r} must be an int in [0, {v})")


@dataclass
class Fixture:
    parents: list                 # parents[v-1] is v's parent, 0 for a root
    folder_titles: list
    folder_contents: list
    query_ids: list
    query_texts: list
    true_folder: list             # folder id per query
    split: list                   # 'train' | 'validation' | 'heldout'
    visibility: str = "synthetic"   # 'synthetic' (generated) | 'public' | 'private'
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        validate_forest(self.parents)
        n = len(self.parents)
        if not (len(self.folder_titles) == len(self.folder_contents) == n):
            raise ValueError("one title and one contents text per folder")
        q = len(self.query_ids)
        if not (len(self.query_texts) == len(self.true_folder) == len(self.split) == q):
            raise ValueError("query fields differ in length")
        if len(set(self.query_ids)) != q:
            raise ValueError("query ids must be unique (a query in two splits is an error)")
        bad = [s for s in self.split if s not in SPLITS]
        if bad:
            raise ValueError(f"unknown split {bad[0]!r}")
        for g in self.true_folder:
            if not 1 <= g <= n:
                raise ValueError(f"true folder {g} is not a folder")

    @property
    def n_folders(self):
        return len(self.parents)

    def rows(self, split):
        """Global query rows of one split, in query order."""
        return np.array([i for i, s in enumerate(self.split) if s == split], dtype=np.int64)

    def candidates(self):
        """[Q, K] int32: every folder, in ID order (the demo's candidates/2)."""
        k = self.n_folders
        return np.tile(np.arange(1, k + 1, dtype=np.int32), (len(self.query_ids), 1))

    def distances(self):
        """[Q, K] int32 exact tree distance from each candidate to the true folder."""
        cands = self.candidates()
        out = np.zeros(cands.shape, dtype=np.int32)
        for i, g in enumerate(self.true_folder):
            for j, c in enumerate(cands[i]):
                out[i, j] = tree_dist(self.parents, int(c), int(g))
        if out.max() > np.iinfo(np.int32).max // 2:
            raise ValueError("distance range exceeds int32")
        return out

    def to_json(self):
        return {"visibility": self.visibility, "source": self.source,
                "folders": [{"id": v, "parent": p, "title": t, "contents": c}
                            for v, (p, t, c) in enumerate(
                                zip(self.parents, self.folder_titles, self.folder_contents), 1)],
                "queries": [{"id": i, "text": t, "true_folder": g, "split": s}
                            for i, t, g, s in zip(self.query_ids, self.query_texts,
                                                  self.true_folder, self.split)]}

    def fixture_hash(self):
        """Covers the tree, every text, the true folders and the three-way split."""
        return sha256_json(self.to_json())

    def dataset_ref(self):
        """What every derived table records: dataset hash and visibility."""
        return {"sha256": self.fixture_hash(), "visibility": self.visibility}

    def query_order(self):
        """Row index of every query per split (#4474's run-record field)."""
        return {s: self.rows(s).tolist() for s in SPLITS}


# --- synthetic data ----------------------------------------------------

_SYLL = ["ka", "lo", "mi", "ne", "ru", "ta", "vo", "zi", "pe", "su", "do", "fa",
         "gi", "ho", "ju", "be", "ci", "xo", "wa", "ye"]


def _word(rng):
    return "".join(rng.choice(_SYLL, size=int(rng.integers(2, 4))))


def synthetic_fixture(seed=7, folders=15, roots=2, max_depth=3, queries=36,
                      split=(0.5, 0.25, 0.25)):
    """Seeded synthetic forest and texts. No private data: all from the seed.

    A child folder's title reuses one of its parent's words, so nearby
    folders share words; a query reuses words of its true folder plus
    noise, sometimes as a URL-like string.
    """
    rng = np.random.default_rng(seed)
    parents, depth = [], []
    for v in range(1, folders + 1):
        if v <= roots:
            parents.append(0)
            depth.append(0)
            continue
        choices = [u for u in range(1, v) if depth[u - 1] < max_depth]
        p = int(rng.choice(choices))
        parents.append(p)
        depth.append(depth[p - 1] + 1)
    own = [[_word(rng) for _ in range(2)] for _ in range(folders)]
    titles, contents = [], []
    for v in range(1, folders + 1):
        p = parents[v - 1]
        inherited = [own[p - 1][int(rng.integers(0, 2))]] if p else []
        titles.append(" ".join(inherited + own[v - 1]))
        contents.append(" ".join(own[v - 1] + [_word(rng) for _ in range(3)]))
    qids, texts, truth, splits = [], [], [], []
    n_train = int(round(queries * split[0]))
    n_val = int(round(queries * split[1]))
    order = rng.permutation(queries)
    for i in range(queries):
        g = int(rng.integers(1, folders + 1))
        words = (titles[g - 1] + " " + contents[g - 1]).split()
        pick = list(rng.choice(words, size=min(3, len(words)), replace=False))
        pick.append(_word(rng))
        if rng.random() < 0.3:
            text = "https://example.org/" + "/".join(pick)
        else:
            text = " ".join(pick)
        rank = int(np.where(order == i)[0][0])
        s = "train" if rank < n_train else ("validation" if rank < n_train + n_val else "heldout")
        qids.append(f"q{i + 1}")
        texts.append(text)
        truth.append(g)
        splits.append(s)
    return Fixture(parents, titles, contents, qids, texts, truth, splits,
                   visibility="synthetic",
                   source={"generator": "qes.data.synthetic_fixture", "seed": seed,
                           "folders": folders, "roots": roots, "max_depth": max_depth,
                           "queries": queries, "split": list(split)})


def load_fixture_json(path):
    """A dataset file in Fixture.to_json() form.

    Its manifest field `visibility` ('public' or 'private') is required
    and is checked by the privacy guard before anything else is read.
    """
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    visibility = obj.get("visibility")
    check_dataset_visibility(visibility, path)
    if visibility not in VISIBILITIES:
        raise ValueError(f"{path}: manifest field visibility must be one of "
                         f"{VISIBILITIES}, got {visibility!r}")
    folders = sorted(obj["folders"], key=lambda f: f["id"])
    if [f["id"] for f in folders] != list(range(1, len(folders) + 1)):
        raise ValueError("folder ids must be 1..N")
    qs = obj["queries"]
    return Fixture([f["parent"] for f in folders], [f["title"] for f in folders],
                   [f.get("contents", f["title"]) for f in folders],
                   [q["id"] for q in qs], [q["text"] for q in qs],
                   [q["true_folder"] for q in qs], [q["split"] for q in qs],
                   visibility=visibility, source=obj.get("source", {"file": str(path)}))


def fixture_from_config(cfg, data_path=None):
    """`data:` section of a phase config; `data_path` (the --data flag)
    overrides `data.path` and implies kind json."""
    cfg = dict(cfg or {"kind": "synthetic"})
    if data_path:
        cfg = {"kind": "json", "path": data_path}
    kind = cfg.get("kind", "synthetic")
    if kind == "synthetic":
        opts = {k: v for k, v in cfg.items() if k != "kind"}
        if "split" in opts:
            opts["split"] = tuple(opts["split"])
        return synthetic_fixture(**opts)
    if kind == "json":
        if not cfg.get("path"):
            raise ValueError("data.kind json needs data.path (or --data)")
        return load_fixture_json(cfg["path"])
    raise ValueError(f"unknown data kind {kind!r}")


def teacher_log_probs(dist, tau):
    """log_softmax(-d / tau) in float64; d stays an integer until here."""
    d = np.asarray(dist)
    if d.dtype.kind not in "iu":
        raise TypeError("teacher distances must be integers")
    z = -d.astype(np.float64) / float(tau)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

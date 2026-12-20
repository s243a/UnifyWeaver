#!/usr/bin/env python3
"""Top-k coverage of recorded filings in a Pearltrees RDF export (counts only).

Question (PyroLogi proposals/gating/three_valued_gating_logic.md, step 1): for each
bookmark, does the folder it was filed in land in the ranker's top 10 or top 50?
The answer calibrates set statements such as "the right folder is likely on page 1".

Ranker: frozen e5 cosine, ``query: <bookmark title>`` against ``passage: <folder
title>`` over EVERY folder in the export (the structural catalog, no filtering by
bookmark counts). Defaults to intfloat/e5-small-v2, the deployed filing baseline
(prototypes/mu_cosine/mu_attention.py E5_MODEL); pass --model to add others.

Ground truth is the recorded destination (the bookmark's parentTree), graded by
exact folder id. A title-equivalent sensitivity grade (best rank over folders that
share the true folder's normalised title) is reported beside it.

Hop distance is measured on the principal hierarchy built from RefPearls (one
parent per non-root folder), between the ranker's top-1 folder and the true folder.

PRIVACY: the output holds aggregate counts only. No title, URL, id, account field,
or per-bookmark row is written or printed. The export itself must stay off GitHub.

  HF_HUB_OFFLINE=1 python3 topk_coverage.py EXPORT.rdf --out coverage.json \
      --model intfloat/e5-small-v2 --model intfloat/e5-base-v2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

KS = (1, 5, 10, 20, 50, 100)
HOP_BUCKETS = ("0", "1", "2", "3", "4", "5+", "unjoined")
SCORE_BINS = 10  # deciles of the top-1 cosine, for later verdict calibration

RDF_RES = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ref(el) -> str | None:
    return el.get(RDF_RES) or (el.text or "").strip() or None


def parse_export(path: str):
    """Return (folders, bookmarks, parent).

    folders:   {tree_uri: title}
    bookmarks: [(title, tree_uri)] for PagePearls whose parentTree is a known folder
    parent:    {child_tree_uri: parent_tree_uri} from RefPearls (principal hierarchy)
    """
    folders: dict[str, str] = {}
    pages: list[tuple[str, str]] = []
    refs: list[tuple[str, str]] = []
    for _ev, el in ET.iterparse(path, events=("end",)):
        kind = _local(el.tag)
        if kind not in ("Tree", "PagePearl", "RefPearl"):
            continue
        fields: dict[str, str | None] = {}
        for c in el:
            name = _local(c.tag)
            if name == "title":
                fields["title"] = (c.text or "").strip()
            elif name in ("parentTree", "seeAlso"):
                fields[name] = _ref(c)
        if kind == "Tree":
            folders[el.get(RDF_ABOUT)] = fields.get("title") or ""
        elif kind == "PagePearl" and fields.get("parentTree"):
            pages.append((fields.get("title") or "", fields["parentTree"]))
        elif kind == "RefPearl" and fields.get("parentTree") and fields.get("seeAlso"):
            refs.append((fields["seeAlso"], fields["parentTree"]))
        el.clear()
    parent: dict[str, str] = {}
    for child, par in refs:
        if child in folders and par in folders and child != par:
            parent.setdefault(child, par)  # first RefPearl wins; exports hold one per child
    bookmarks = [(t, f) for t, f in pages if f in folders]
    return folders, bookmarks, parent


class Tree:
    """Undirected hop distance on a forest given by child -> parent."""

    def __init__(self, nodes, parent):
        self.parent = parent
        self.depth: dict[str, int] = {}
        self.root: dict[str, str] = {}
        for n in nodes:
            self._resolve(n)

    def _resolve(self, n):
        chain = []
        seen = set()
        cur = n
        while cur not in self.depth and cur in self.parent and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = self.parent[cur]
        if cur not in self.depth:  # a root, or a cycle cut at cur
            self.depth[cur] = 0
            self.root[cur] = cur
        d, r = self.depth[cur], self.root[cur]
        for node in reversed(chain):
            d += 1
            self.depth[node] = d
            self.root[node] = r

    def dist(self, a, b):
        if self.root[a] != self.root[b]:
            return None
        da, db = self.depth[a], self.depth[b]
        hops = 0
        while da > db:
            a, da, hops = self.parent[a], da - 1, hops + 1
        while db > da:
            b, db, hops = self.parent[b], db - 1, hops + 1
        while a != b:
            a, b, hops = self.parent[a], self.parent[b], hops + 2
        return hops


def norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().casefold()


def hop_bucket(h):
    if h is None:
        return "unjoined"
    return str(h) if h < 5 else "5+"


def embed(model_name, texts, batch_size):
    if model_name.startswith("fake:"):
        return fake_embed(texts, int(model_name.split(":", 1)[1] or 64))
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def fake_embed(texts, dim):
    """Deterministic bag-of-words hashing encoder, for tests without model weights."""
    import hashlib

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        body = t.split(": ", 1)[-1]
        for w in re.findall(r"\w+", body.lower()):
            h = int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little")
            out[i, h % dim] += 1.0
    n = np.linalg.norm(out, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return out / n


def measure(folders, bookmarks, parent, model_name, batch_size=256, chunk=1024):
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    f_titles = [folders[f] for f in f_ids]
    titled = [(t, f) for t, f in bookmarks if t.strip()]
    n_untitled = len(bookmarks) - len(titled)

    P = embed(model_name, ["passage: " + t for t in f_titles], batch_size)
    Q = embed(model_name, ["query: " + t for t, _ in titled], batch_size)

    # folders sharing a normalised title, for the title-equivalent grade
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(f_titles):
        groups.setdefault(norm_title(t), []).append(i)

    tree = Tree(f_ids, parent)
    true_idx = np.array([f_index[f] for _, f in titled], dtype=np.int64)
    n = len(titled)
    rank_exact = np.empty(n, dtype=np.int64)
    rank_title = np.empty(n, dtype=np.int64)
    top1 = np.empty(n, dtype=np.int64)
    top1_score = np.empty(n, dtype=np.float32)
    within2_of_top10 = np.zeros(n, dtype=bool)

    for s in range(0, n, chunk):
        S = Q[s:s + chunk] @ P.T  # [b, F]
        order = np.argsort(-S, axis=1, kind="stable")
        pos = np.empty_like(order)
        rows = np.arange(order.shape[0])[:, None]
        pos[rows, order] = np.arange(order.shape[1])[None, :]
        for j in range(order.shape[0]):
            i = s + j
            t = true_idx[i]
            rank_exact[i] = pos[j, t] + 1
            same = groups[norm_title(f_titles[t])]
            rank_title[i] = pos[j, same].min() + 1
            top1[i] = order[j, 0]
            top1_score[i] = S[j, order[j, 0]]
            for c in order[j, :10]:
                h = tree.dist(f_ids[c], f_ids[t])
                if h is not None and h <= 2:
                    within2_of_top10[i] = True
                    break

    hops = Counter()
    for i in range(n):
        hops[hop_bucket(tree.dist(f_ids[top1[i]], f_ids[true_idx[i]]))] += 1

    def topk(ranks):
        return {str(k): int((ranks <= k).sum()) for k in KS}

    # top-1 score deciles: hit counts per band (edges are cosine values, not data)
    edges = np.quantile(top1_score, np.linspace(0, 1, SCORE_BINS + 1)) if n else []
    bands = []
    for b in range(SCORE_BINS if n else 0):
        lo, hi = edges[b], edges[b + 1]
        m = (top1_score >= lo) & ((top1_score <= hi) if b == SCORE_BINS - 1 else (top1_score < hi))
        r = rank_exact[m]
        bands.append({
            "top1_cos_lo": round(float(lo), 4), "top1_cos_hi": round(float(hi), 4),
            "n": int(m.sum()), "hit_at": topk(r),
        })

    return {
        "model": model_name,
        "queries": n,
        "untitled_bookmarks_skipped": n_untitled,
        "hit_at_exact": topk(rank_exact),
        "hit_at_title_equivalent": topk(rank_title),
        "median_rank_exact": float(np.median(rank_exact)) if n else None,
        "top1_to_true_hops": {b: int(hops.get(b, 0)) for b in HOP_BUCKETS},
        "true_within_2_hops_of_any_top10": int(within2_of_top10.sum()),
        "by_top1_score_decile": bands,
    }


def summary(folders, bookmarks, parent):
    roots = sum(1 for f in folders if f not in parent)
    titles = Counter(norm_title(t) for t in folders.values())
    return {
        "folders": len(folders),
        "bookmarks_in_known_folders": len(bookmarks),
        "hierarchy_edges": len(parent),
        "roots": roots,
        "folders_sharing_a_title": int(sum(c for c in titles.values() if c > 1)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="Pearltrees RDF export (stays local)")
    ap.add_argument("--model", action="append", default=None,
                    help="encoder id, repeatable; 'fake:DIM' for a weightless test encoder")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", default=None, help="write the counts JSON here")
    args = ap.parse_args(argv)
    models = args.model or ["intfloat/e5-small-v2"]

    folders, bookmarks, parent = parse_export(args.export)
    report = {"catalog": summary(folders, bookmarks, parent), "ks": list(KS), "results": []}
    for m in models:
        print(f"[topk_coverage] encoding with {m} ...", file=sys.stderr)
        report["results"].append(measure(folders, bookmarks, parent, m, args.batch_size))
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

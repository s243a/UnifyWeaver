#!/usr/bin/env python3
"""Top-k coverage of recorded filings in a Pearltrees RDF export (counts only).

Question (PyroLogi proposals/gating/three_valued_gating_logic.md, step 1): for each
bookmark, does the folder it was filed in land in the ranker's top 10 or top 50?
The answer calibrates set statements such as "the right folder is likely on page 1".

Ranker: frozen e5 cosine, ``query: <bookmark title>`` against ``passage: <folder
title>`` over EVERY folder in the export (the structural catalog, no filtering by
bookmark counts). Defaults to intfloat/e5-small-v2, the deployed filing baseline
(prototypes/mu_cosine/mu_attention.py E5_MODEL); pass --model to add others.

The unit is a PagePearl placement (one bookmark in one folder), not a unique
bookmark: a URL filed in two folders is two placements. Ground truth is the
recorded destination (the placement's parentTree), graded by exact folder id. A
title-equivalent grade (best rank over folders that share the true folder's
normalised title) is a sensitivity check only. Excluded placements and repeated
URLs are counted and reported; hits on placements whose URL occurs once are
reported beside the totals (occurrences counted over every PagePearl).

Hop distance is measured on the principal hierarchy built from RefPearls,
between the ranker's top-1 folder and the true folder. The hierarchy is checked
first: a folder with RefPearls from two different parents, or on a parent cycle,
loses its parent edge, and it and its descendants are marked unverified. Rows
whose true or top-1 folder is unverified are left out of the hop metrics and
counted.

PRIVACY: the output holds aggregate counts only. No title, URL, id, account field,
or per-bookmark row is written or printed. The export itself must stay off GitHub.

  HF_HUB_OFFLINE=1 python3 topk_coverage.py EXPORT.rdf --out coverage.json \
      --model intfloat/e5-small-v2 --model intfloat/e5-base-v2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import folder_keywords as fk  # noqa: E402

KS = (1, 5, 10, 20, 50, 100)
HOP_BUCKETS = ("0", "1", "2", "3", "4", "5+", "unjoined")
SCORE_BINS = 10  # deciles of the top-1 cosine, for later verdict calibration

RDF_RES = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
RDF_ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ref(el) -> str | None:
    return el.get(RDF_RES) or (el.text or "").strip() or None


def norm_url(u: str | None) -> str | None:
    if not u:
        return None
    u = u.strip().split("#", 1)[0].casefold()
    return u[:-1] if u.endswith("/") else u


def parse_export(path: str):
    """Return (folders, bookmarks, parent, audit).

    folders:   {tree_uri: title}
    bookmarks: [(title, tree_uri, norm_url)] for PagePearls whose parentTree is a
               known folder
    parent:    {child_tree_uri: parent_tree_uri} from RefPearls, only for folders
               with exactly one parent and not on a cycle
    audit:     counts of what was excluded or doubtful (no titles or ids)
    """
    folders: dict[str, str] = {}
    pages: list[tuple[str, str | None, str | None]] = []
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
            elif name == "identifier":
                fields["identifier"] = (c.text or "").strip() or _ref(c)
            elif name in ("parentTree", "seeAlso"):
                fields[name] = _ref(c)
        if kind == "Tree":
            folders[el.get(RDF_ABOUT)] = fields.get("title") or ""
        elif kind == "PagePearl":
            pages.append((fields.get("title") or "", fields.get("parentTree"),
                          norm_url(fields.get("identifier"))))
        elif kind == "RefPearl" and fields.get("parentTree") and fields.get("seeAlso"):
            refs.append((fields["seeAlso"], fields["parentTree"]))
        el.clear()

    parent, h_audit = build_hierarchy(folders, refs)

    bookmarks = [(t, f, u) for t, f, u in pages if f in folders]
    urls = Counter(u for _, _, u in bookmarks if u)
    url_folder = Counter((u, f) for _, f, u in bookmarks if u)
    audit = {
        "_url_counts": Counter(u for _, _, u in pages if u),
        "pagepearls": len(pages),
        "excluded_no_parent_tree": sum(1 for _, f, _ in pages if not f),
        "excluded_parent_not_in_export": sum(1 for _, f, _ in pages if f and f not in folders),
        "eligible_placements": len(bookmarks),
        "placements_without_url": sum(1 for _, _, u in bookmarks if not u),
        "unique_urls": len(urls),
        "urls_placed_more_than_once": sum(1 for c in urls.values() if c > 1),
        "placements_of_repeated_urls": sum(c for c in urls.values() if c > 1),
        "repeat_placements_in_same_folder": sum(c - 1 for c in url_folder.values() if c > 1),
        **h_audit,
    }
    return folders, bookmarks, parent, audit


def build_hierarchy(folders, refs):
    """Principal hierarchy from RefPearls, with conflicts and cycles removed.

    Returns (parent, audit). parent maps a child to its parent only when the
    child has exactly one distinct parent folder and is not on a cycle.
    """
    parents: dict[str, set[str]] = {}
    refs_outside = self_refs = 0
    for child, par in refs:
        if child not in folders or par not in folders:
            refs_outside += 1
            continue
        if child == par:
            self_refs += 1
            continue
        parents.setdefault(child, set()).add(par)
    conflicting = {c for c, ps in parents.items() if len(ps) > 1}
    parent = {c: next(iter(ps)) for c, ps in parents.items() if len(ps) == 1}

    # nodes on a cycle of the single-parent graph
    on_cycle: set[str] = set()
    state: dict[str, int] = {}
    for start in parent:
        path, cur = [], start
        while cur in parent and cur not in state:
            state[cur] = 1
            path.append(cur)
            cur = parent[cur]
        if cur in state and state[cur] == 1:
            on_cycle.update(path[path.index(cur):])
        for n in path:
            state[n] = 2
    for n in on_cycle:
        parent.pop(n, None)

    audit = {
        "refpearls": len(refs),
        "refpearls_to_folders_outside_export": refs_outside,
        "refpearls_self_parent": self_refs,
        "folders_with_conflicting_parents": len(conflicting),
        "folders_on_parent_cycles": len(on_cycle),
        "hierarchy_edges_kept": len(parent),
    }
    return parent, {**audit, "_doubtful": conflicting | on_cycle}


class Tree:
    """Undirected hop distance on a forest given by child -> parent.

    ``doubtful`` folders (conflicting parents, cycles) and all their
    descendants are marked unverified in ``self.verified``.
    """

    def __init__(self, nodes, parent, doubtful=()):
        self.parent = parent
        self.depth: dict[str, int] = {}
        self.root: dict[str, str] = {}
        for n in nodes:
            self._resolve(n)
        self.verified = {n: True for n in nodes}
        for n in nodes:
            cur = n
            while True:
                if cur in doubtful:
                    self.verified[n] = False
                    break
                if cur not in parent:
                    break
                cur = parent[cur]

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


def load_encoder(model_name, revision=None):
    """Resolve the immutable snapshot first, then load the encoder from it.

    Returns (encode, sha): one encoder used for folder titles and queries
    alike, and the Hub commit of the snapshot it was loaded from.
    """
    if model_name.startswith("fake:"):
        dim = int(model_name.split(":", 1)[1] or 64)
        return (lambda texts, batch_size: fake_embed(texts, dim)), None
    import os

    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = snapshot_download(model_name, revision=revision, local_files_only=True)
    sha = os.path.basename(os.path.normpath(path))
    if revision and len(revision) == 40 and revision != sha:
        raise SystemExit(f"snapshot {sha} does not match pinned revision {revision}")
    model = SentenceTransformer(path)

    def encode(texts, batch_size):
        return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                            normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)

    return encode, sha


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


def measure(folders, bookmarks, parent, model_name, batch_size=256, chunk=1024,
            doubtful=(), revision=None, url_counts=None):
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    f_titles = [folders[f] for f in f_ids]
    titled = [(t, f, u) for t, f, u in bookmarks if t.strip()]
    n_untitled = len(bookmarks) - len(titled)
    # URL occurrences across every PagePearl in the export, not only the
    # titled, eligible rows
    url_count = url_counts if url_counts is not None else Counter(u for _, _, u in bookmarks if u)
    single_url = np.array([bool(u) and url_count[u] == 1 for _, _, u in titled], dtype=bool)

    encode, sha = load_encoder(model_name, revision)
    P = encode(["passage: " + t for t in f_titles], batch_size)
    Q = encode(["query: " + t for t, _, _ in titled], batch_size)

    # folders sharing a normalised title, for the title-equivalent grade
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(f_titles):
        groups.setdefault(norm_title(t), []).append(i)
    # an empty title shares nothing: exact-id credit only
    group_of = [groups[norm_title(t)] if norm_title(t) else [i] for i, t in enumerate(f_titles)]

    tree = Tree(f_ids, parent, doubtful)
    verified = np.array([tree.verified[f] for f in f_ids], dtype=bool)
    true_idx = np.array([f_index[f] for _, f, _ in titled], dtype=np.int64)
    n = len(titled)
    rank_exact = np.empty(n, dtype=np.int64)
    rank_title = np.empty(n, dtype=np.int64)
    top1 = np.empty(n, dtype=np.int64)
    top1_score = np.empty(n, dtype=np.float32)
    within2_of_top10 = np.zeros(n, dtype=bool)
    hop_ok = np.zeros(n, dtype=bool)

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
            same = group_of[t]
            rank_title[i] = pos[j, same].min() + 1
            top1[i] = order[j, 0]
            top1_score[i] = S[j, order[j, 0]]
            if not verified[t]:
                continue
            hop_ok[i] = verified[order[j, 0]]
            for c in order[j, :10]:
                if not verified[c]:
                    continue
                h = tree.dist(f_ids[c], f_ids[t])
                if h is not None and h <= 2:
                    within2_of_top10[i] = True
                    break

    hops = Counter()
    for i in np.flatnonzero(hop_ok):
        hops[hop_bucket(tree.dist(f_ids[top1[i]], f_ids[true_idx[i]]))] += 1
    true_verified = verified[true_idx]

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
        "revision": sha,
        "placements": n,
        "untitled_placements_skipped": n_untitled,
        "hit_at_exact": topk(rank_exact),
        "hit_at_title_equivalent_sensitivity": topk(rank_title),
        "median_rank_exact": float(np.median(rank_exact)) if n else None,
        "placements_whose_url_occurs_once_in_export": int(single_url.sum()),
        "hit_at_exact_url_once_in_export": topk(rank_exact[single_url]),
        "hop_rows": int(hop_ok.sum()),
        "hop_rows_left_out_unverified_folder": int(n - hop_ok.sum()),
        "top1_to_true_hops": {b: int(hops.get(b, 0)) for b in HOP_BUCKETS},
        "rows_with_verified_true_folder": int(true_verified.sum()),
        "true_within_2_hops_of_any_verified_top10": int(within2_of_top10.sum()),
        "by_top1_score_decile": bands,
    }


MISSING = -3.0  # score of a folder with no bookmark left after masking: ranked last
UNSCORABLE = np.iinfo(np.int64).max  # rank of an answer with no cloud: never a hit
FOLDER_REPS = ("title", "cloud_mask_own", "cloud_mask_url", "title_plus_cloud_mask_url")
KEYWORD_REP = "cloud_mask_url_keywords"
KEYWORD_WEIGHT = 0.25  # the scorer's default (CLI); the confirmatory keyword test's weight


def check_keyword_weight(w):
    """A keyword weight must be a finite number >= 0 (0 switches keywords off)."""
    w = float(w)
    if not math.isfinite(w) or w < 0:
        raise ValueError(f"keyword weight must be finite and >= 0, got {w!r}")
    return w


def _keyword_weight_arg(text):
    try:
        return check_keyword_weight(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def measure_folder_reps(folders, bookmarks, model_name, batch_size=256, chunk=1024,
                        revision=None, url_counts=None, return_ranks=False,
                        parent=None, keyword_weight=0.0):
    """Compare folder representations on the same placements (counts only).

    title                      cosine to the folder title (the main measure)
    cloud_mask_own             cosine to the folder's title cloud: the mean of the
                               ``passage:`` embeddings of the titles of the bookmarks
                               filed in it, leaving out the placement being ranked
    cloud_mask_url             the same, but every placement of the ranked
                               bookmark's URL is left out of every folder, so a
                               bookmark filed twice cannot find itself
    title_plus_cloud_mask_url  mean of the title cosine and the cloud_mask_url
                               cosine; title alone where the folder has no cloud

    A folder with nothing left in its cloud scores MISSING: it is ranked below
    every folder that has a cloud, and when it is the answer the placement is
    unscorable (rank UNSCORABLE), a miss at every k. Grades:
    exact folder id; title-equivalent and any-home (any folder holding the same
    URL, counted over every eligible placement, untitled ones too) are
    sensitivity checks. Only titled placements are queries or build clouds.

    With keyword_weight w > 0 (it needs parent) one more rep is measured:

    cloud_mask_url_keywords    unit(unit(cloud_mask_url) + w * unit(e5(T))), where T
                               is folder_keywords' "title | path | top-15 keywords";
                               T alone where the folder has no cloud left. T of every
                               folder holding the ranked bookmark's URL is rebuilt
                               without those placements' titles, so a bookmark's own
                               words never reach its answer folder

    The masking is not strict leave-one-out. Document frequencies (IDF) come from
    all titles being scored, the ranked bookmark's included, so it can still change
    which terms make another folder's top 15 and their order; and a duplicate of its
    title under another URL, or the folder and path names, can still carry its words.
    That is a transductive approximation, fine for this retrospective CLI but not a
    reproduction of the confirmatory test, which built T from retained titles only.
    A strictly held-out evaluation would freeze IDF on the retained corpus.

    Masked T strings are built once per (URL, folder), or per placement for a
    bookmark with no URL, and each distinct string is encoded once.

    With w = 0 that rep is not measured and every other rep is the #4547 one (the
    output still gains a "keywords" metadata block, so it is not byte-identical).
    """
    keyword_weight = check_keyword_weight(keyword_weight)
    kw = keyword_weight > 0
    if kw and parent is None:
        raise ValueError("keyword_weight > 0 needs parent for the folder paths")
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    f_titles = [folders[f] for f in f_ids]
    titled = [(t, f, u) for t, f, u in bookmarks if t.strip()]
    n, nf = len(titled), len(f_ids)
    url_count = url_counts if url_counts is not None else Counter(u for _, _, u in bookmarks if u)
    single_url = np.array([bool(u) and url_count[u] == 1 for _, _, u in titled], dtype=bool)

    encode, sha = load_encoder(model_name, revision)
    P = encode(["passage: " + t for t in f_titles], batch_size)
    Q = encode(["query: " + t for t, _, _ in titled], batch_size)
    D = encode(["passage: " + t for t, _, _ in titled], batch_size)  # cloud members

    true_idx = np.array([f_index[f] for _, f, _ in titled], dtype=np.int64)
    S = np.zeros((nf, D.shape[1]), dtype=np.float64)
    np.add.at(S, true_idx, D.astype(np.float64))
    members = np.bincount(true_idx, minlength=nf)

    by_url: dict[str, list[int]] = {}
    for i, (_, _, u) in enumerate(titled):
        if u:
            by_url.setdefault(u, []).append(i)
    # any-home labels come from every eligible placement, untitled ones too: an
    # untitled placement still records a genuine home for that URL
    url_homes: dict[str, set[int]] = {}
    for _, f, u in bookmarks:
        if u:
            url_homes.setdefault(u, set()).add(f_index[f])
    homes = [sorted(url_homes[u] | {true_idx[i]}) if u else [true_idx[i]]
             for i, (_, _, u) in enumerate(titled)]

    groups: dict[str, list[int]] = {}
    for i, t in enumerate(f_titles):
        groups.setdefault(norm_title(t), []).append(i)
    group_of = [groups[norm_title(t)] if norm_title(t) else [i] for i, t in enumerate(f_titles)]

    def unit(M):
        nrm = np.linalg.norm(M, axis=-1, keepdims=True)
        return np.where(nrm > 0, M / np.where(nrm > 0, nrm, 1.0), 0.0)

    C = unit(S)
    has = members > 0
    reps = FOLDER_REPS + ((KEYWORD_REP,) if kw else ())
    ranks = {m: {g: np.empty(n, dtype=np.int64) for g in ("exact", "title", "home")}
             for m in reps}
    if kw:
        titles_by = {}
        for t, f, _ in titled:
            titles_by.setdefault(f, []).append(t)
        t_strings, dfc, ndoc = fk.folder_texts(f_ids, folders, parent, titles_by)
        # T of each folder holding a query's URL, without that URL's placements: one
        # string per (URL, folder), or per placement with no URL; every distinct
        # string, full or masked, is encoded once
        paths = {f: " > ".join(folders[x] for x in fk.ancestors(f, parent)) for f in f_ids}
        rows_of = {}
        for q, f in enumerate(true_idx):
            rows_of.setdefault(int(f), []).append(q)
        text_row = {}
        all_texts = []

        def row_of(txt):
            if txt not in text_row:
                text_row[txt] = len(all_texts)
                all_texts.append(txt)
            return text_row[txt]

        full_row = [row_of(t) for t in t_strings]
        mask_of = {}   # query i -> its mask key; key -> {folder: text row}
        masked_row = {}
        for i, (_, _, u) in enumerate(titled):
            key = ("url", u) if u else ("own", i)
            mask_of[i] = key
            if key in masked_row:
                continue
            same = (by_url.get(u) if u else None) or [i]
            masked_row[key] = {}
            for f in sorted({int(true_idx[q]) for q in same}):
                gone = {q for q in same if true_idx[q] == f}
                left = [titled[q][0] for q in rows_of[f] if q not in gone]
                masked_row[key][f] = row_of(
                    fk.folder_text(folders[f_ids[f]], paths[f_ids[f]], left, dfc, ndoc))
        TA = unit(encode(all_texts, batch_size).astype(np.float64))
        T = TA[full_row]
        V = np.stack([fk.mix(C[k] if has[k] else None, T[k], keyword_weight) for k in range(nf)])
        kw_counts = {"t_strings": len(t_strings),
                     "masked_keys": len(masked_row),
                     "masked_strings": sum(len(v) for v in masked_row.values()),
                     "distinct_strings_encoded": len(all_texts)}
    no_cloud_own = 0
    no_cloud_url = 0

    for s0 in range(0, n, chunk):
        idx = np.arange(s0, min(n, s0 + chunk))
        Qb = Q[idx].astype(np.float64)
        st = (Q[idx] @ P.T).astype(np.float64)  # same float32 scores as measure()
        base = Qb @ C.T
        base[:, ~has] = MISSING
        sc_own = base.copy()
        sc_url = base.copy()
        for j, i in enumerate(idx):
            # own placement out of its own folder
            t = true_idx[i]
            k = members[t] - 1
            if k > 0:
                sc_own[j, t] = Qb[j] @ unit(S[t] - D[i])
            else:
                sc_own[j, t] = MISSING
                no_cloud_own += 1
            # every placement of this URL out of every folder
            same = by_url.get(titled[i][2]) if titled[i][2] else None
            same = same or [i]
            drop: dict[int, np.ndarray] = {}
            cnt: dict[int, int] = {}
            for q in same:
                f = true_idx[q]
                drop[f] = drop.get(f, 0) + D[q]
                cnt[f] = cnt.get(f, 0) + 1
            for f, v in drop.items():
                if members[f] - cnt[f] > 0:
                    sc_url[j, f] = Qb[j] @ unit(S[f] - v)
                else:
                    sc_url[j, f] = MISSING
            if members[t] - cnt[t] <= 0:
                no_cloud_url += 1
        cloud_ok = sc_url > MISSING
        sc_mix = np.where(cloud_ok, 0.5 * (st + sc_url), st)
        scored = [("title", st), ("cloud_mask_own", sc_own),
                  ("cloud_mask_url", sc_url), ("title_plus_cloud_mask_url", sc_mix)]
        if kw:
            sc_kw = Qb @ V.T
            for j, i in enumerate(idx):
                same = (by_url.get(titled[i][2]) if titled[i][2] else None) or [i]
                for f, r in masked_row[mask_of[i]].items():
                    left = members[f] - sum(1 for q in same if true_idx[q] == f)
                    cloud = unit(S[f] - sum(D[q] for q in same if true_idx[q] == f)) if left > 0 else None
                    sc_kw[j, f] = Qb[j] @ fk.mix(cloud, TA[r], keyword_weight)
            scored.append((KEYWORD_REP, sc_kw))
        for m, sc in scored:
            order = np.argsort(-sc, axis=1, kind="stable")
            pos = np.empty_like(order)
            rows = np.arange(order.shape[0])[:, None]
            pos[rows, order] = np.arange(nf)[None, :]
            # a folder with no cloud carries no evidence: if it is the answer it
            # is unscorable, never a hit at any k (UNSCORABLE exceeds every k)
            rk = np.where(sc <= MISSING, UNSCORABLE, pos + 1)
            for j, i in enumerate(idx):
                t = true_idx[i]
                ranks[m]["exact"][i] = rk[j, t]
                ranks[m]["title"][i] = rk[j, group_of[t]].min()
                ranks[m]["home"][i] = rk[j, homes[i]].min()

    def topk(r):
        return {str(k): int((r <= k).sum()) for k in KS}

    def median_rank(r, nf):
        # None when the median falls among unscorable answers: the sentinel
        # counts as a miss, it is not a rank to report
        if not len(r):
            return None
        med = float(np.median(r.astype(np.float64)))
        return med if med <= nf else None

    out = {
        "model": model_name,
        "revision": sha,
        "placements": n,
        "placements_whose_url_occurs_once_in_export": int(single_url.sum()),
        "placements_alone_in_their_folder": int(no_cloud_own),
        "placements_whose_folder_has_no_cloud_after_url_mask": int(no_cloud_url),
        "folders_with_no_titled_bookmark": int((~has).sum()),
        "keywords": {"weight": float(keyword_weight),
                     "measured": bool(kw),
                     "rep": KEYWORD_REP if kw else None,
                     "extraction_version": fk.EXTRACTION_VERSION,
                     "extraction_sha256": fk.extraction_sha256(),
                     "extraction_source_digests": fk.SOURCE_DIGESTS,
                     "n_kw": fk.N_KW,
                     "encoder": model_name,
                     "encoder_revision": sha,
                     "idf": "transductive: all titles being scored",
                     "encode_counts": kw_counts if kw else None},
        "reps": {},
    }
    for m in reps:
        r = ranks[m]
        out["reps"][m] = {
            "hit_at_exact": topk(r["exact"]),
            "median_rank_exact": median_rank(r["exact"], nf),
            "hit_at_exact_url_once_in_export": topk(r["exact"][single_url]),
            "hit_at_title_equivalent_sensitivity": topk(r["title"]),
            "hit_at_any_home_sensitivity": topk(r["home"]),
        }
    if return_ranks:  # tests only; never written to the report
        return out, ranks
    return out


def summary(folders, bookmarks, parent, audit):
    roots = sum(1 for f in folders if f not in parent)
    titles = Counter(norm_title(t) for t in folders.values())
    tree = Tree(sorted(folders), parent, audit["_doubtful"])
    return {
        "folders": len(folders),
        "roots": roots,
        "folders_sharing_a_title": int(sum(c for c in titles.values() if c > 1)),
        "unverified_folders": sum(1 for v in tree.verified.values() if not v),
        **{k: v for k, v in audit.items() if not k.startswith("_")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="Pearltrees RDF export (stays local)")
    ap.add_argument("--model", action="append", default=None,
                    help="encoder id, repeatable; 'fake:DIM' for a weightless test encoder")
    ap.add_argument("--revision", action="append", default=None,
                    help="pin a Hub commit per --model, in the same order")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", default=None, help="write the counts JSON here")
    ap.add_argument("--folder-reps", action="store_true",
                    help="also compare folder title vs title cloud (counts only)")
    ap.add_argument("--keyword-weight", type=_keyword_weight_arg, default=KEYWORD_WEIGHT,
                    help="weight w of the folder keyword vector in the title cloud, "
                         "unit(unit(cloud) + w * unit(e5(T))); 0 switches keywords off "
                         f"(default {KEYWORD_WEIGHT})")
    args = ap.parse_args(argv)
    models = args.model or ["intfloat/e5-small-v2"]

    revisions = args.revision or [None] * len(models)
    if len(revisions) != len(models):
        ap.error("give one --revision per --model, or none")

    folders, bookmarks, parent, audit = parse_export(args.export)
    report = {"catalog": summary(folders, bookmarks, parent, audit),
              "unit": "PagePearl placement (one bookmark in one folder)",
              "ks": list(KS), "results": []}
    for m, rev in zip(models, revisions):
        print(f"[topk_coverage] encoding with {m} ...", file=sys.stderr)
        report["results"].append(measure(folders, bookmarks, parent, m, args.batch_size,
                                         doubtful=audit["_doubtful"], revision=rev,
                                         url_counts=audit["_url_counts"]))
    if args.folder_reps:
        report["folder_reps"] = []
        for m, rev in zip(models, revisions):
            print(f"[topk_coverage] title cloud with {m} ...", file=sys.stderr)
            report["folder_reps"].append(measure_folder_reps(
                folders, bookmarks, m, args.batch_size, revision=rev,
                url_counts=audit["_url_counts"], parent=parent,
                keyword_weight=args.keyword_weight))
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare two ways of spreading weight around the true folder. No training.

  teacher   softmax(-hops / T) over all folders: the sweep's soft target.
  leaky     g (L + g I)^-1 e_s on the undirected folder tree, unit edges,
            source s = the true folder. L is the tree's Laplacian and g the
            leak. The columns of L + g I each sum to g, so g times the
            solution sums to 1 and is a distribution over folders. This is
            the "leaky" problem of prototypes/tree_distance_potentials
            (#4471, #4472), solved here with SciPy.

Both are compared by what they do on the actual tree, per test item:
the share of weight within r hops of the true folder. Reach (weight
beyond a radius) and solver cost (time, iterations) are reported
separately.

For each teacher temperature the leak whose within-r shares are closest
is found on a fine grid. For those pairs the script reports:
  solve cost  sparse LU factor and per-source solve; Jacobi-preconditioned
              conjugate gradient to relative residual 1e-5 (the stopping
              rule of #4472), iterations and time per source
  as ranker   the student's probabilities are spread over the tree with
              each kernel, score'(f) = sum_f' q(f') P(f | source f'), and
              the true folder is re-ranked. Checkpoints are not retrained.

--edge-weights gloss repeats the leaky spread with a conductance per
edge in place of unit edges: floor + the TF-IDF cosine between the
parent's and the child's WordNet text (lemmas and gloss), scaled to a
mean of 1. The text overlap is lexical and does not use the student's
encoder. It is compared with the unit-edge spread at the same leak.

--all-hypernyms adds the parallel-path split. The fixture is a tree: it
keeps each synset's first hypernym only, and the hop teacher and every
"within r hops" radius use that tree. With this flag the leaky spread
is also solved on the graph with every hypernym edge between folders
("all hypernyms"), where a folder can be reached by more than one
route. Test items are split into single-path and multi-path (the item,
its folder or an ancestor has a second hypernym inside the set), and
recall is reported for each group.

--missed lists test items whose true folder is not in the first 120,
with the hop distance from the model's top picks to the true folder.
"""
import argparse
import glob
import json
import os
import time

import collections
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import model
from analyze_recall import N_MAX, first_n
from build_data import definition, load_nouns
from sweep import hop_table

jax.config.update("jax_platform_name", "cpu")
RADII = (0, 1, 2, 3, 5)
MATCH_ON = (1, 2, 3, 5)
HITS = (1, 10, 50, 120)


def gloss_similarity(syn, folder_ids, child, parent):
    """TF-IDF cosine of the WordNet text of child[i] and parent[i], per edge."""
    docs = []
    for f in folder_ids:
        words, gloss, _ = syn[str(f)]
        docs.append(collections.Counter(re.findall(r"[a-z]+", (" ".join(words) + " " + gloss).lower())))
    df = collections.Counter(w for d in docs for w in d)
    idf = {w: math.log(len(docs) / c) for w, c in df.items()}
    vecs = [{w: c * idf[w] for w, c in d.items()} for d in docs]
    norm = [math.sqrt(sum(v * v for v in d.values())) or 1.0 for d in vecs]
    return np.array([sum(v * vecs[p].get(w, 0.0) for w, v in vecs[c].items())
                     / (norm[c] * norm[p]) for c, p in zip(child, parent)])


def laplacian(parent, conductance=None, extra=None, extra_conductance=None):
    """Tree edges child f >= 1 to parent[f], plus optional extra (child, parent) edges."""
    child = np.arange(1, len(parent))
    par = parent[1:]
    n = len(parent)
    w = np.ones(len(child)) if conductance is None else conductance
    if extra is not None and len(extra):
        child = np.concatenate([child, extra[:, 0]])
        par = np.concatenate([par, extra[:, 1]])
        w = np.concatenate([w, np.ones(len(extra)) if extra_conductance is None
                            else extra_conductance])
    adj = sp.coo_matrix((w, (child, par)), shape=(n, n))
    adj = (adj + adj.T).tocsc()
    return sp.diags(np.asarray(adj.sum(0)).ravel()) - adj


def teacher_rows(hops_rows, t):
    z = -hops_rows.astype(np.float64) / t
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def leaky_rows(lap, g, sources):
    """Rows g (L + g I)^-1 e_s for each source s. The matrix is symmetric."""
    lu = spla.splu((lap + g * sp.identity(lap.shape[0])).tocsc())
    rhs = np.zeros((lap.shape[0], len(sources)))
    rhs[sources, np.arange(len(sources))] = g
    return lu.solve(rhs).T


def shares(p, hops_rows):
    """[items, len(RADII)] weight within r hops; and the mean hops."""
    within = np.stack([(p * (hops_rows <= r)).sum(1) for r in RADII], 1)
    return within, (p * hops_rows).sum(1)


def mean_ci(x, idx):
    """Mean over items and a 95% interval from the resampled item sets idx."""
    b = x[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return dict(value=np.atleast_1d(x.mean(0)).tolist(), lo=np.atleast_1d(lo).tolist(),
                hi=np.atleast_1d(hi).tolist())


def cg_cost(lap, g, sources):
    a = (lap + g * sp.identity(lap.shape[0])).tocsr()
    inv_diag = 1.0 / a.diagonal()
    pre = spla.LinearOperator(a.shape, matvec=lambda v: inv_diag * v)
    iters, t0 = [], time.perf_counter()
    for s in sources:
        b = np.zeros(a.shape[0])
        b[s] = g
        count = [0]
        spla.cg(a, b, rtol=1e-5, maxiter=20000, M=pre,
                callback=lambda _: count.__setitem__(0, count[0] + 1))
        iters.append(count[0])
    secs = (time.perf_counter() - t0) / len(sources)
    return dict(cg_iterations_median=float(np.median(iters)),
                cg_iterations_max=int(max(iters)), cg_ms_per_source=1e3 * secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 1, 2, 4, 6])
    ap.add_argument("--leaks", type=float, nargs="+",
                    default=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30])
    ap.add_argument("--ckpt-dir", help="checkpoints for the ranker and --missed")
    ap.add_argument("--patterns", nargs="*",
                    default=["h0_k0_lam0.0_s*.npz", "h64_k12_lam1.0_s*.npz"])
    ap.add_argument("--edge-weights", choices=["gloss"],
                    help="also run the leaky spread with a conductance per edge")
    ap.add_argument("--edge-floor", type=float, default=0.1)
    ap.add_argument("--all-hypernyms", action="store_true",
                    help="also solve on the graph with every hypernym edge, and "
                         "split recall by single-path and multi-path items")
    ap.add_argument("--ranker-temperatures", type=float, nargs="*",
                    help="matched pairs to use as rankers (default: all)")
    ap.add_argument("--missed", type=int, default=0, help="list this many missed items")
    ap.add_argument("--wordnet-noun", help="data.noun, for the names in --missed")
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    n = len(z["q_vec"])
    perm = np.random.default_rng(0).permutation(n)          # sweep.py's split
    te = perm[int(0.8 * n) + int(0.1 * n):]
    g_true = z["true_folder"][te]
    t0 = time.perf_counter()
    hops = hop_table(z["parent"], z["depth"])
    hop_table_secs = time.perf_counter() - t0
    hr = hops[g_true].astype(np.int64)                      # [items, folders]
    lap = laplacian(z["parent"])
    n_f = lap.shape[0]
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    src, inverse = np.unique(g_true, return_inverse=True)

    def describe(p):
        within, mean_hops = shares(p, hr)
        return dict(within=mean_ci(within, idx), mean_hops=mean_ci(mean_hops, idx))

    out = dict(test_items=len(te), folders=n_f, radii=RADII, resamples=a.resamples,
               distinct_true_folders=len(src))
    out["teacher"] = [dict(temperature=t, **describe(teacher_rows(hr, t)))
                      for t in a.temperatures]
    out["leaky"] = [dict(leak=g, **describe(leaky_rows(lap, g, src)[inverse]))
                    for g in a.leaks]

    # ---- the closest leak for each temperature ----
    col = [RADII.index(r) for r in MATCH_ON]
    grid = np.logspace(-3, 2, 101)
    grid_within = np.stack([shares(leaky_rows(lap, g, src)[inverse], hr)[0].mean(0)
                            for g in grid])
    sample = np.random.default_rng(1).choice(src, 50, replace=False)
    pairs = []
    for row in out["teacher"]:
        t = row["temperature"]
        want = np.array(row["within"]["value"])
        gap = np.abs(grid_within[:, col] - want[col]).max(1)
        g = float(grid[gap.argmin()])
        t1 = time.perf_counter()
        teacher_rows(hops[sample].astype(np.int64), t)
        teacher_ms = 1e3 * (time.perf_counter() - t1) / len(sample)
        t1 = time.perf_counter()
        lu = spla.splu((lap + g * sp.identity(n_f)).tocsc())
        factor_ms = 1e3 * (time.perf_counter() - t1)
        rhs = np.zeros((n_f, len(sample)))
        rhs[sample, np.arange(len(sample))] = g
        t1 = time.perf_counter()
        lu.solve(rhs)
        lu_ms = 1e3 * (time.perf_counter() - t1) / len(sample)
        pairs.append(dict(temperature=t, leak=g, largest_share_gap=float(gap.min()),
                          leaky=describe(leaky_rows(lap, g, src)[inverse]),
                          teacher_ms_per_source=teacher_ms, lu_factor_ms=factor_ms,
                          lu_solve_ms_per_source=lu_ms, **cg_cost(lap, g, sample)))
    out["matched"] = pairs

    # ---- a conductance per edge, at the same leaks ----
    syn = load_nouns(a.wordnet_noun) if a.wordnet_noun else None
    extra, multi = None, None
    if a.all_hypernyms:
        row = {str(f): i for i, f in enumerate(z["folder_id"])}
        members = set(row) | {str(x) for x in z["query_id"]}
        extra = np.array([(row[f], row[h]) for f in row for h in syn[f][2][1:]
                          if h in row and row[h] != z["parent"][row[f]]]).reshape(-1, 2)
        second = np.zeros(n_f, bool)            # folder has a second hypernym in the set
        second[extra[:, 0]] = True
        on_path = second.copy()                 # ... or an ancestor has (BFS order)
        for f in range(1, n_f):
            on_path[f] |= on_path[z["parent"][f]]
        own = np.array([sum(h in row for h in syn[str(x)][2]) > 1 for x in z["query_id"][te]])
        multi = own | on_path[g_true]
        # Distinct upward routes from a folder to the root in the all-hypernyms graph.
        ups = collections.defaultdict(list)
        for c, p in extra:
            ups[c].append(p)
        routes = {0: 1}

        def count(f):
            stack = [f]
            while stack:
                x = stack[-1]
                todo = [p for p in [z["parent"][x]] + ups[x] if p not in routes]
                if todo:
                    stack.extend(todo)
                else:
                    routes[x] = sum(routes[p] for p in [z["parent"][x]] + ups[x])
                    stack.pop()
            return routes[f]
        item_routes = np.array([sum(count(row[h]) for h in syn[str(x)][2] if h in row)
                                for x in z["query_id"][te]])
        assert ((item_routes > 1) == multi).all()
        out["parallel_paths"] = dict(
            synsets=len(members),
            synsets_with_more_than_one_hypernym=sum(len(syn[m][2]) > 1 for m in members),
            synsets_with_more_than_one_hypernym_in_the_set=sum(
                sum(h in members for h in syn[m][2]) > 1 for m in members),
            folders_with_a_second_hypernym_folder=int(second.sum()),
            extra_edges=len(extra),
            test_items=len(te), test_items_multi_path=int(multi.sum()),
            routes_to_root_percentiles_multi_path=np.percentile(
                item_routes[multi], [25, 50, 75, 95, 100]).tolist(),
            test_items_with_two_parent_folders=int(own.sum()),
            test_items_under_a_multi_parent_folder=int(on_path[g_true].sum()))
    lap_dag = laplacian(z["parent"], extra=extra) if extra is not None else None
    dag = [dict(temperature=p["temperature"], leak=p["leak"],
                **describe(leaky_rows(lap_dag, p["leak"], src)[inverse]),
                **cg_cost(lap_dag, p["leak"], sample)) for p in pairs] if extra is not None else []
    out["all_hypernyms"] = dag

    lap_w, lap_dag_w, weighted = None, None, []
    if a.edge_weights:
        tree_child = np.arange(1, n_f)
        sim = gloss_similarity(syn, z["folder_id"], tree_child, z["parent"][1:])
        scale = 1.0 / (a.edge_floor + sim).mean()
        cond = scale * (a.edge_floor + sim)
        lap_w = laplacian(z["parent"], cond)
        if extra is not None:
            lap_dag_w = laplacian(z["parent"], cond, extra, scale * (a.edge_floor + gloss_similarity(
                syn, z["folder_id"], extra[:, 0], extra[:, 1])))
        pct = [5, 25, 50, 75, 95]
        out["edge_weights"] = dict(
            source="TF-IDF cosine of WordNet lemmas and gloss, parent vs child",
            floor=a.edge_floor, similarity_percentiles=np.percentile(sim, pct).tolist(),
            share_of_edges_with_zero_similarity=float((sim == 0).mean()),
            conductance_percentiles=np.percentile(cond, pct).tolist(), percentiles=pct)
        for p in pairs:
            weighted.append(dict(temperature=p["temperature"], leak=p["leak"],
                                 **describe(leaky_rows(lap_w, p["leak"], src)[inverse]),
                                 **cg_cost(lap_w, p["leak"], sample)))
    out["weighted"] = weighted
    out["hop_table_secs"] = hop_table_secs
    out["cg_by_leak"] = [dict(leak=g, **cg_cost(lap, g, sample[:20])) for g in a.leaks]

    # ---- the spread as a ranker over the student's probabilities ----
    title = jnp.asarray(z["title_vec"])
    q = z["q_vec"][te]
    ckpts = {}
    if a.ckpt_dir:
        for pat in a.patterns:
            for path in sorted(glob.glob(os.path.join(a.ckpt_dir, pat))):
                d = np.load(path)
                params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
                k = int(os.path.basename(path).split("_")[1][1:])
                s = np.concatenate([np.asarray(model.logits(params, q[i:i + 512], title, k))
                                    for i in range(0, len(q), 512)]).astype(np.float64)
                ckpts.setdefault(pat.split("_lam")[0], []).append(s)

    def ranks(score):
        own = score[np.arange(len(g_true)), g_true][:, None]
        ahead = (score > own) | ((score == own) & (np.arange(n_f)[None, :] < g_true[:, None]))
        return 1 + ahead.sum(1)

    def recall_row(rank_by_seed):
        clipped = np.minimum(np.stack(rank_by_seed), N_MAX + 1)          # [seeds, items]
        curve = lambda ix: np.mean([np.cumsum(np.bincount(c[ix], minlength=N_MAX + 2)
                                              [1:N_MAX + 1]) / len(ix) for c in clipped], 0)
        point = curve(np.arange(len(g_true)))
        boot = np.stack([curve(ix) for ix in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        cap = lambda v: None if v > N_MAX else int(v)
        return dict(curve=point, boot=boot,
                    reliable_n90=cap(first_n(lo, 0.9)), n90=cap(first_n(point, 0.9)),
                    n50=cap(first_n(point, 0.5)),
                    **{f"hit@{c}": dict(value=float(point[c - 1]), lo=float(lo[c - 1]),
                                        hi=float(hi[c - 1])) for c in HITS})

    def group_stats(hit, ref, mask, rng):
        """Mean of hit on the items in mask, and hit minus ref, with intervals."""
        h, d = hit[mask], hit[mask] - ref[mask]
        ix = rng.integers(0, len(h), (a.resamples, len(h)))
        ci = lambda x: [float(v) for v in np.percentile(x[ix].mean(1), [2.5, 97.5])]
        return dict(value=float(h.mean()), ci95=ci(h), minus_ref=float(d.mean()), minus_ref_ci95=ci(d))

    ranker, split = [], []
    if ckpts:
        kernels = [("none", None)]
        for p in pairs:
            if a.ranker_temperatures and p["temperature"] not in a.ranker_temperatures:
                continue
            kernels.append((f"teacher T={p['temperature']:g}",
                            teacher_rows(hops.astype(np.int64), p["temperature"])))
            kernels.append((f"leaky g={p['leak']:.3g}",
                            leaky_rows(lap, p["leak"], np.arange(n_f))))
            if lap_w is not None:
                kernels.append((f"gloss-weighted g={p['leak']:.3g}",
                                leaky_rows(lap_w, p["leak"], np.arange(n_f))))
            if lap_dag is not None:
                kernels.append((f"all-hypernyms g={p['leak']:.3g}",
                                leaky_rows(lap_dag, p["leak"], np.arange(n_f))))
            if lap_dag_w is not None:
                kernels.append((f"all-hypernyms gloss-weighted g={p['leak']:.3g}",
                                leaky_rows(lap_dag_w, p["leak"], np.arange(n_f))))
        for name, scores in ckpts.items():
            base, uniform = None, None
            for kname, kern in kernels:
                by_seed = []
                for s in scores:
                    prob = np.exp(s - s.max(1, keepdims=True))
                    prob /= prob.sum(1, keepdims=True)
                    by_seed.append(ranks(prob if kern is None else prob @ kern))
                r = recall_row(by_seed)
                if kern is None:
                    base = r
                if multi is not None:
                    hit = {c: np.mean([rk <= c for rk in by_seed], 0) for c in (10, 50, 120)}
                    if kern is None:
                        base_hit = hit
                    if kname.startswith("leaky"):
                        tree_hit = hit
                    if kname.startswith("gloss"):
                        tree_w_hit = hit
                    ref, ref_name = base_hit, "none"
                    if kname.startswith("all-hypernyms gloss"):
                        ref, ref_name = tree_w_hit, "same kernel on the tree"
                    elif kname.startswith("all-hypernyms"):
                        ref, ref_name = tree_hit, "same kernel on the tree"
                    rng = np.random.default_rng(0)
                    split.append(dict(checkpoint=name, kernel=kname, reference=ref_name, **{
                        grp: {f"hit@{c}": group_stats(hit[c], ref[c], m, rng) for c in hit}
                        for grp, m in (("single_path", ~multi), ("multi_path", multi))}))
                diffs = {}
                if kname.startswith("leaky"):
                    uniform = r
                if kname.startswith("gloss"):          # against unit edges, same leak
                    for c in (10, 50, 120):
                        d = r["boot"][:, c - 1] - uniform["boot"][:, c - 1]
                        diffs[f"hit@{c}_minus_unit_edges"] = dict(
                            value=float(r["curve"][c - 1] - uniform["curve"][c - 1]),
                            lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
                for c in (50, 120):
                    d = r["boot"][:, c - 1] - base["boot"][:, c - 1]
                    diffs[f"hit@{c}_minus_none"] = dict(
                        value=float(r["curve"][c - 1] - base["curve"][c - 1]),
                        lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
                ranker.append(dict(checkpoint=name, kernel=kname, **diffs,
                                   **{k: v for k, v in r.items() if k not in ("curve", "boot")}))
    out["ranker"] = ranker
    out["ranker_split"] = split

    # ---- a sample of the items still missed at 120 ----
    missed = None
    if a.missed and "h64_k12" in ckpts:
        s = ckpts["h64_k12"][0]
        rank = ranks(s)
        top = np.argsort(-s, axis=1)[:, :3]
        top_hops = hops[g_true[:, None], top]                     # [items, 3]
        miss = np.flatnonzero(rank > 120)
        nearest10 = hops[g_true[:, None], np.argsort(-s, axis=1)[:, :10]].min(1)
        summary = dict(
            missed=len(miss), items=len(rank),
            top_pick_hops_missed=np.percentile(top_hops[miss, 0], [10, 25, 50, 75, 90]).tolist(),
            top_pick_hops_found=np.percentile(top_hops[rank <= 120, 0],
                                              [10, 25, 50, 75, 90]).tolist(),
            missed_with_a_top10_pick_within_2_hops=float((nearest10[miss] <= 2).mean()),
            missed_with_a_top10_pick_within_4_hops=float((nearest10[miss] <= 4).mean()),
            missed_true_folder_depth_median=float(np.median(z["depth"][g_true[miss]])),
            found_true_folder_depth_median=float(np.median(z["depth"][g_true[rank <= 120]])))
        rows = []
        if a.wordnet_noun:
            fname = lambda f: ", ".join(syn[str(z["folder_id"][f])][0])
            pick = np.random.default_rng(0).choice(miss, min(a.missed, len(miss)), replace=False)
            for i in sorted(pick, key=lambda i: rank[i]):
                w, gloss, _ = syn[str(z["query_id"][te[i]])]
                rows.append(dict(item=", ".join(w) + ": " + definition(gloss),
                                 true_folder=fname(g_true[i]), rank=int(rank[i]),
                                 picks=[dict(folder=fname(f), hops=int(h))
                                        for f, h in zip(top[i], top_hops[i])]))
        missed = dict(checkpoint="h64_k12, seed 1", summary=summary, sample=rows)
    out["missed_at_120"] = missed
    json.dump(out, open(a.out, "w"), indent=1, default=float)

    # ---- Markdown ----
    def cells(d):
        return " | ".join(f"{100 * v:.1f}" for v in d["within"]["value"]) + \
            f" | {d['mean_hops']['value'][0]:.2f}"
    head = "On the true folder | " + " | ".join(f"Within {r}" for r in RADII[1:]) + " | Mean hops |"
    print(f"{len(te)} test items, {len(src)} distinct true folders, {n_f} folders\n")
    print("Share of weight within r hops of the true folder, %:\n")
    print("| Teacher temperature | " + head)
    print("| --- |" + " --- |" * (len(RADII) + 1))
    for r in out["teacher"]:
        print(f"| {r['temperature']:g} | {cells(r)} |")
    print("\n| Leak g | " + head)
    print("| --- |" + " --- |" * (len(RADII) + 1))
    for r in out["leaky"]:
        print(f"| {r['leak']:g} | {cells(r)} |")
    width = max(max(h - l for l, h in zip(r["within"]["lo"], r["within"]["hi"]))
                for r in out["teacher"] + out["leaky"])
    print(f"\nWidest 95% interval on any share above: {100 * width:.2f} points.")
    print("\nClosest leak for each temperature (largest gap over within 1, 2, 3, 5):\n")
    print("| Temperature | Leak | Largest gap, points | Teacher: within 1 / 2 / 3 / 5 | "
          "Leaky: within 1 / 2 / 3 / 5 | Mean hops, teacher / leaky |")
    print("| --- | --- | --- | --- | --- | --- |")
    f4 = lambda d: " / ".join(f"{100 * d['within']['value'][c]:.1f}" for c in col)
    for tr, p in zip(out["teacher"], pairs):
        print(f"| {p['temperature']:g} | {p['leak']:.3g} | {100 * p['largest_share_gap']:.1f} | "
              f"{f4(tr)} | {f4(p['leaky'])} | {tr['mean_hops']['value'][0]:.2f} / "
              f"{p['leaky']['mean_hops']['value'][0]:.2f} |")
    print(f"\nSolve cost (hop table for all pairs, once: {hop_table_secs:.1f} s):\n")
    print("| Temperature | Leak | Teacher row from the hop table, ms | LU factor, ms | "
          "LU solve per source, ms | CG iterations, median (max) | CG per source, ms |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for p in pairs:
        print(f"| {p['temperature']:g} | {p['leak']:.3g} | {p['teacher_ms_per_source']:.3f} | "
              f"{p['lu_factor_ms']:.1f} | {p['lu_solve_ms_per_source']:.3f} | "
              f"{p['cg_iterations_median']:.0f} ({p['cg_iterations_max']}) | "
              f"{p['cg_ms_per_source']:.2f} |")
    print("\n| Leak g | CG iterations, median (max) | CG per source, ms |")
    print("| --- | --- | --- |")
    for r in out["cg_by_leak"]:
        print(f"| {r['leak']:g} | {r['cg_iterations_median']:.0f} ({r['cg_iterations_max']}) | "
              f"{r['cg_ms_per_source']:.2f} |")
    if weighted:
        e = out["edge_weights"]
        print(f"\nConductance per edge from gloss overlap (floor {e['floor']}, mean 1). "
              f"Percentiles 5/25/50/75/95 of the similarity: "
              + " / ".join(f"{x:.2f}" for x in e["similarity_percentiles"])
              + "; of the conductance: " + " / ".join(f"{x:.2f}" for x in e["conductance_percentiles"])
              + f"; edges with no shared word: {100 * e['share_of_edges_with_zero_similarity']:.0f}%\n")
        print("| Leak | Edges | " + head + " CG iterations, median (max) | CG per source, ms |")
        print("| --- | --- |" + " --- |" * (len(RADII) + 3))
        for p, w in zip(pairs, weighted):
            print(f"| {p['leak']:.3g} | unit | {cells(p['leaky'])} | "
                  f"{p['cg_iterations_median']:.0f} ({p['cg_iterations_max']}) | {p['cg_ms_per_source']:.2f} |")
            print(f"| {w['leak']:.3g} | gloss-weighted | {cells(w)} | "
                  f"{w['cg_iterations_median']:.0f} ({w['cg_iterations_max']}) | {w['cg_ms_per_source']:.2f} |")
    if dag:
        c = out["parallel_paths"]
        print(f"\nParallel paths: {c['synsets_with_more_than_one_hypernym']} of {c['synsets']} "
              f"synsets have more than one hypernym, "
              f"{c['synsets_with_more_than_one_hypernym_in_the_set']} with two or more inside the "
              f"set; {c['folders_with_a_second_hypernym_folder']} folders have a second parent "
              f"folder ({c['extra_edges']} extra edges). Test items: {c['test_items_multi_path']} "
              f"of {c['test_items']} are multi-path ({c['test_items_with_two_parent_folders']} "
              f"have two parent folders themselves, {c['test_items_under_a_multi_parent_folder']} "
              "sit under a folder with two). Routes from a multi-path item to the root, "
              "percentiles 25/50/75/95/max: "
              + " / ".join(f"{x:.0f}" for x in c["routes_to_root_percentiles_multi_path"]) + ".\n")
        print("| Leak | Graph | " + head + " CG iterations, median (max) | CG per source, ms |")
        print("| --- | --- |" + " --- |" * (len(RADII) + 3))
        for p, w in zip(pairs, dag):
            print(f"| {p['leak']:.3g} | tree | {cells(p['leaky'])} | "
                  f"{p['cg_iterations_median']:.0f} ({p['cg_iterations_max']}) | {p['cg_ms_per_source']:.2f} |")
            print(f"| {w['leak']:.3g} | all hypernyms | {cells(w)} | "
                  f"{w['cg_iterations_median']:.0f} ({w['cg_iterations_max']}) | {w['cg_ms_per_source']:.2f} |")
    if ranker:
        num = lambda v: f">{N_MAX}" if v is None else str(v)
        pc = lambda d: f"{100 * d['value']:.1f}"
        dd = lambda d: f"{100 * d['value']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"
        print("\nStudent probabilities spread over the tree, then re-ranked:\n")
        print("| Checkpoint | Kernel | " + " | ".join(f"hit@{c}" for c in HITS)
              + " | List size for reliable 90% | hit@50 minus none | hit@120 minus none |")
        print("| --- | --- |" + " --- |" * (len(HITS) + 3))
        for r in ranker:
            print(f"| {r['checkpoint']} | {r['kernel']} | "
                  + " | ".join(pc(r[f"hit@{c}"]) for c in HITS)
                  + f" | {num(r['reliable_n90'])} | {dd(r['hit@50_minus_none'])} | "
                  f"{dd(r['hit@120_minus_none'])} |")
        if weighted:
            print("\nGloss-weighted minus unit edges at the same leak, points [95% interval]:\n")
            print("| Checkpoint | Leak | hit@10 | hit@50 | hit@120 |")
            print("| --- | --- | --- | --- | --- |")
            for r in ranker:
                if r["kernel"].startswith("gloss"):
                    print(f"| {r['checkpoint']} | {r['kernel'].split('=')[1]} | "
                          + " | ".join(dd(r[f"hit@{c}_minus_unit_edges"]) for c in (10, 50, 120)) + " |")
    if split:
        g = lambda d: (f"{100 * d['value']:.1f} ({100 * d['minus_ref']:+.1f} "
                       f"[{100 * d['minus_ref_ci95'][0]:+.1f}, {100 * d['minus_ref_ci95'][1]:+.1f}])")
        print(f"\nRecall by group: {int((~multi).sum())} single-path and {int(multi.sum())} "
              "multi-path test items. In brackets: difference from the reference, points "
              "[95% interval].\n")
        print("| Checkpoint | Kernel | Reference | Single: hit@10 | hit@50 | hit@120 | "
              "Multi: hit@10 | hit@50 | hit@120 |")
        print("| --- | --- | --- |" + " --- |" * 6)
        for r in split:
            print(f"| {r['checkpoint']} | {r['kernel']} | {r['reference']} | "
                  + " | ".join(g(r[grp][f"hit@{c}"]) for grp in ("single_path", "multi_path")
                               for c in (10, 50, 120)) + " |")
    if missed:
        s = missed["summary"]
        print(f"\nMissed at 120 ({missed['checkpoint']}): {s['missed']} of {s['items']} items.")
        print("  hops from the top pick to the true folder, percentiles 10/25/50/75/90:")
        print("    missed:", s["top_pick_hops_missed"], " found:", s["top_pick_hops_found"])
        print(f"  missed items with a top-10 pick within 2 hops: "
              f"{100 * s['missed_with_a_top10_pick_within_2_hops']:.0f}%, within 4 hops: "
              f"{100 * s['missed_with_a_top10_pick_within_4_hops']:.0f}%")
        print(f"  median depth of the true folder: missed "
              f"{s['missed_true_folder_depth_median']:.0f}, found "
              f"{s['found_true_folder_depth_median']:.0f}")
        for r in missed["sample"]:
            print(f"\n- **{r['item']}**\n  - true folder: {r['true_folder']} (rank {r['rank']})")
            print("  - top picks: " + "; ".join(f"{p['folder']} ({p['hops']} hops)"
                                                for p in r["picks"]))


if __name__ == "__main__":
    main()

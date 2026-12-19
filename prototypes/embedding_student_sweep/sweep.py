#!/usr/bin/env python3
"""First sweep for the top-k mixing layer: heads = 64, 256, 1024; k = 4.

One head per cluster of the training queries' frozen MiniLM vectors.
Keys and values start at the unit-length centroids and train freely.
Objective: mean KL(softmax(-hops) || softmax(student)), plus a margin
Gram penalty on the keys chosen for each query. Runs on CPU.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

import model

jax.config.update("jax_platform_name", "cpu")

RECALL_AT = (1, 5, 10, 25, 50, 100, 120)     # true folder within the top N


def hop_table(parent, depth):
    """Exact tree hops between every pair of folders, int8 [F, F]."""
    n, h = len(parent), int(depth.max()) + 1
    anc = np.full((n, h), -1, dtype=np.int32)       # anc[f, d] = ancestor at depth d
    for f in range(n):                              # folders are in BFS order
        if parent[f] >= 0:
            anc[f] = anc[parent[f]]
        anc[f, depth[f]] = f
    hops = np.zeros((n, n), dtype=np.int8)
    for s in range(0, n, 256):
        a = anc[s:s + 256, None, :]
        shared = ((a == anc[None, :, :]) & (a >= 0)).sum(-1)     # includes the root
        lca_depth = shared - 1
        hops[s:s + 256] = depth[s:s + 256, None] + depth[None, :] - 2 * lca_depth
    return hops


def split_indices(n, split_seed=0):
    """(train, held-out, test) item indices, 80/10/10.

    split_seed 0 is the split every earlier run used. Any other seed is a
    fresh split: its held-out and test items are drawn only from the
    original training items, which no evaluation or choice has looked at.
    The original held-out and test items go into its training set.
    """
    perm = np.random.default_rng(0).permutation(n)
    n_tr, n_ho = int(0.8 * n), int(0.1 * n)
    n_te = n - n_tr - n_ho
    if split_seed == 0:
        return perm[:n_tr], perm[n_tr:n_tr + n_ho], perm[n_tr + n_ho:]
    pool = np.random.default_rng(split_seed).permutation(perm[:n_tr])
    return (np.concatenate([pool[n_te + n_ho:], perm[n_tr:]]),
            pool[n_te:n_te + n_ho], pool[:n_te])


def spherical_kmeans(x, m, seed, iters=25):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), m, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ c.T, axis=1)
        sums = np.zeros_like(c)
        np.add.at(sums, assign, x)
        empty = np.linalg.norm(sums, axis=1) == 0
        sums[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
        c = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    return c.astype(np.float32)


def pairs_above(keys, threshold):
    u = keys / np.linalg.norm(keys, axis=1, keepdims=True)
    g = u @ u.T
    return int((np.triu(g, k=1) > threshold).sum())


def adam_init(params):
    return {n: (jnp.zeros_like(v), jnp.zeros_like(v)) for n, v in params.items()}


def make_step(title, k, tau, lam, threshold, lrs, attend_t, obj):
    def step(params, state, t, q, hops, g):
        (_, (kl, pen)), grads = jax.value_and_grad(model.loss, has_aux=True)(
            params, q, hops, title, k, tau, lam, threshold, attend_t, g, **obj)
        new_p, new_s = {}, {}
        for n in params:
            m, v = state[n]
            m = 0.9 * m + 0.1 * grads[n]
            v = 0.999 * v + 0.001 * grads[n] ** 2
            mhat, vhat = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
            new_p[n] = params[n] - lrs[n] * mhat / (jnp.sqrt(vhat) + 1e-8)
            new_s[n] = (m, v)
        return model.project(new_p), new_s, kl, pen
    return jax.jit(step)


def make_eval(title, hop_tab, k, tau, attend_t, obj):
    @jax.jit
    def batch(params, q, g):
        s = model.logits(params, q, title, k, attend_t)
        h = hop_tab[g].astype(jnp.float32)
        kl = model.query_kl(s, h, tau)
        pick = jnp.argmax(s, axis=-1)
        rank = model.true_rank(s, g)                # 1 = the true folder is first
        objective = model.data_loss(s, h, g, tau, **obj)
        return (kl, pick == g, jnp.take_along_axis(h, pick[:, None], 1)[:, 0], rank,
                objective)

    def run(params, q, g):
        out = [batch(params, q[s:s + 512], g[s:s + 512])
               for s in range(0, len(q), 512)]
        kl, hit, hop, rank, objective = (
            np.concatenate([np.asarray(o[i]) for o in out]) for i in range(5))
        recall = {str(n): float((rank <= n).mean()) for n in RECALL_AT}
        return (float(kl.mean()), float(hit.mean()), float(hop.mean()), recall,
                float(objective.mean()))

    def ranks(params, q, g):
        """Rank of the true folder for each item (1 = first)."""
        return np.concatenate([np.asarray(batch(params, q[s:s + 512], g[s:s + 512])[3])
                               for s in range(0, len(q), 512)]).astype(np.int32)
    run.ranks = ranks
    return run


def run_one(data, heads, k, lam, seed, a):
    q, g, title, hop_tab = data["q"], data["g"], data["title"], data["hops"]
    tr, ho, te = data["split"]
    rng = np.random.default_rng(seed)
    params = {"w_embed": jnp.asarray(1.0, jnp.float32)}
    lrs = {"w_embed": a.lr_scalar}
    start_pairs = end_pairs = None
    if heads:
        cent = spherical_kmeans(q[tr], heads, seed)
        params.update(mix=jnp.asarray(0.0, jnp.float32),
                      key=jnp.asarray(cent), val=jnp.asarray(cent))
        lrs.update(mix=a.lr_scalar, key=a.lr_table, val=a.lr_table)
        if a.learn_temperature:
            params["log_attend_t"] = jnp.asarray(np.log(a.attend_temperature), jnp.float32)
            lrs["log_attend_t"] = a.lr_scalar
        start_pairs = pairs_above(cent, a.threshold)
    kk = k if heads else 0
    obj = dict(kl_weight=a.kl_weight, margin_n=a.margin_n, margin=a.margin,
               margin_weight=a.margin_weight)
    step = make_step(title, kk, a.tau, lam, a.threshold, lrs, a.attend_temperature, obj)
    evaluate = make_eval(title, hop_tab, kk, a.tau, a.attend_temperature, obj)
    state = adam_init(params)

    # The best epoch is the one with the lowest held-out value of the
    # objective being trained (index 4). With the default objective that
    # is the held-out KL, as in the earlier sweeps.
    start = evaluate(params, q[ho], g[ho])
    best = (start[4], 0, params)
    # Optionally also keep, for each listed N, the epoch with the highest
    # held-out hit@N, so runs trained on different losses can be compared
    # under one selection rule.
    by_hit = {n: (start[3][str(n)], 0, params) for n in a.select_hits}
    curve = [round(start[0], 4)]
    learned_t = lambda p: float(np.exp(p["log_attend_t"])) if "log_attend_t" in p else None
    t_curve = [learned_t(params)]
    t, t0 = 0, time.time()
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(tr)
        for s in range(0, len(order) - a.batch + 1, a.batch):
            b = order[s:s + a.batch]
            t += 1
            params, state, _, _ = step(params, state, t, q[b],
                                       hop_tab[g[b]].astype(jnp.float32), g[b])
        held = evaluate(params, q[ho], g[ho])
        curve.append(round(held[0], 4))
        t_curve.append(learned_t(params))
        if held[4] < best[0]:
            best = (held[4], epoch, params)
        for n in a.select_hits:
            if held[3][str(n)] > by_hit[n][0]:
                by_hit[n] = (held[3][str(n)], epoch, params)
    train_secs = time.time() - t0

    final_held = evaluate(params, q[ho], g[ho])
    bp = best[2]
    held_b, test_b = evaluate(bp, q[ho], g[ho]), evaluate(bp, q[te], g[te])
    if heads:
        end_pairs = pairs_above(np.asarray(bp["key"]), a.threshold)
    test_ranks = None
    if a.save_ranks:
        test_ranks = {"kl": evaluate.ranks(bp, q[te], g[te])}
        for n in a.select_hits:
            test_ranks[f"hit{n}"] = evaluate.ranks(by_hit[n][2], q[te], g[te])
    if a.save_dir:
        t_tag = ("_tlearned" if a.learn_temperature
                 else "" if a.attend_temperature == model.ATTEND_TEMPERATURE
                 else f"_t{a.attend_temperature}")
        m_tag = "" if not a.margin_n else (
            f"_m{a.margin_n}" + ("kl" if a.kl_weight else "only"))
        label = f"h{heads}_k{kk}{t_tag}{m_tag}"
        def save(tag, p):
            np.savez(f"{a.save_dir}/{label}{tag}_lam{lam}_s{seed}.npz",
                     meta_label=label + tag, meta_seed=seed, meta_heads=heads,
                     meta_k=kk, meta_attend_t=a.attend_temperature,
                     **{n: np.asarray(v) for n, v in p.items()})
        save("", bp)
        for n in a.select_hits:
            save(f"_sel{n}", by_hit[n][2])
    return dict(heads=heads, k=kk, lam=lam, seed=seed, best_epoch=best[1],
                attend_temperature=a.attend_temperature if heads else None,
                kl_weight=a.kl_weight, margin_n=a.margin_n, margin=a.margin,
                margin_weight=a.margin_weight, held_objective=held_b[4],
                selected_by_hit={str(n): dict(
                    epoch=by_hit[n][1], held_hit=by_hit[n][0],
                    test_recall=evaluate(by_hit[n][2], q[te], g[te])[3],
                    test_kl=evaluate(by_hit[n][2], q[te], g[te])[0])
                    for n in a.select_hits},
                learned_temperature=learned_t(bp),
                learned_temperature_curve=t_curve if learned_t(bp) else None,
                held_kl_start=start[0], held_kl=held_b[0], held_top1=held_b[1],
                held_hops=held_b[2], test_kl=test_b[0], test_top1=test_b[1],
                test_hops=test_b[2], held_recall=held_b[3],
                test_recall=test_b[3], held_kl_final=final_held[0],
                w_embed=float(bp["w_embed"]),
                mix=float(bp["mix"]) if heads else None,
                pairs_start=start_pairs, pairs_end=end_pairs,
                head_pairs=heads * (heads - 1) // 2 if heads else None,
                train_secs=round(train_secs, 1), steps=t, held_kl_curve=curve,
                _test_ranks=test_ranks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lams", type=float, nargs="+", default=[1.0, 0.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--attend-temperature", type=float,
                    default=model.ATTEND_TEMPERATURE,
                    help="temperature of the softmax over the chosen heads")
    ap.add_argument("--margin-n", type=int, default=0,
                    help="add a top-N margin loss at this list size (0: none)")
    ap.add_argument("--margin", type=float, default=1.0, help="in logit units")
    ap.add_argument("--margin-weight", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=1.0,
                    help="0 trains on the margin loss alone")
    ap.add_argument("--select-hits", type=int, nargs="*", default=[],
                    help="also save the epoch with the best held-out hit@N, per N")
    ap.add_argument("--learn-temperature", action="store_true",
                    help="train the routing temperature (as its log), starting "
                         "from --attend-temperature")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="0: the original split; other: a fresh split (see split_indices)")
    ap.add_argument("--reserve", type=int, default=0,
                    help="leave the first N training items of the split out of training")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr-scalar", type=float, default=0.05)
    ap.add_argument("--lr-table", type=float, default=3e-4)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--only-baseline", action="store_true")
    ap.add_argument("--save-dir", help="write the best-epoch parameters here")
    ap.add_argument("--save-ranks", help="write each run's per-test-item true-folder "
                    "ranks (at the held-out KL epoch and each --select-hits epoch) "
                    "to this .npz")
    a = ap.parse_args()

    z = np.load(a.data)
    n = len(z["q_vec"])
    split = split_indices(n, a.split_seed)
    if a.reserve:            # kept out of training, for fitting something else later
        split = (split[0][a.reserve:], split[1], split[2])
    n_tr, n_ho = int(0.8 * n), int(0.1 * n)
    data = dict(q=z["q_vec"], g=z["true_folder"], title=jnp.asarray(z["title_vec"]),
                hops=jnp.asarray(hop_table(z["parent"], z["depth"])),
                split=split)
    print(f"queries {n} (train {n_tr}, held-out {n_ho}, test {n - n_tr - n_ho})  "
          f"folders {len(z['title_vec'])}", flush=True)

    rows, ranks = [], {}

    def keep(row):
        r = row.pop("_test_ranks")
        if r is not None:
            label = f"h{row['heads']}_k{row['k']}_lam{row['lam']}_s{row['seed']}"
            for sel, v in r.items():
                ranks[f"{label}_{sel}"] = v
        rows.append(row)
        print(json.dumps(row), flush=True)

    if not a.no_baseline:
        for seed in a.seeds:
            keep(run_one(data, 0, 0, 0.0, seed, a))
    for heads in ([] if a.only_baseline else a.heads):
        for lam in a.lams:
            for seed in a.seeds:
                keep(run_one(data, heads, a.k, lam, seed, a))
    if a.save_ranks:
        np.savez_compressed(a.save_ranks, test_items=data["split"][2], **ranks)
    with open(a.out, "w") as fh:
        json.dump(dict(args=vars(a), text_sha256=str(z["text_sha256"]), rows=rows),
                  fh, indent=1)


if __name__ == "__main__":
    main()

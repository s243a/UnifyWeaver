#!/usr/bin/env python3
"""Vary the routing temperature on saved parameters. No training.

Takes checkpoints trained at one routing temperature and evaluates them
at others, on the test split. The teacher's temperature is untouched.
Records how concentrated the head weights become (the top head's weight
and the effective number of heads, exp of the weight entropy) next to
KL, top-1, hops and recall.

This shows what temperature does to the mix of a model trained with
many heads. It does not show what a model trained at that temperature,
or with fewer heads, would do: those learn different keys and values.
"""
import argparse
import glob
import json
import os
import re

import jax
import jax.numpy as jnp
import numpy as np

import model
from sweep import hop_table

jax.config.update("jax_platform_name", "cpu")
RECALL_AT = (10, 50, 120)
PERCENTILES = (10, 25, 50, 75, 90)      # across test items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--pattern", default="h64_k16_lam1.0_s*.npz")
    ap.add_argument("--temperatures", type=float, nargs="+",
                    default=[0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.data)
    n = len(z["q_vec"])
    perm = np.random.default_rng(0).permutation(n)
    te = perm[int(0.8 * n) + int(0.1 * n):]
    q, g = z["q_vec"][te], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    hops = jnp.asarray(hop_table(z["parent"], z["depth"]))

    def batch(params, qb, gb, k, t):
        top_cos, _ = model.select_heads(params, qb, k)
        w = jax.nn.softmax(top_cos / t, axis=-1)
        entropy = -jnp.sum(w * jnp.log(jnp.maximum(w, 1e-30)), axis=-1)
        s = model.logits(params, qb, title, k, t)
        h = hops[gb].astype(jnp.float32)
        pick = jnp.argmax(s, axis=-1)
        return (model.query_kl(s, h, 1.0), pick == gb,
                jnp.take_along_axis(h, pick[:, None], 1)[:, 0],
                model.true_rank(s, gb), jnp.max(w, axis=-1), jnp.exp(entropy))
    batch = jax.jit(batch, static_argnames=("k", "t"))

    rows, per_item = [], {}
    for path in sorted(glob.glob(os.path.join(a.ckpt_dir, a.pattern))):
        m = re.search(r"h(\d+)_k(\d+).*_s(\d+)\.npz", os.path.basename(path))
        heads, k, seed = (int(x) for x in m.groups())
        params = {name: jnp.asarray(v) for name, v in np.load(path).items()}
        for t in a.temperatures:
            out = [batch(params, q[s:s + 512], g[s:s + 512], k=k, t=t)
                   for s in range(0, len(q), 512)]
            kl, hit, hop, rank, top_w, eff = (
                np.concatenate([np.asarray(o[i]) for o in out]) for i in range(6))
            per_item.setdefault(t, {"eff": [], "top": []})
            per_item[t]["eff"].append(eff)
            per_item[t]["top"].append(top_w)
            rows.append(dict(
                heads=heads, k=k, seed=seed, temperature=t,
                effective_heads_percentiles=np.percentile(eff, PERCENTILES).tolist(),
                top_head_weight_percentiles=np.percentile(top_w, PERCENTILES).tolist(),
                test_kl=float(kl.mean()), test_top1=float(hit.mean()),
                test_hops=float(hop.mean()), top_head_weight=float(top_w.mean()),
                effective_heads=float(eff.mean()),
                **{f"hit@{c}": float((rank <= c).mean()) for c in RECALL_AT}))
    spread = {}
    for t, d in per_item.items():
        eff, top = np.concatenate(d["eff"]), np.concatenate(d["top"])
        spread[str(t)] = dict(
            effective_heads=np.percentile(eff, PERCENTILES).tolist(),
            top_head_weight=np.percentile(top, PERCENTILES).tolist(),
            share_using_at_most_2_heads=float((eff <= 2).mean()),
            share_using_at_least_12_heads=float((eff >= 12).mean()))
    json.dump(dict(percentiles=PERCENTILES, rows=rows, spread_over_items=spread),
              open(a.out, "w"), indent=1)

    temps = sorted({r["temperature"] for r in rows})
    cols = ["top_head_weight", "effective_heads", "test_kl", "test_top1",
            "test_hops"] + [f"hit@{c}" for c in RECALL_AT]
    print("| Routing temperature | Top head weight | Effective heads | Test KL | "
          "Test top-1 | Hops of pick | " + " | ".join(f"hit@{c}" for c in RECALL_AT) + " |")
    print("| --- |" + " --- |" * len(cols))
    for t in temps:
        rs = [r for r in rows if r["temperature"] == t]
        cells = []
        for c in cols:
            v = [r[c] for r in rs]
            pct = c.startswith("hit@")
            f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
            cells.append(f"{f(sum(v) / len(v))} ({f(min(v))}–{f(max(v))})")
        print(f"| {t:g} | " + " | ".join(cells) + " |")

    print("\nSpread across test items, all seeds pooled "
          f"(percentiles {', '.join(map(str, PERCENTILES))}):\n")
    print("| Routing temperature | Effective heads | Top head weight | "
          "Items using ≤ 2 heads | Items using ≥ 12 heads |")
    print("| --- | --- | --- | --- | --- |")
    for t in temps:
        d = spread[str(t)]
        print(f"| {t:g} | " + " / ".join(f"{x:.1f}" for x in d["effective_heads"])
              + " | " + " / ".join(f"{x:.2f}" for x in d["top_head_weight"])
              + f" | {100 * d['share_using_at_most_2_heads']:.0f}%"
              + f" | {100 * d['share_using_at_least_12_heads']:.0f}% |")


if __name__ == "__main__":
    main()

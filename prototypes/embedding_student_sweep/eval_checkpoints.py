#!/usr/bin/env python3
"""Evaluate saved best-epoch parameters on the test split. No training.

For every checkpoint written by sweep.py --save-dir, reports the test
KL, the mean of -ln q(true folder), and the mean and median of
ln(rank of the true folder), where q is the student's softmax over all
folders and rank 1 means the true folder is first.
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
from sweep import RECALL_AT, hop_table

jax.config.update("jax_platform_name", "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args()

    z = np.load(a.data)
    n = len(z["q_vec"])
    perm = np.random.default_rng(0).permutation(n)          # sweep.py's split
    te = perm[int(0.8 * n) + int(0.1 * n):]
    q, g = z["q_vec"][te], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    hops = jnp.asarray(hop_table(z["parent"], z["depth"]))

    @jax.jit
    def batch(params, qb, gb, k):
        s = model.logits(params, qb, title, k)
        logq = jax.nn.log_softmax(s / a.tau, axis=-1)
        own = jnp.take_along_axis(s, gb[:, None], 1)
        rank = 1 + jnp.sum(s > own, axis=-1)
        kl = model.query_kl(s, hops[gb].astype(jnp.float32), a.tau)
        return kl, -jnp.take_along_axis(logq, gb[:, None], 1)[:, 0], rank

    rows = []
    for path in sorted(glob.glob(os.path.join(a.ckpt_dir, "*.npz"))):
        m = re.fullmatch(r"h(\d+)_k(\d+)_lam([\d.]+)_s(\d+)\.npz", os.path.basename(path))
        heads, k, seed = int(m.group(1)), int(m.group(2)), int(m.group(4))
        params = {name: jnp.asarray(v) for name, v in np.load(path).items()}
        out = [batch(params, q[s:s + 512], g[s:s + 512], k) for s in range(0, len(q), 512)]
        kl, nlq, rank = (np.concatenate([np.asarray(o[i]) for o in out]) for i in range(3))
        ln_rank = np.log(rank)
        slope = float(np.polyfit(ln_rank, nlq, 1)[0])        # per item, within the run
        rows.append(dict(
            heads=heads, k=k, seed=seed, test_items=len(q),
            test_kl=float(kl.mean()), neg_log_q_true=float(nlq.mean()),
            mean_ln_rank=float(ln_rank.mean()), median_ln_rank=float(np.median(ln_rank)),
            median_rank=float(np.median(rank)), per_item_slope=slope,
            test_recall={str(n_): float((rank <= n_).mean()) for n_ in RECALL_AT}))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(dict(tau=a.tau, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

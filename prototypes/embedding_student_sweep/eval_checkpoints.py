#!/usr/bin/env python3
"""Evaluate saved best-epoch parameters on the test split. No training.

For every checkpoint written by sweep.py --save-dir, reports the test
KL, the mean of -ln q(true folder), and the mean and median of
ln(rank of the true folder), where q is the student's softmax over all
folders and rank 1 means the true folder is first.

Also writes the per-item values (--items), which analyze_recall.py
resamples for its confidence intervals.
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
from sweep import RECALL_AT, hop_table, split_indices

jax.config.update("jax_platform_name", "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True, nargs="+")
    ap.add_argument("--pattern", default="*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", required=True, help="per-item .npz to write")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--held-out", action="store_true",
                    help="evaluate on the held-out split instead of the test split")
    ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args()

    z = np.load(a.data)
    n = len(z["q_vec"])
    te = split_indices(n, a.split_seed)[1 if a.held_out else 2]
    q, g = z["q_vec"][te], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    hops = jnp.asarray(hop_table(z["parent"], z["depth"]))

    def batch(params, qb, gb, k, attend_t):
        s = model.logits(params, qb, title, k, attend_t)
        logq = jax.nn.log_softmax(s / a.tau, axis=-1)
        rank = model.true_rank(s, gb)
        kl = model.query_kl(s, hops[gb].astype(jnp.float32), a.tau)
        return kl, -jnp.take_along_axis(logq, gb[:, None], 1)[:, 0], rank

    batch = jax.jit(batch, static_argnames=("k", "attend_t"))
    rows, items = [], {}
    paths = sorted(p for d in a.ckpt_dir for p in glob.glob(os.path.join(d, a.pattern)))
    for path in paths:
        # {label}_lam{lam}_s{seed}.npz; the label is h{heads}_k{k} plus any
        # of _t{T} | _tlearned, _m{N}kl | _m{N}only, _sel{N}.
        m = re.fullmatch(r"(h(\d+)_k(\d+)(?:_t([\d.]+|learned))?(?:_m\d+(?:kl|only))?"
                         r"(?:_sel\d+)?)_lam([\d.]+)_s(\d+)\.npz", os.path.basename(path))
        label, heads, k, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(6))
        params = {name: jnp.asarray(v) for name, v in np.load(path).items()
                  if not name.startswith("meta_")}
        if "log_attend_t" in params:                # learned: the parameter is used
            attend_t = float(np.exp(params["log_attend_t"]))
        else:
            attend_t = (float(m.group(4)) if m.group(4) not in (None, "learned")
                        else model.ATTEND_TEMPERATURE)
        out = [batch(params, q[s:s + 512], g[s:s + 512], k=k, attend_t=attend_t)
               for s in range(0, len(q), 512)]
        kl, nlq, rank = (np.concatenate([np.asarray(o[i]) for o in out]) for i in range(3))
        ln_rank = np.log(rank)
        tag = f"{label}_s{seed}"
        items[tag + "_rank"] = rank.astype(np.int16)
        items[tag + "_nlq"] = nlq.astype(np.float32)
        items[tag + "_kl"] = kl.astype(np.float32)
        slope = float(np.polyfit(ln_rank, nlq, 1)[0])        # per item, within the run
        rows.append(dict(
            label=label, heads=heads, k=k, seed=seed, attend_temperature=attend_t if heads else None,
            test_items=len(q),
            test_kl=float(kl.mean()), neg_log_q_true=float(nlq.mean()),
            mean_ln_rank=float(ln_rank.mean()), median_ln_rank=float(np.median(ln_rank)),
            median_rank=float(np.median(rank)), per_item_slope=slope,
            test_recall={str(n_): float((rank <= n_).mean()) for n_ in RECALL_AT}))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(dict(tau=a.tau, rows=rows), open(a.out, "w"), indent=1)
    np.savez_compressed(a.items, **items)


if __name__ == "__main__":
    main()

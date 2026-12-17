#!/usr/bin/env python3
"""Compare layers.py with the SWI evaluation of layers_spec.pl."""
import json
import re
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import layers
from model import query_kl

TOL, GRAD_TOL = 1e-9, 1e-6


def main(path):
    z = json.load(open(path))
    p = {n: jnp.asarray(v, dtype=jnp.float64) for n, v in z["params"].items()}
    q, title = jnp.asarray(z["q"]), jnp.asarray(z["title"])
    hops = jnp.asarray(z["hops"], dtype=jnp.float64)
    args = (q, hops, title, z["k"], z["tau"], z["lam_key"], z["lam_gate"])

    logits, key_overlap, gate_margin = layers.forward(p, q, title, z["k"])
    total, grads = jax.value_and_grad(layers.loss)(p, *args)
    diffs = {
        "logits": float(jnp.max(jnp.abs(logits - jnp.asarray(z["logits"])))),
        "per-query KL": float(jnp.max(jnp.abs(
            query_kl(logits, hops, z["tau"]) - jnp.asarray(z["kl"])))),
        "key_overlap": float(jnp.max(jnp.abs(key_overlap - jnp.asarray(z["key_overlap"])))),
        "gate_margin": float(jnp.max(jnp.abs(gate_margin - jnp.asarray(z["gate_margin"])))),
        "total loss": abs(float(total) - z["total"]),
    }
    for name, d in diffs.items():
        print(f"max |JAX - SWI| {name:13s} {d:.2e}")
    worst = 0.0
    for key, fd in z["fd"].items():
        m = re.fullmatch(r"(\w+?)(?:\[(\d+)(?:,(\d+))?\])?", key)
        g = grads[m.group(1)]
        for i in (m.group(2), m.group(3)):
            if i is not None:
                g = g[int(i) - 1]
        d = abs(float(g) - fd)
        worst = max(worst, d)
        print(f"|JAX grad - SWI finite difference| {key:16s} {d:.2e}   (grad {float(g):+.3e})")
    ok = max(diffs.values()) < TOL and worst < GRAD_TOL
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

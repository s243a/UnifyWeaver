#!/usr/bin/env python3
"""Compare model.py with the SWI evaluation of sweep_spec.pl.

Reads the JSON written by check_parity.pl. Integers (the selected heads)
must match exactly; floats within TOL; gradients against SWI's central
difference within GRAD_TOL.
"""
import json
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import model

TOL, GRAD_TOL = 1e-9, 1e-6


def main(path):
    z = json.load(open(path))
    params = {"w_embed": jnp.asarray(z["w_embed"]), "mix": jnp.asarray(z["mix"]),
              "key": jnp.asarray(z["key"]), "val": jnp.asarray(z["val"])}
    q, title = jnp.asarray(z["q"]), jnp.asarray(z["title"])
    hops = jnp.asarray(z["hops"], dtype=jnp.float64)
    k, tau, lam, thr = z["k"], z["tau"], z["lam"], z["threshold"]

    folders = np.asarray(z["folders"])
    _, idx = model.select_heads(params, q, k)
    slots_ok = bool((folders[np.asarray(idx)] == np.asarray(z["slots"])).all())

    s = model.logits(params, q, title, k)
    kl = model.query_kl(s, hops, tau)
    pen = model.key_overlap(params, q, k, thr)
    (total, _), grads = jax.value_and_grad(model.loss, has_aux=True)(
        params, q, hops, title, k, tau, lam, thr)

    diffs = {
        "logits": float(jnp.max(jnp.abs(s - jnp.asarray(z["logits"])))),
        "per-query KL": float(jnp.max(jnp.abs(kl - jnp.asarray(z["kl"])))),
        "key_overlap": float(jnp.max(jnp.abs(pen - jnp.asarray(z["key_overlap"])))),
        "total loss": abs(float(total) - z["total"]),
    }
    gdiffs = {
        "d/d w_embed": abs(float(grads["w_embed"]) - z["fd"]["w_embed"]),
        "d/d mix": abs(float(grads["mix"]) - z["fd"]["mix"]),
        "d/d key[3,2]": abs(float(grads["key"][2, 1]) - z["fd"]["key_3_2"]),
        "d/d val[5,1]": abs(float(grads["val"][4, 0]) - z["fd"]["val_5_1"]),
    }
    print(f"selected heads identical: {slots_ok}")
    for name, d in diffs.items():
        print(f"max |JAX - SWI| {name:13s} {d:.2e}")
    for name, d in gdiffs.items():
        print(f"|JAX grad - SWI finite difference| {name:13s} {d:.2e}")
    ok = slots_ok and max(diffs.values()) < TOL and max(gdiffs.values()) < GRAD_TOL
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

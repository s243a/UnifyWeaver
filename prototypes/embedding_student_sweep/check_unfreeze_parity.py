#!/usr/bin/env python3
"""The PyTorch student in unfreeze_e5.py against model.py (JAX), CPU, float64.

Same parameters and inputs: logits, KL, key-overlap penalty and their
gradients, then one Adam step of each trainer from the same start.
"""
import jax
import numpy as np
import torch

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import model  # noqa: E402
import unfreeze_e5 as U  # noqa: E402
from sweep import adam_init, make_step  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    B, F, D, M, k = 32, 40, 16, 8, 3
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    q, title, key = unit(rng.normal(size=(B, D))), unit(rng.normal(size=(F, D))), unit(rng.normal(size=(M, D)))
    hops = rng.integers(0, 8, size=(B, F)).astype(np.float64)
    g = rng.integers(0, F, size=B)
    pj = {"w_embed": jnp.asarray(1.3), "mix": jnp.asarray(0.4), "key": jnp.asarray(key),
          "val": jnp.asarray(unit(key + 0.1 * rng.normal(size=key.shape)))}
    pt = {n: torch.tensor(np.asarray(v), dtype=torch.float64, requires_grad=True) for n, v in pj.items()}
    qt, tt, ht = (torch.tensor(x, dtype=torch.float64) for x in (q, title, hops))

    sj = np.asarray(model.logits(pj, jnp.asarray(q), jnp.asarray(title), k))
    st = U.student_logits(pt, qt, tt, k)
    print("logits max |diff|", np.abs(sj - st.detach().numpy()).max())
    klj = np.asarray(model.query_kl(jnp.asarray(sj), jnp.asarray(hops), 1.0))
    klt = U.query_kl(st, ht, 1.0)
    print("KL max |diff|", np.abs(klj - klt.detach().numpy()).max())
    penj = np.asarray(model.key_overlap(pj, jnp.asarray(q), k, 0.3))
    pent = U.key_overlap(pt, qt, k, 0.3)
    print("penalty max |diff|", np.abs(penj - pent.detach().numpy()).max())

    lossj = lambda p: model.loss(p, jnp.asarray(q), jnp.asarray(hops), jnp.asarray(title), k, 1.0, 1.0, 0.3)[0]
    gj = jax.grad(lossj)(pj)
    (klt.mean() + 1.0 * pent.mean()).backward()
    print("grad max |diff|", max(float(np.abs(np.asarray(gj[n]) - pt[n].grad.numpy()).max()) for n in pj))

    lrs = {"w_embed": 0.05, "mix": 0.05, "key": 3e-4, "val": 3e-4}
    step = make_step(jnp.asarray(title), k, 1.0, 1.0, 0.3, lrs, model.ATTEND_TEMPERATURE,
                     dict(kl_weight=1.0, margin_n=0, margin=1.0, margin_weight=1.0))
    pj2, _, _, _ = step(pj, adam_init(pj), 1, jnp.asarray(q), jnp.asarray(hops), jnp.asarray(g))
    pt2 = {n: torch.tensor(np.asarray(v), dtype=torch.float64, requires_grad=True) for n, v in pj.items()}
    opt = torch.optim.Adam([{"params": [pt2["w_embed"], pt2["mix"]], "lr": 0.05},
                            {"params": [pt2["key"], pt2["val"]], "lr": 3e-4}], eps=1e-8)
    s2 = U.student_logits(pt2, qt, tt, k)
    (U.query_kl(s2, ht, 1.0).mean() + U.key_overlap(pt2, qt, k, 0.3).mean()).backward()
    opt.step()
    U.project(pt2)
    import sweep
    par = np.array([-1] + [int(rng.integers(0, i)) for i in range(1, 30)])
    dep = np.zeros(30, int)
    for i in range(1, 30):
        dep[i] = dep[par[i]] + 1
    assert np.array_equal(np.asarray(sweep.hop_table(par, dep)), U.hop_table(par, dep))
    assert all(np.array_equal(x, y) for x, y in zip(sweep.split_indices(1000, 2), U.split_indices(1000, 2)))
    x = unit(rng.normal(size=(200, 8)))
    assert np.array_equal(sweep.spherical_kmeans(x, 5, 1), U.spherical_kmeans(x, 5, 1))
    assert sweep.RECALL_AT == U.RECALL_AT
    print("copied helpers identical to sweep.py")
    print("after one Adam step max |diff|",
          max(float(np.abs(np.asarray(pj2[n]) - pt2[n].detach().numpy()).max()) for n in pj))


if __name__ == "__main__":
    main()

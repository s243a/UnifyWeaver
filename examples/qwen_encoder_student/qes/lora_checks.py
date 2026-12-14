# SPDX-License-Identifier: MIT OR Apache-2.0
"""Adapter gradients in the order LoRA produces them (proposal, check 6).

An adapter computes B . A . x with B zero-initialized and A random.
First backward: grad B = g (A x)^T is nonzero; grad A = B^T g x^T is
exactly zero because B is zero. So:

  after step 1: every B has a nonzero gradient and has moved;
                every A has a zero gradient and is unchanged;
  after step 2: every A has a nonzero gradient.

The same check covers gradient checkpointing: with a frozen base, a
reentrant checkpointed segment produces no gradients at all unless one
of its inputs requires a gradient (the input-gradient hook). A missing
hook shows up as a zero gradient on B at step 1, which fails the check.

Weight decay on the adapter group moves A even with a zero gradient
(AdamW's decoupled p *= 1 - lr*wd; SGD's p -= lr*wd*p). "A unchanged"
then means "A equals before step 1 with only the decay applied"; with
weight decay 0 it means bit-for-bit unchanged.
"""

from .adapters import lora_params


def adapter_gradient_order(runner, peft_model):
    """Runs steps 1 and 2 of `runner` (fresh, at step 0) and checks the order."""
    import torch
    if runner.step != 0:
        raise ValueError("run the check on a fresh runner")
    if runner.scaler is not None:
        raise ValueError("run the check without loss scaling (fp32 or CPU)")
    params = lora_params(peft_model)
    before = {k: {n: p.detach().clone() for n, p in d.items()} for k, d in params.items()}
    grads = {}

    def hook(r, when):
        if when == "after_backward":
            grads[r.step + 1] = {k: {n: (0.0 if p.grad is None else float(p.grad.abs().max()))
                                     for n, p in d.items()} for k, d in params.items()}

    group = {id(p): g for g in runner.opt.param_groups for p in g["params"]}
    adamw = type(runner.opt).__name__ == "AdamW"

    def decayed(p, b):
        g = group[id(p)]
        lr, wd = float(g["lr"]), float(g.get("weight_decay", 0.0))
        if wd == 0.0:
            return b
        return b * (1 - lr * wd) if adamw else b - lr * (wd * b)

    runner.step_hook = hook
    runner.run(1)
    moved = {k: {n: float((p.detach() - before[k][n]).abs().max()) for n, p in d.items()}
             for k, d in params.items()}
    a_off = {}
    for n, p in params["A"].items():
        exp = decayed(p, before["A"][n])
        a_off[n] = float((p.detach() - exp).abs().max())
        if exp is not before["A"][n]:      # decay applied: allow rounding of one multiply
            a_off[n] = 0.0 if torch.allclose(p.detach(), exp, rtol=1e-6, atol=0) else a_off[n]
    runner.run(2)
    runner.step_hook = None
    g1, g2 = grads[1], grads[2]
    failures = []
    for n in params["B"]:
        if not g1["B"][n] > 0:
            failures.append(f"step1: B grad is zero: {n}")
        if not moved["B"][n] > 0:
            failures.append(f"step1: B did not move: {n}")
    for n in params["A"]:
        if g1["A"][n] != 0.0:
            failures.append(f"step1: A grad nonzero ({g1['A'][n]:.3g}): {n}")
        if a_off[n] != 0.0:
            failures.append(f"step1: A moved beyond weight decay ({a_off[n]:.3g}): {n}")
        if not g2["A"][n] > 0:
            failures.append(f"step2: A grad is zero: {n}")
    return {"passed": not failures, "failures": failures,
            "matrices": {"A": len(params["A"]), "B": len(params["B"])},
            "step1_grad_absmax": g1, "step2_grad_absmax": g2, "step1_moved": moved}

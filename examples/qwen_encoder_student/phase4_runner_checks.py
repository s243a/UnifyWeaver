#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 4: the sampler export and the PyTorch runner on the demo fixture.

Checks (proposal, "Checks specific to step D"; #4474 "Checks"):
  sampler_export     export written, reloaded, hash verified; rows index
                     training rows only
  runner_parity      frozen mode with SGD matches a MINIMAL NumPy reference
                     of #4474's step per step (loss and parameters). The
                     JAX loop of #4474 is not built; see stubs.PENDING
  report_every       readback interval 1 vs k: identical losses and params,
                     with evaluation on and off (#4474 check 2)
  determinism        two runs on one device with the same export: identical
  step0_equals_frozen  LoRA at step 0 (B = 0): logits and loss equal the
                     frozen run (exact in fp32); QLoRA against frozen NF4
  table_parity       the runner's step-0 query vectors equal the frozen table
  adapter_order      step 1: B grads nonzero and moved, A grads zero and
                     unchanged; step 2: A grads nonzero
  checkpointing      the same check with per-block checkpointing and the
                     input-gradient hook; NEGATIVE CONTROL: without the hook
                     (reentrant) the check must FAIL
  cpu_baseline       only with --device gpu: LoRA fp32 GPU vs CPU per step
  slot_layer, swi_replay   pending (#4478), reported as such
Exit status 1 if any check fails.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from qes import cli, harness, lora_checks, reference  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.data import teacher_log_probs  # noqa: E402
from qes.runner import FrozenQueries, Runner, teacher_table  # noqa: E402
from qes.sampler import SamplerExport  # noqa: E402
from qes.stubs import PENDING  # noqa: E402


class Report:
    def __init__(self):
        self.checks = {}

    def add(self, name, ok, **detail):
        self.checks[name] = {"ok": bool(ok), **detail}
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail if not ok else ''}")


def frozen_runner(fx, tables, cfg, device, ex, **over):
    rc = harness.run_config(cfg)
    for k, v in over.items():
        setattr(rc, k, v)
    return Runner(fx, ex, {e: tables[e].vectors for e in rc.experts},
                  FrozenQueries(tables["query"].vectors, device), rc, device)


def main():
    cfg, fx, out = cli.setup(4, __doc__)
    device = cli.device_of(cfg)
    rep = Report()
    tol = float(cfg.get("tolerance", 1e-10))
    tol32 = float(cfg.get("tolerance_fp32", 1e-5))
    name = cfg["subject_encoder"]
    enc_cfg = cfg["encoders"][name]
    seed = int(cfg["seeds"][0])
    ex = harness.exports(cfg, fx)[seed]
    stem = ex.save(out / "sampler" / f"export_s{seed}")
    re = SamplerExport.load(stem)
    rep.add("sampler_export", re.export_hash() == ex.export_hash()
            and np.array_equal(re.rows, ex.rows) and int(ex.rows.max()) < len(fx.rows("train")),
            sha256=ex.export_hash())

    enc = harness.build_encoder(name, enc_cfg, fx, "fp32", device)
    tables = harness.build_tables(fx, enc)

    # runner parity against the minimal reference
    r = frozen_runner(fx, tables, cfg, device, ex).run()
    tt = teacher_table(fx)
    tr = fx.rows("train")
    feats = np.stack([reference.clip_log(reference.cosines(tables["query"].vectors[tr],
                                                           tables[e].vectors, tt["cands"][tr]))
                      for e in r.cfg.experts], -1)
    opt = r.cfg.optimizer
    if opt.get("name") != "sgd":
        raise SystemExit("phase 4 parity runs #4474's plain SGD; set run.optimizer.name: sgd")
    L, P = reference.sgd_reference(feats, teacher_log_probs(tt["dist"][tr], r.cfg.tau), ex.rows,
                                   [r.cfg.init] * len(r.cfg.experts), r.cfg.tau, r.cfg.l2, float(opt["lr"]))
    dl = float(np.abs(L - np.array(r.losses)).max())
    dp = float(np.abs(P[-1] - r.student.w.detach().cpu().numpy()).max())
    rep.add("runner_parity", dl <= tol and dp <= tol, max_loss_diff=dl, max_param_diff=dp, tol=tol,
            reference="MINIMAL NumPy reference (qes.reference), not #4474's JAX loop")

    # report_every invariance, evaluation on and off
    k = int(cfg["run"]["report_every"])
    a = frozen_runner(fx, tables, cfg, device, ex, report_every=1, eval_at=()).run()
    b = frozen_runner(fx, tables, cfg, device, ex, report_every=k,
                      eval_at=tuple(range(0, ex.steps + 1, k))).run()
    same = a.losses == b.losses == r.losses and \
        np.array_equal(a.student.w.detach().cpu().numpy(), b.student.w.detach().cpu().numpy())
    rep.add("report_every", same, compared=[1, k])

    c = frozen_runner(fx, tables, cfg, device, ex).run()
    rep.add("determinism_frozen", c.losses == r.losses)

    lora_cfg = cfg["lora"]
    opt_t = cfg["tuned_optimizer"]

    def tuned(quant=None, gc=False, hook=True, reentrant=True):
        e = harness.build_encoder(name, enc_cfg, fx, "fp32", device, quantization=quant)
        t = harness.build_tables(fx, e)
        run, pm, spec, tok, n = harness.tuned_run(fx, e, t, cfg, device, ex, seed, lora_cfg, opt_t,
                                                  gc, hook, reentrant)
        return run, pm, t

    # step 0 equals frozen, and table parity
    tr_run, pm, t_lora = tuned()
    g, q0, logits_t, loss_t = tr_run.step_logits(0)
    fr = frozen_runner(fx, t_lora, cfg, device, ex)
    _, _, logits_f, loss_f = fr.step_logits(0)
    d_logit = float((logits_t - logits_f).detach().abs().max())
    rep.add("step0_equals_frozen", d_logit <= tol32 and abs(float(loss_t) - float(loss_f)) <= tol32,
            max_logit_diff=d_logit, tol=tol32)
    d_vec = float(np.abs(q0.detach().cpu().numpy() - t_lora["query"].vectors[g]).max())
    rep.add("table_parity", d_vec <= tol32, max_vector_diff=d_vec, tol=tol32)
    rep.add("adapter_order", **_order(tr_run, pm))
    rep.add("determinism_lora", _det(tuned))

    run_gc, pm_gc, _ = tuned(gc=True, hook=True)
    rep.add("checkpointing_with_hook", **_order(run_gc, pm_gc))
    run_neg, pm_neg, _ = tuned(gc=True, hook=False, reentrant=True)
    neg = lora_checks.adapter_gradient_order(run_neg, pm_neg)
    rep.add("checkpointing_negative_control", not neg["passed"],
            expected="the adapter-order check FAILS without the input-gradient hook",
            failures=len(neg["failures"]))

    # QLoRA step 0 against frozen NF4
    quant, note = harness.resolve_quant("nf4", cfg.get("quantization", {}), device,
                                        bool(cfg.get("allow_standin", False)))
    if quant is None:
        rep.checks["qlora_step0"] = {"ok": True, "skipped": note}
        print(f"SKIP qlora_step0: {note}")
    else:
        qrun, qpm, qt = tuned(quant=quant)
        g, q0, lt, _ = qrun.step_logits(0)
        _, _, lf, _ = frozen_runner(fx, qt, cfg, device, ex).step_logits(0)
        d = float((lt - lf).detach().abs().max())
        dv = float(np.abs(q0.detach().cpu().numpy() - qt["query"].vectors[g]).max())
        rep.add("qlora_step0_and_table_parity", d <= tol32 and dv <= tol32, backend=quant["type"],
                max_logit_diff=d, max_vector_diff=dv, note=note)
        rep.add("qlora_adapter_order", backend=quant["type"], **_order(qrun, qpm))

    if device.type == "cuda":
        # #4474 check 1 for LoRA in fp32: same export, same initial adapter
        # values (copied from the GPU run, so RNG differences between devices
        # cannot matter), per-step losses within the fp32 tolerance.
        g_run, g_pm, _ = tuned()
        init = {n: p.detach().cpu().clone() for n, p in g_pm.named_parameters() if p.requires_grad}
        g_run.run()
        e = harness.build_encoder(name, enc_cfg, fx, "fp32", "cpu")
        t = harness.build_tables(fx, e)
        c_run, c_pm, *_ = harness.tuned_run(fx, e, t, dict(cfg, device="cpu"), "cpu", ex, seed,
                                            lora_cfg, opt_t)
        import torch
        with torch.no_grad():
            for n, p in c_pm.named_parameters():
                if n in init:
                    p.copy_(init[n])
        c_run.run()
        diff = float(np.abs(np.array(g_run.losses) - np.array(c_run.losses)).max())
        rep.add("cpu_baseline", diff <= tol32, max_loss_diff=diff, tol=tol32)
    else:
        rep.checks["cpu_baseline"] = {"ok": True, "skipped": "needs --device gpu (GPU vs CPU)"}

    for k_ in ("slot_layer", "swi_replay", "jax_loop_parity"):
        rep.checks[k_] = {"ok": True, "pending": PENDING[k_]}
    ok = all(v["ok"] for v in rep.checks.values())
    write_json(out / "result.json", {"phase": 4, "passed": ok, "checks": rep.checks})
    print(f"phase 4 {'PASSED' if ok else 'FAILED'}; wrote {out}")
    sys.exit(0 if ok else 1)


def _order(run, pm):
    r = lora_checks.adapter_gradient_order(run, pm)
    return {"ok": r["passed"], "failures": r["failures"][:5], "matrices": r["matrices"]}


def _det(tuned):
    a, _, _ = tuned()
    b, _, _ = tuned()
    a.run()
    b.run()
    return a.losses == b.losses


if __name__ == "__main__":
    main()

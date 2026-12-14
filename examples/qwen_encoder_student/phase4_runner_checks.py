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
  determinism_*      two runs on one device with the same export; the loss
                     spread is measured and recorded, and fails only beyond
                     `determinism_tolerance` (0 = bit-identical)
  step0_equals_frozen[dtype]   LoRA at step 0 (B = 0): logits and loss equal
                     the frozen run, in every dtype phase 5 trains in
                     (`parity_dtypes`), within that dtype's tolerance
  table_parity[dtype]  the runner's step-0 query vectors equal vectors
                     computed by an INDEPENDENT path: one text at a time (no
                     padding), the library's own hidden_states /
                     last_hidden_state, pooling, centering and L2 in NumPy
                     float64. It shares only the tokenizer and the model.
  adapter_order      step 1: B grads nonzero and moved, A grads zero and
                     unchanged (up to weight decay); step 2: A grads nonzero
  checkpointing      the same with per-block checkpointing and the
                     input-gradient hook; NEGATIVE CONTROL: without the hook
                     (reentrant) the check must FAIL
  qlora_*            QLoRA step 0 against frozen NF4 and table parity, in
                     the quantization config phase 5 uses (compute dtype),
                     and the adapter order
  cpu_baseline       only with --device gpu: LoRA fp32 GPU vs CPU per step
  pending            slot layer, SWI replay, #4474 loop parity (not run)

Each check has a status: passed, failed, skipped or pending. The phase
passes (exit 0) only if every REQUIRED check ran and passed; skipped and
pending checks are listed, never counted as passed. NF4 unavailable with
`allow_standin: false` is a failure. Encoders are released after each
check, so at most two model copies are alive at once.
"""

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from qes import cli, harness, lora_checks, reference  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.contract import resolve_layer  # noqa: E402
from qes.data import teacher_log_probs  # noqa: E402
from qes.runner import FrozenQueries, Runner, teacher_table  # noqa: E402
from qes.sampler import SamplerExport  # noqa: E402
from qes.stubs import PENDING  # noqa: E402


class Report:
    def __init__(self):
        self.checks = {}

    def add(self, name, ok, required=True, **detail):
        self.checks[name] = {"status": "passed" if ok else "failed", "required": required, **detail}
        print(f"{'PASS' if ok else 'FAIL'} {name} {'' if ok else detail}")

    def skip(self, name, why, required=False):
        self.checks[name] = {"status": "skipped", "required": required, "reason": why}
        print(f"SKIP {name}: {why}")

    def pending(self, name, why):
        self.checks[name] = {"status": "pending", "required": False, "reason": why}

    def verdict(self):
        req = {k: v for k, v in self.checks.items() if v["required"]}
        ok = all(v["status"] == "passed" for v in req.values())
        return ok, {s: sorted(k for k, v in self.checks.items() if v["status"] == s)
                    for s in ("passed", "failed", "skipped", "pending")}


def frozen_runner(fx, tables, cfg, device, ex, **over):
    rc = harness.run_config(cfg)
    for k, v in over.items():
        setattr(rc, k, v)
    return Runner(fx, ex, {e: tables[e].vectors for e in rc.experts},
                  FrozenQueries(tables["query"].vectors, device), rc, device)


def free(*objs):
    import torch
    for o in objs:
        if hasattr(o, "release"):
            o.release()
        elif hasattr(o, "q") and hasattr(o.q, "model"):
            o.q.model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def independent_vectors(enc, model, texts):
    """Query vectors by a path independent of qes.contract's batching,
    pooling and normalization: one text at a time, library outputs,
    NumPy float64. None if the library does not expose the layer."""
    import torch
    c = enc.contract
    k = resolve_layer(c, model)
    n_blocks = model.config.num_hidden_layers
    out = []
    for text in texts:
        tok = enc.tokens([text], "query")
        ids = torch.as_tensor(tok.ids[:, :tok.lengths[0]], dtype=torch.long, device=enc.device)
        with torch.no_grad():
            o = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
        if k == n_blocks:
            fam = getattr(model.config, "model_type", "")
            if c.final_norm or fam == "bert":
                h = o.last_hidden_state
            else:
                return None        # the library has no pre-norm last-layer output
        else:
            h = o.hidden_states[k]
            if c.final_norm:
                with torch.no_grad():
                    h = model.norm(h) if hasattr(model, "norm") else model.base_model.model.norm(h)
        h = h[0].double().cpu().numpy()
        v = h[-1] if c.pooling == "last_token" else h.mean(0)
        if c.normalize == "center_then_l2":
            v = v - enc.centers["query"].astype(np.float64)
        if c.normalize in ("center_then_l2", "l2"):
            v = v / np.linalg.norm(v)
        out.append(v)
    return np.stack(out)


def main(argv=None):
    cfg, fx, out = cli.setup(4, __doc__, argv)
    device = cli.device_of(cfg)
    rep = Report()
    tol = float(cfg.get("tolerance", 1e-10))
    tols = {"fp32": float(cfg.get("tolerance_fp32", 1e-5)), "fp16": float(cfg.get("tolerance_fp16", 2e-2))}
    det_tol = float(cfg.get("determinism_tolerance", 0.0))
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
    free(enc)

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

    k = int(cfg["run"]["report_every"])
    a = frozen_runner(fx, tables, cfg, device, ex, report_every=1, eval_at=()).run()
    b = frozen_runner(fx, tables, cfg, device, ex, report_every=k,
                      eval_at=tuple(range(0, ex.steps + 1, k))).run()
    same = a.losses == b.losses == r.losses and \
        np.array_equal(a.student.w.detach().cpu().numpy(), b.student.w.detach().cpu().numpy())
    rep.add("report_every", same, compared=[1, k])

    c = frozen_runner(fx, tables, cfg, device, ex).run()
    spread = float(np.abs(np.array(c.losses) - np.array(r.losses)).max())
    rep.add("determinism_frozen", spread <= det_tol, loss_spread=spread, tolerance=det_tol)

    lora_cfg = cfg["lora"]
    opt_t = cfg["tuned_optimizer"]

    def tuned(dtype="fp32", quant=None, gc_on=False, hook=True, reentrant=True):
        e = harness.build_encoder(name, enc_cfg, fx, dtype, device, quantization=quant)
        t = harness.build_tables(fx, e)
        run, pm, spec, tok, n = harness.tuned_run(fx, e, t, cfg, device, ex, seed, lora_cfg, opt_t,
                                                  gc_on, hook, reentrant)
        return run, pm, t, e

    def parity(label, dtype, quant=None):
        tolx = tols[dtype]
        run, pm, t, e = tuned(dtype, quant)
        g, q0, lt, loss_t = run.step_logits(0)
        _, _, lf, loss_f = frozen_runner(fx, t, cfg, device, ex).step_logits(0)
        d_logit = float((lt - lf).detach().abs().max())
        rep.add(f"step0_equals_frozen[{label}]",
                d_logit <= tolx and abs(float(loss_t) - float(loss_f)) <= tolx,
                max_logit_diff=d_logit, tol=tolx)
        ind = independent_vectors(e, pm, [fx.query_texts[i] for i in g])
        if ind is None:
            rep.skip(f"table_parity[{label}]", "layer last without final norm: the library "
                     "exposes no independent pre-norm output", required=False)
        else:
            q = q0.detach().double().cpu().numpy()
            dv = float(np.abs(q - ind).max())
            dt = float(np.abs(t["query"].vectors[g].astype(np.float64) - ind).max())
            rep.add(f"table_parity[{label}]", dv <= tolx and dt <= tolx, runner_vs_independent=dv,
                    table_vs_independent=dt, tol=tolx)
        return run, pm, e

    for dt in cfg.get("parity_dtypes", ["fp32"]):
        run, pm, e = parity(dt, dt)
        if dt == "fp32":
            rep.add("adapter_order", **_order(run, pm))
        free(run, e)

    runs = []
    for _ in range(2):
        run, pm, t, e = tuned()
        run.run()
        runs.append(np.array(run.losses))
        free(run, e)
    spread = float(np.abs(runs[0] - runs[1]).max())
    rep.add("determinism_lora", spread <= det_tol, loss_spread=spread, tolerance=det_tol)

    run, pm, _, e = tuned(gc_on=True, hook=True)
    rep.add("checkpointing_with_hook", **_order(run, pm))
    free(run, e)
    run, pm, _, e = tuned(gc_on=True, hook=False, reentrant=True)
    neg = lora_checks.adapter_gradient_order(run, pm)
    rep.add("checkpointing_negative_control", not neg["passed"],
            expected="the adapter-order check FAILS without the input-gradient hook",
            failures=len(neg["failures"]))
    free(run, e)

    quant, note = harness.resolve_quant("nf4", cfg.get("quantization", {}), device,
                                        bool(cfg.get("allow_standin", False)))
    if quant is None:
        rep.add("qlora", False, reason=note + "; allow_standin is false")
    else:
        qdt = "fp16" if quant.get("compute_dtype", "fp16") == "fp16" else "fp32"
        run, pm, e = parity(f"qlora_{quant['type']}_{qdt}", qdt, quant)
        free(run, e)
        run, pm, _, e = tuned("fp32", dict(quant, compute_dtype="fp32"))
        rep.add("qlora_adapter_order", backend=quant["type"], note=note, **_order(run, pm))
        free(run, e)

    if device.type == "cuda":
        # #4474 check 1 for LoRA in fp32: same export, same initial adapter
        # values (copied from the GPU run, so RNG differences between devices
        # cannot matter), per-step losses within the fp32 tolerance.
        import torch
        g_run, g_pm, _, g_e = tuned()
        init = {n: p.detach().cpu().clone() for n, p in g_pm.named_parameters() if p.requires_grad}
        g_run.run()
        g_losses = np.array(g_run.losses)
        free(g_run, g_e)
        e = harness.build_encoder(name, enc_cfg, fx, "fp32", "cpu")
        t = harness.build_tables(fx, e)
        c_run, c_pm, *_ = harness.tuned_run(fx, e, t, dict(cfg, device="cpu"), "cpu", ex, seed,
                                            lora_cfg, opt_t)
        with torch.no_grad():
            for n, p in c_pm.named_parameters():
                if n in init:
                    p.copy_(init[n])
        c_run.run()
        diff = float(np.abs(g_losses - np.array(c_run.losses)).max())
        rep.add("cpu_baseline", diff <= tols["fp32"], max_loss_diff=diff, tol=tols["fp32"])
        free(c_run, e)
    else:
        rep.skip("cpu_baseline", "needs --device gpu (GPU vs CPU)")

    for k_ in ("slot_layer", "swi_replay", "jax_loop_parity"):
        rep.pending(k_, PENDING[k_])
    ok, by_status = rep.verdict()
    write_json(out / "result.json", {"phase": 4, "passed": ok, "by_status": by_status,
                                     "checks": rep.checks})
    print(f"phase 4 {'PASSED' if ok else 'FAILED'}: {len(by_status['passed'])} passed, "
          f"failed {by_status['failed']}, skipped {by_status['skipped']}, "
          f"pending {by_status['pending']}; wrote {out}")
    sys.exit(0 if ok else 1)


def _order(run, pm):
    r = lora_checks.adapter_gradient_order(run, pm)
    return {"ok": r["passed"], "failures": r["failures"][:5], "matrices": r["matrices"]}


if __name__ == "__main__":
    main()

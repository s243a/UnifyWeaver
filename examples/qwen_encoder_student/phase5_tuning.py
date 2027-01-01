#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 5: tuning, one change at a time, query side only.

Proposal, "Order of work" 5, with AdamW in the PyTorch runner:
  5.0 frozen baselines rerun in this runner (subject and control);
  5.1 LoRA on an fp16 base, rank r_small on q/v (plus, if `control_lora`
      is set, the matched LoRA on the control encoder, q/v at the same
      rank, trainable counts reported);
  5.2 QLoRA at the same rank and targets: NON-INFERIORITY against 5.1
      with the declared delta;
  5.3 rank r_small vs r_large on q/v: WIN rule;
  5.4 only if 5.3 wins ON VALIDATION (or `force_all7: true`, for exercising the code):
      rank r_large on all seven projections vs r_large on q/v: WIN rule;
  5.5 query side plus node_vec, then the stop-gradient shared tower:
      pending (#4478 tensor parameters; gated), reported as such.
With `from_previous: true` (default) the contract and dtype come from
phase 1, delta from phase1/delta.json (its sha256 is recorded), and
QLoRA's candidate table from phase 2; missing outputs fail the phase.
A rank change holds alpha/r fixed when `lora.alpha_over_rank` is given
(recommended), else alpha; the record says which. If NF4 cannot run and
`allow_standin` is false, the phase fails before training.
Held-out KL at the declared step is the primary metric; secondary
metrics are reported with their own intervals. The full fine-tune is
phase 6 and deferred: there is no code for it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, decisions, harness, stats  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.record import Timer, peak_memory, reset_peak  # noqa: E402
from qes.stubs import PENDING  # noqa: E402

SEC = ("top1", "expected_hops", "argmax_hops")


def main(argv=None):
    cfg, fx, out = cli.setup(5, __doc__, argv)
    device = cli.device_of(cfg)
    t = cfg["tuning"]
    step = int(cfg["run"]["evaluated_step"])
    bs = cfg.get("bootstrap", {})
    bkw = {"resamples": int(bs.get("resamples", 10000)), "seed": int(bs.get("seed", 0))}
    inh = harness.inherit(cfg, fx, phase2=True)
    delta = inh["delta"]
    qcfg = dict(cfg.get("quantization", {}))
    if qcfg.get("compute_dtype", "auto") == "auto":   # NF4 computes in the dtype phase 1 chose
        qcfg["compute_dtype"] = inh["dtype"]
    quant, note = harness.resolve_quant("nf4", qcfg, device, bool(cfg.get("allow_standin", False)))
    if quant is None:                       # fail before any training, not after
        raise SystemExit(f"{note}; allow_standin is false, so the QLoRA step cannot run")
    exps = harness.exports(cfg, fx)
    subject, control = cfg["subject_encoder"], cfg.get("control_encoder")
    encs = cfg["encoders"]
    base_dtype = inh["dtype"]
    opt = t["optimizer"]
    results, kl = {"phase": 5, "dataset": fx.handoff_ref(), "delta": delta, "evaluated_step": step, "bootstrap": bkw,
                   "inherited": inh}, {}
    comparison = {"delta": delta, "delta_sha256": inh["delta_sha256"], "evaluated_step": step,
                  "bootstrap": bkw, "seeds": list(cfg["seeds"])}
    gc_on = bool(t.get("gradient_checkpointing", False))

    def record_one(tag, seed, enc, tables, run, tune, ref, timer, peak, fitted):
        rec = harness.make_record(
            fx=fx, enc=enc, tables=tables, runner=run, export=exps[seed], seed=seed, cfg=cfg,
            tune=tune, device=device, dtype=base_dtype, timer=timer, fitted=fitted,
            comparison=dict(comparison, reference_run=ref),
            runner_flags={"gradient_checkpointing": gc_on, "input_requires_grad_hook": True},
            notes=[note] if note and tune.get("mode") == "qlora" else [])
        rec["measured"]["peak_memory"] = dict(peak, scope=f"{tag} seed {seed}")
        write_json(out / "runs" / f"{tag}_s{seed}.json", rec)

    mem = harness.ArmMemory(device)

    # 5.0 frozen baselines in this runner, with AdamW (student group only)
    for name in [subject] + ([control] if control else []):
        mem.start(f"frozen_{name}")
        timer = Timer()
        reset_peak(device)
        enc = harness.build_encoder(name, encs[name], fx, base_dtype, device, timer=timer)
        with timer("encode"):
            tables = harness.build_tables(fx, enc)
        runners = harness.train_frozen(fx, tables, cfg, device, exps,
                                       optimizer=dict(opt, name="adamw"))
        peak = peak_memory(device)
        tag = f"frozen_{name}"
        kl[tag] = runners
        for seed, r in runners.items():
            record_one(tag, seed, enc, tables, r, {"mode": "frozen"}, None, timer, peak,
                       harness.save_fitted(out / "fitted" / f"{tag}_s{seed}", r))
        enc.release()
        del enc, tables
        mem.end(tag)

    def tuned(tag, name, lora, quant=None, table_quant=None, ref=None):
        mem.start(tag)
        runners, n = {}, None
        for seed, ex in exps.items():
            timer = Timer()
            reset_peak(device)
            enc = harness.build_encoder(name, encs[name], fx, base_dtype, device,
                                        quantization=quant, timer=timer)
            tenc = enc if table_quant in (None, quant) else harness.build_encoder(
                name, encs[name], fx, base_dtype, device, quantization=table_quant, timer=timer)
            with timer("encode"):
                tables = harness.build_tables(fx, tenc)
            run, pm, spec, tok, n = harness.tuned_run(
                fx, enc, tables, cfg, device, ex, seed, lora, opt, gradient_checkpointing=gc_on)
            run.run()
            peak = peak_memory(device)
            runners[seed] = run
            tune = {"mode": "qlora" if quant else "lora", **spec, "trainable_parameters": n}
            fitted = harness.save_fitted(out / "fitted" / f"{tag}_s{seed}", run, pm)
            record_one(tag, seed, enc, tables, run, tune, ref, timer, peak, fitted)
            # Evaluations are already in run.evals (NumPy): drop every device tensor.
            run.release()
            if tenc is not enc:
                tenc.release()
            enc.release()
            del enc, tenc, tables, pm, tok
        mem.end(tag)
        kl[tag] = runners
        results.setdefault("trainable_parameters", {})[tag] = n
        return runners

    def held(tag, metric="kl"):
        return harness.stack(kl[tag], step, "heldout", metric)

    def secondary(a, b):
        return {m: stats.paired_bootstrap(held(a, m), held(b, m), **bkw) for m in SEC}

    rs, rl = int(t["rank_small"]), int(t["rank_large"])
    lora = dict(t.get("lora", {}), targets=["q_proj", "v_proj"], roles=["query"])
    results["rank_change_holds_fixed"] = "alpha_over_rank" if "alpha_over_rank" in lora else "alpha"
    a = f"lora_{base_dtype}_r{rs}_qv"
    tuned(a, subject, dict(lora, rank=rs), ref=f"frozen_{subject}")
    results["5.1"] = {"run": a, "vs_frozen": stats.wins(held(a), held(f"frozen_{subject}"), **bkw)}
    if control and t.get("control_lora", True):
        c = f"lora_{base_dtype}_r{rs}_qv_{control}"
        tuned(c, control, dict(lora, rank=rs), ref=f"frozen_{control}")
        results["5.1"]["matched_control"] = {"run": c, "subject_vs_control": stats.wins(held(a), held(c), **bkw)}

    table = inh["qlora_table"]               # 'nf4' or 'base', from the phase 2 grid
    b = f"qlora_{quant['type']}_r{rs}_qv"
    tuned(b, subject, dict(lora, rank=rs), quant=quant,
          table_quant=quant if table == "nf4" else {"type": "none"}, ref=a)
    results["5.2"] = {"run": b, "backend": quant["type"], "note": note,
                      "table": table if table == "nf4" else base_dtype,
                      "non_inferiority_vs_lora": stats.non_inferior(held(b), held(a), delta, **bkw),
                      "non_inferiority_vs_lora_validation": stats.non_inferior(
                          harness.stack(kl[b], step, "validation"),
                          harness.stack(kl[a], step, "validation"), delta, **bkw),
                      "note_on_splits": "verdict reported on held-out; no later step reads it",
                      "secondary_vs_lora": secondary(b, a)}

    c64 = f"lora_{base_dtype}_r{rl}_qv"
    tuned(c64, subject, dict(lora, rank=rl), ref=a)
    gate, gate_v = decisions.rank_gate(kl[c64], kl[a], step, **bkw)   # validation decides
    win = stats.wins(held(c64), held(a), **bkw)                       # held-out: report only
    results["5.3"] = {"run": c64, "large_vs_small_validation_DECIDES": gate_v,
                      "large_vs_small_heldout_report_only": win, "secondary": secondary(c64, a)}

    if gate or t.get("force_all7", False):
        d7 = f"lora_{base_dtype}_r{rl}_all7"
        tuned(d7, subject, dict(lora, rank=rl, targets=["all7"]), ref=c64)
        results["5.4"] = {"run": d7, "forced": not gate,
                          "all7_vs_qv": stats.wins(held(d7), held(c64), **bkw),
                          "secondary": secondary(d7, c64)}
    else:
        results["5.4"] = {"not_run": "rank r_large did not win on q/v on validation (gate)"}
    results["5.5"] = {"pending": [PENDING["step_b_node_vec"], PENDING["shared_tower"]]}
    results["heldout_kl_mean"] = {k: float(held(k).mean()) for k in kl}
    results["memory_between_arms"] = mem.arms
    write_json(out / "result.json", results)
    if mem.failed:
        raise SystemExit(f"GPU memory did not return to its level after arms {mem.failed} "
                         f"(see memory_between_arms in result.json)")
    for k, v in results["heldout_kl_mean"].items():
        print(f"{k:32s} held-out KL {v:.6f}")
    print(f"5.2 {results['5.2'].get('non_inferiority_vs_lora', {}).get('passed', results['5.2'].get('skipped'))}; "
          f"5.3 gate (validation)={gate}, held-out win={win['passed']}; wrote {out}")


if __name__ == "__main__":
    main()

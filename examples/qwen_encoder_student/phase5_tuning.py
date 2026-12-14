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
  5.4 only if 5.3 wins (or `force_all7: true`, for exercising the code):
      rank r_large on all seven projections vs r_large on q/v: WIN rule;
  5.5 query side plus node_vec, then the stop-gradient shared tower:
      pending (#4478 tensor parameters; gated), reported as such.
Held-out KL at the declared step is the primary metric; secondary
metrics are reported with their own intervals. The full fine-tune is
phase 6 and deferred: there is no code for it.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, harness, stats  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.record import Timer, reset_peak  # noqa: E402
from qes.stubs import PENDING  # noqa: E402

SEC = ("top1", "expected_hops", "argmax_hops")


def main():
    cfg, fx, out = cli.setup(5, __doc__)
    device = cli.device_of(cfg)
    t = cfg["tuning"]
    step = int(cfg["run"]["evaluated_step"])
    bs = cfg.get("bootstrap", {})
    bkw = {"resamples": int(bs.get("resamples", 10000)), "seed": int(bs.get("seed", 0))}
    d = cfg.get("delta", {})
    delta = float(d["absolute"]) if d.get("absolute") is not None else \
        float(json.loads(Path(cli.resolve_path(d["delta_from"], cfg, fx)).read_text())["delta"])
    exps = harness.exports(cfg, fx)
    subject, control = cfg["subject_encoder"], cfg.get("control_encoder")
    encs = cfg["encoders"]
    base_dtype = t.get("base_dtype", "fp16")
    opt = t["optimizer"]
    results, kl = {"phase": 5, "delta": delta, "evaluated_step": step, "bootstrap": bkw}, {}
    comparison = {"delta": delta, "evaluated_step": step, "bootstrap": bkw, "seeds": list(cfg["seeds"])}

    def record_all(tag, enc, tables, runners, tune, ref, timer, dtype, notes=()):
        for seed, r in runners.items():
            write_json(out / "runs" / f"{tag}_s{seed}.json", harness.make_record(
                fx=fx, enc=enc, tables=tables, runner=r, export=exps[seed], seed=seed, cfg=cfg,
                tune=tune, device=device, dtype=dtype, timer=timer,
                comparison=dict(comparison, reference_run=ref),
                runner_flags={"gradient_checkpointing": bool(t.get("gradient_checkpointing", False))},
                notes=notes))

    # 5.0 frozen baselines in this runner, with AdamW (student group only)
    for name in [subject] + ([control] if control else []):
        timer = Timer()
        reset_peak(device)
        with timer("encode"):
            enc = harness.build_encoder(name, encs[name], fx, base_dtype, device)
            tables = harness.build_tables(fx, enc)
        with timer("train"):
            runners = harness.train_frozen(fx, tables, cfg, device, exps,
                                           optimizer=dict(opt, name="adamw"))
        kl[f"frozen_{name}"] = runners
        record_all(f"frozen_{name}", enc, tables, runners, {"mode": "frozen"}, None, timer, base_dtype)
        enc.release()

    def tuned(tag, name, lora, quant=None, table_quant=None, ref=None):
        timer = Timer()
        runners, n, notes, spec = {}, None, [], None
        for seed, ex in exps.items():
            reset_peak(device)
            with timer("encode"):
                enc = harness.build_encoder(name, encs[name], fx, base_dtype, device, quantization=quant)
                tenc = enc if table_quant in (None, quant) else harness.build_encoder(
                    name, encs[name], fx, base_dtype, device, quantization=table_quant)
                tables = harness.build_tables(fx, tenc)
            run, pm, spec, tok, n = harness.tuned_run(
                fx, enc, tables, cfg, device, ex, seed, lora, opt,
                gradient_checkpointing=bool(t.get("gradient_checkpointing", False)))
            with timer("train"):
                run.run()
            runners[seed] = run
            tune = {"mode": "qlora" if quant else "lora", **spec, "trainable_parameters": n}
            write_json(out / "runs" / f"{tag}_s{seed}.json", harness.make_record(
                fx=fx, enc=enc, tables=tables, runner=run, export=ex, seed=seed, cfg=cfg,
                tune=tune, device=device, dtype=base_dtype, timer=timer,
                comparison=dict(comparison, reference_run=ref),
                runner_flags={"gradient_checkpointing": bool(t.get("gradient_checkpointing", False)),
                              "input_requires_grad_hook": True}, notes=notes))
            # Evaluations are already in run.evals; free the model before the next run.
            run.q.model = None
            if tenc is not enc:
                tenc.release()
            enc.release()
        kl[tag] = runners
        results.setdefault("trainable_parameters", {})[tag] = n
        return runners

    def held(tag, metric="kl"):
        return harness.stack(kl[tag], step, "heldout", metric)

    def secondary(a, b):
        return {m: stats.paired_bootstrap(held(a, m), held(b, m), **bkw) for m in SEC}

    rs, rl = int(t["rank_small"]), int(t["rank_large"])
    lora = dict(t.get("lora", {}), targets=["q_proj", "v_proj"], roles=["query"])
    a = f"lora_{base_dtype}_r{rs}_qv"
    tuned(a, subject, dict(lora, rank=rs), ref=f"frozen_{subject}")
    results["5.1"] = {"run": a, "vs_frozen": stats.wins(held(a), held(f"frozen_{subject}"), **bkw)}
    if control and t.get("control_lora", True):
        c = f"lora_{base_dtype}_r{rs}_qv_{control}"
        tuned(c, control, dict(lora, rank=rs), ref=f"frozen_{control}")
        results["5.1"]["matched_control"] = {"run": c, "subject_vs_control": stats.wins(held(a), held(c), **bkw)}

    quant, note = harness.resolve_quant("nf4", cfg.get("quantization", {}), device,
                                        bool(cfg.get("allow_standin", False)))
    if quant is None:
        results["5.2"] = {"skipped": note}
    else:
        tq = quant if t.get("qlora_table", "nf4") == "nf4" else None
        b = f"qlora_{quant['type']}_r{rs}_qv"
        tuned(b, subject, dict(lora, rank=rs), quant=quant,
              table_quant=tq if tq is not None else {"type": "none"}, ref=a)
        results["5.2"] = {"run": b, "backend": quant["type"], "note": note,
                          "table": t.get("qlora_table", "nf4"),
                          "non_inferiority_vs_lora": stats.non_inferior(held(b), held(a), delta, **bkw),
                          "secondary_vs_lora": secondary(b, a)}

    c64 = f"lora_{base_dtype}_r{rl}_qv"
    tuned(c64, subject, dict(lora, rank=rl), ref=a)
    win = stats.wins(held(c64), held(a), **bkw)
    results["5.3"] = {"run": c64, "large_vs_small": win, "secondary": secondary(c64, a)}

    if win["passed"] or t.get("force_all7", False):
        d7 = f"lora_{base_dtype}_r{rl}_all7"
        tuned(d7, subject, dict(lora, rank=rl, targets=["all7"]), ref=c64)
        results["5.4"] = {"run": d7, "forced": not win["passed"],
                          "all7_vs_qv": stats.wins(held(d7), held(c64), **bkw),
                          "secondary": secondary(d7, c64)}
    else:
        results["5.4"] = {"not_run": "rank r_large did not win on q/v (gate)"}
    results["5.5"] = {"pending": [PENDING["step_b_node_vec"], PENDING["shared_tower"]]}
    results["heldout_kl_mean"] = {k: float(held(k).mean()) for k in kl}
    write_json(out / "result.json", results)
    for k, v in results["heldout_kl_mean"].items():
        print(f"{k:32s} held-out KL {v:.6f}")
    print(f"5.2 {results['5.2'].get('non_inferiority_vs_lora', {}).get('passed', results['5.2'].get('skipped'))}; "
          f"5.3 win={win['passed']}; wrote {out}")


if __name__ == "__main__":
    main()

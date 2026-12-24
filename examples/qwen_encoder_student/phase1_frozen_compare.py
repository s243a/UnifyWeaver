#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 1: frozen Qwen against frozen MiniLM, and the fp16 check.

Proposal, "Order of work" 1:
  1. control: MiniLM fp16 against fp32 (a failure is the card or driver);
  2. Qwen fp16 health check (max |hidden| per layer vs 65,504, cosine
     fp16 vs fp32 >= threshold, non-finite -> sticky error flag); the
     model dtype is fp16 if it passes, else fp32 (`dtype: auto`);
  3. cosine spread with and without centering;
  4. contract ablation per encoder within the same trial budget, chosen
     on VALIDATION KL at the declared step (never on held-out);
  5. frozen Qwen vs frozen MiniLM on held-out KL (win rule), the fixed
     default Qwen contract reported beside the selected one, secondary
     metrics with their own intervals;
  6. the margin delta, from frozen fp16 Qwen's validation KL, written to
     delta.json for phases 2 and 5.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from qes import cli, harness, stats  # noqa: E402
from qes.common import StickyErrorFlag, write_json  # noqa: E402
from qes.health import fp16_health  # noqa: E402
from qes.record import Timer, peak_memory, reset_peak  # noqa: E402
from qes.tables import cosine_spread  # noqa: E402


def health_pair(name, enc_cfg, fx, device, hcfg, flag):
    e16 = harness.build_encoder(name, enc_cfg, fx, "fp16", device)
    e32 = harness.build_encoder(name, enc_cfg, fx, "fp32", device)
    texts = fx.query_texts[: int(hcfg.get("sample", 32))]
    try:
        return fp16_health(e16, e32, texts, cos_threshold=float(hcfg.get("cos_threshold", 0.999)),
                           headroom=float(hcfg.get("headroom", 1.0)), flag=flag)
    finally:
        e16.release()
        e32.release()


def main(argv=None):
    cfg, fx, out = cli.setup(1, __doc__, argv)
    if (out / "delta.json").exists():
        # delta is fixed once, before any NF4 run; it is never overwritten.
        raise SystemExit(f"{out / 'delta.json'} exists: delta is locked once phase 1 has run. "
                         f"Use a new --output-dir to recompute it.")
    device = cli.device_of(cfg)
    flag = StickyErrorFlag()               # the runs' sticky flag
    health_flag = StickyErrorFlag()        # fp16 health: decides the dtype, does not fail the run
    encs = cfg["encoders"]
    control, subject = cfg["control_encoder"], cfg["subject_encoder"]
    hcfg = cfg.get("health", {})
    result = {"phase": 1, "dataset": fx.handoff_ref()}

    htimer = Timer()
    with htimer("health"):
        result["control_fp16"] = health_pair(control, encs[control], fx, device, hcfg, health_flag)
        result["subject_fp16"] = health_pair(subject, encs[subject], fx, device, hcfg, health_flag)
    result["fp16_health_flag"] = health_flag.reasons
    if not result["control_fp16"]["passed"]:
        result["diagnosis"] = ("control (MiniLM) failed fp16: suspect the card or driver, "
                               "not the subject encoder")
    healthy = result["subject_fp16"]["passed"] and result["control_fp16"]["passed"]
    dtype = cfg.get("dtype", "auto")
    if dtype == "auto":
        dtype = "fp16" if healthy else "fp32"
        if not healthy:
            result["fallback"] = "fp16 health check failed; every table and run below is fp32"
    elif dtype == "fp16" and not healthy:
        write_json(out / "result.json", result)
        raise SystemExit("dtype: fp16 was forced but the fp16 health check failed "
                         "(see result.json); use dtype: auto or fp32")
    result["dtype"] = dtype
    print(f"control fp16 passed={result['control_fp16']['passed']} "
          f"subject fp16 passed={result['subject_fp16']['passed']} -> dtype {dtype}")

    exps = harness.exports(cfg, fx)
    step = int(cfg["run"]["evaluated_step"])
    budget = int(cfg["trial_budget"])
    equal = bool(cfg.get("trial_budget_equal", True))
    chosen, per_variant, spreads, kept, timers = {}, {}, {}, {}, {}
    counts = {n: len(encs[n].get("variants") or [{"name": "default"}]) for n in (control, subject)}
    for n, c in counts.items():
        if c > budget or (equal and c != budget):
            raise SystemExit(f"{n}: {c} variants; the trial budget is {budget} "
                             f"({'exactly' if equal else 'at most'}) for every encoder")
    result["trial_budget"] = {"budget": budget, "equal": equal, "variants_per_encoder": counts}
    if not equal and len(set(counts.values())) > 1:
        result["trial_budget"]["deviation"] = "encoders had different numbers of trials"
    for name in (control, subject):
        variants = encs[name].get("variants") or [{"name": "default"}]
        per_variant[name] = {}
        for v in variants:
            over = {k: val for k, val in v.items() if k != "name"}
            timer = Timer()                 # per variant: load, encode, train
            reset_peak(device)
            enc = harness.build_encoder(name, encs[name], fx, dtype, device,
                                        contract_overrides=over, timer=timer)
            with timer("encode"):
                tables = harness.build_tables(fx, enc)
            with timer("train"):
                runners = harness.train_frozen(fx, tables, cfg, device, exps)
            peak = peak_memory(device)
            val = harness.stack(runners, step, "validation")
            per_variant[name][v["name"]] = {
                "validation_kl": float(val.mean()),
                "heldout_kl_reported_not_used_for_selection":
                    float(harness.stack(runners, step, "heldout").mean()),
                "contract": enc.contract.to_dict()}
            kept[(name, v["name"])] = (enc, tables, runners)
            timers[(name, v["name"])] = (timer, peak)
            if v["name"] == "default":
                raw, _ = enc.pooled(enc.tokens(fx.query_texts, "query"))
                spreads[name] = {"uncentered": cosine_spread(raw),
                                 "centered": cosine_spread(raw - enc.centers["query"])}
            enc.release()
        best = select_on_validation(per_variant[name])
        chosen[name] = best
        print(f"{name}: validation KL per variant "
              f"{ {k: round(x['validation_kl'], 6) for k, x in per_variant[name].items()} } -> {best}")
    result.update(variants=per_variant, chosen=chosen, cosine_spread=spreads)
    result["selected_contract"] = {n: per_variant[n][chosen[n]]["contract"] for n in chosen}

    bs = cfg.get("bootstrap", {})
    bkw = {"resamples": int(bs.get("resamples", 10000)), "seed": int(bs.get("seed", 0))}
    held = {k: harness.stack(v[2], step, "heldout") for k, v in kept.items()}
    s_best, c_best = (subject, chosen[subject]), (control, chosen[control])
    result["comparison"] = {
        "evaluated_step": step, "seeds": list(cfg["seeds"]), **bkw,
        "subject_selected_vs_control": stats.wins(held[s_best], held[c_best], **bkw),
        "control_vs_subject_selected": stats.wins(held[c_best], held[s_best], **bkw),
    }
    if (subject, "default") in held:
        result["comparison"]["subject_default_vs_control"] = stats.wins(
            held[(subject, "default")], held[c_best], **bkw)
    sec = {}
    for metric in ("top1", "expected_hops", "argmax_hops"):
        a = harness.stack(kept[s_best][2], step, "heldout", metric)
        b = harness.stack(kept[c_best][2], step, "heldout", metric)
        sec[metric] = stats.paired_bootstrap(a, b, **bkw)
    result["comparison"]["secondary_subject_minus_control"] = sec

    # delta from the frozen subject's VALIDATION KL (selected contract)
    dcfg = cfg.get("delta", {})
    sel_val = harness.stack(kept[s_best][2], step, "validation")
    note = None if dtype == "fp16" else "fp16 failed the health check; delta uses the fp32 run"
    delta = stats.delta_from_validation(sel_val, float(dcfg.get("fraction", 0.02)), dcfg.get("absolute"))
    write_json(out / "delta.json", {"delta": delta, "from": f"{subject}/{chosen[subject]} {dtype} "
                                    f"validation KL at step {step}", "fraction": dcfg.get("fraction", 0.02),
                                    "absolute": dcfg.get("absolute"), "note": note, "dtype": dtype,
                                    "dataset": fx.handoff_ref(),
                                    "subject_contract": result["selected_contract"][subject]})
    result["delta"] = delta

    for (name, var), (enc, tables, runners) in kept.items():
        timer, peak = timers[(name, var)]
        for t, tab in tables.items():
            tab.save(out / "tables" / f"{name}_{var}_{t}")
        for seed, r in runners.items():
            fitted = harness.save_fitted(out / "fitted" / f"{name}_{var}_s{seed}", r)
            rec = harness.make_record(
                fx=fx, enc=enc, tables=tables, runner=r, export=exps[seed], seed=seed, cfg=cfg,
                tune={"mode": "frozen"}, device=device, dtype=dtype, timer=timer, fitted=fitted,
                comparison={"declared": cfg.get("comparison", {}), "evaluated_step": step,
                            "bootstrap": bkw, "seeds": list(cfg["seeds"])})
            rec["measured"]["peak_memory"] = dict(peak, scope=f"variant {name}/{var}")
            write_json(out / "runs" / f"{name}_{var}_s{seed}.json", rec)
    result["health_wall_time_s"] = htimer.phases
    result["sticky_error"] = flag.reasons
    write_json(out / "result.json", result)
    print(f"held-out win (subject over control): "
          f"{result['comparison']['subject_selected_vs_control']['passed']}; delta={delta:.6g}; "
          f"wrote {out}")
    flag.check()


def select_on_validation(variants):
    """The variant with the lowest validation KL (held-out is never used)."""
    return min(variants, key=lambda k: variants[k]["validation_kl"])


if __name__ == "__main__":
    main()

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
from qes.record import Timer  # noqa: E402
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


def main():
    cfg, fx, out = cli.setup(1, __doc__)
    device = cli.device_of(cfg)
    timer, flag = Timer(), StickyErrorFlag()
    encs = cfg["encoders"]
    control, subject = cfg["control_encoder"], cfg["subject_encoder"]
    hcfg = cfg.get("health", {})
    result = {"phase": 1}

    with timer("health"):
        result["control_fp16"] = health_pair(control, encs[control], fx, device, hcfg, flag)
        result["subject_fp16"] = health_pair(subject, encs[subject], fx, device, hcfg, flag)
    if not result["control_fp16"]["passed"]:
        result["diagnosis"] = ("control (MiniLM) failed fp16: suspect the card or driver, "
                               "not the subject encoder")
    dtype = cfg.get("dtype", "auto")
    if dtype == "auto":
        dtype = "fp16" if result["subject_fp16"]["passed"] and result["control_fp16"]["passed"] else "fp32"
    result["dtype"] = dtype
    print(f"control fp16 passed={result['control_fp16']['passed']} "
          f"subject fp16 passed={result['subject_fp16']['passed']} -> dtype {dtype}")

    exps = harness.exports(cfg, fx)
    step = int(cfg["run"]["evaluated_step"])
    budget = int(cfg["trial_budget"])
    chosen, per_variant, spreads, kept = {}, {}, {}, {}
    for name in (control, subject):
        variants = encs[name].get("variants") or [{"name": "default"}]
        if len(variants) > budget:
            raise SystemExit(f"{name}: {len(variants)} variants exceed the trial budget {budget}")
        per_variant[name] = {}
        for v in variants:
            over = {k: val for k, val in v.items() if k != "name"}
            with timer("encode"):
                enc = harness.build_encoder(name, encs[name], fx, dtype, device, contract_overrides=over)
                tables = harness.build_tables(fx, enc)
            with timer("train"):
                runners = harness.train_frozen(fx, tables, cfg, device, exps)
            val = harness.stack(runners, step, "validation")
            per_variant[name][v["name"]] = {"validation_kl": float(val.mean()),
                                            "contract": enc.contract.to_dict()}
            kept[(name, v["name"])] = (enc, tables, runners)
            if v["name"] == "default":
                raw, _ = enc.pooled(enc.tokens(fx.query_texts, "query"))
                spreads[name] = {"uncentered": cosine_spread(raw),
                                 "centered": cosine_spread(raw - enc.centers["query"])}
            enc.release()
        best = min(per_variant[name], key=lambda k: per_variant[name][k]["validation_kl"])
        chosen[name] = best
        print(f"{name}: validation KL per variant "
              f"{ {k: round(x['validation_kl'], 6) for k, x in per_variant[name].items()} } -> {best}")
    result.update(variants=per_variant, chosen=chosen, cosine_spread=spreads)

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

    # delta from frozen fp16 subject validation KL (selected contract)
    dcfg = cfg.get("delta", {})
    sel_val = harness.stack(kept[s_best][2], step, "validation")
    note = None if dtype == "fp16" else "fp16 failed the health check; delta uses the fp32 run"
    delta = stats.delta_from_validation(sel_val, float(dcfg.get("fraction", 0.02)), dcfg.get("absolute"))
    write_json(out / "delta.json", {"delta": delta, "from": f"{subject}/{chosen[subject]} {dtype} "
                                    f"validation KL at step {step}", "fraction": dcfg.get("fraction", 0.02),
                                    "absolute": dcfg.get("absolute"), "note": note,
                                    "subject_contract": kept[s_best][0].contract.to_dict()})
    result["delta"] = delta

    for (name, var), (enc, tables, runners) in kept.items():
        for t, tab in tables.items():
            tab.save(out / "tables" / f"{name}_{var}_{t}")
        for seed, r in runners.items():
            rec = harness.make_record(
                fx=fx, enc=enc, tables=tables, runner=r, export=exps[seed], seed=seed, cfg=cfg,
                tune={"mode": "frozen"}, device=device, dtype=dtype, timer=timer,
                comparison={"declared": cfg.get("comparison", {}), "evaluated_step": step,
                            "bootstrap": bkw, "seeds": list(cfg["seeds"])})
            write_json(out / "runs" / f"{name}_{var}_s{seed}.json", rec)
    result["sticky_error"] = flag.reasons
    write_json(out / "result.json", result)
    print(f"held-out win (subject over control): "
          f"{result['comparison']['subject_selected_vs_control']['passed']}; delta={delta:.6g}; "
          f"wrote {out}")
    flag.check()


if __name__ == "__main__":
    main()

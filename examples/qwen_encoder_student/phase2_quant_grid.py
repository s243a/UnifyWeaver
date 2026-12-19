#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 2: the frozen 2 x 2 quantization grid.

{fp16, NF4} query encoder x {fp16, NF4} folder table, scored with the
frozen student (proposal, "The frozen quantization grid"). Every cell
is judged against fp16/fp16 by the non-inferiority rule on held-out KL
at the declared step: PASS iff the upper bound of the paired-bootstrap
95 % interval on the mean KL increase is below delta. Secondary metrics
(top-1, expected and argmax hops) are reported with their own intervals
and do not change a verdict.

QLoRA's candidate table is DECIDED on validation KL (qes.decisions); the
held-out verdict of each cell is computed and reported only.

NF4 is bitsandbytes NF4 when it runs on the device. Where it does not,
the phase FAILS (exit 1) unless `allow_standin: true`, in which case the
stand-in fake quantizer is used and every output is labelled
`standin_nf4` (not an NF4 result).

With `from_previous: true` (default) the subject's contract, the dtype
and delta come from this run's phase 1 outputs (missing -> fail); delta's
sha256 goes into every record. `from_previous: false` takes
`delta.absolute` and `dtype` from the config.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, decisions, harness, stats  # noqa: E402
from qes.common import StickyErrorFlag, write_json  # noqa: E402
from qes.record import Timer  # noqa: E402

# "base" is the unquantized dtype phase 1 chose (fp16, or fp32 after a failed
# health check).
CELLS = {("base", "base"): "baseline", ("base", "nf4"): "candidate side alone",
         ("nf4", "base"): "query side alone", ("nf4", "nf4"): "both (QLoRA's default)"}


def main(argv=None):
    cfg, fx, out = cli.setup(2, __doc__, argv)
    device = cli.device_of(cfg)
    flag = StickyErrorFlag()
    inh = harness.inherit(cfg, fx)
    delta = inh["delta"]
    name = cfg["subject_encoder"]
    enc_cfg = cfg["encoders"][name]
    qcfg = dict(cfg.get("quantization", {}))
    if qcfg.get("compute_dtype", "auto") == "auto":   # NF4 computes in the dtype phase 1 chose
        qcfg["compute_dtype"] = inh["dtype"]
    allow = bool(cfg.get("allow_standin", False))
    quant, note = harness.resolve_quant("nf4", qcfg, device, allow)
    result = {"phase": 2, "dataset": fx.handoff_ref(), "delta": delta, "delta_from": inh["delta_source"],
              "delta_sha256": inh["delta_sha256"], "nf4_backend": None, "inherited": inh}
    if quant is None:
        result["failed"] = note
        write_json(out / "result.json", result)
        raise SystemExit(f"{note}; allow_standin is false, so phase 2 cannot run")
    result["nf4_backend"] = quant["type"]
    if note:
        result["nf4_note"] = note
        print(note)
    base_dtype = inh["dtype"]
    lab = {"base": base_dtype, "nf4": quant["type"]}
    timer = Timer()
    encs = {"base": harness.build_encoder(name, enc_cfg, fx, base_dtype, device, timer=timer),
            "nf4": harness.build_encoder(name, enc_cfg, fx, base_dtype, device, quantization=quant,
                                         timer=timer)}
    exps = harness.exports(cfg, fx)
    step = int(cfg["run"]["evaluated_step"])
    bs = cfg.get("bootstrap", {})
    bkw = {"resamples": int(bs.get("resamples", 10000)), "seed": int(bs.get("seed", 0))}
    runs, timers = {}, {}
    for (qk, tk) in CELLS:
        ctimer = Timer()
        with ctimer("encode"):
            tables = harness.build_tables(fx, encs[qk], encs[tk])
        with ctimer("train"):
            runs[(qk, tk)] = (tables, harness.train_frozen(fx, tables, cfg, device, exps))
        timers[(qk, tk)] = ctimer
        for t, tab in tables.items():
            tab.save(out / "tables" / f"q{lab[qk]}_t{lab[tk]}_{t}")
    # Decision on VALIDATION (qes.decisions); held-out verdicts are report-only.
    choice, val_verdicts = decisions.qlora_table({k: v[1] for k, v in runs.items()}, step, delta, **bkw)
    base = harness.stack(runs[("base", "base")][1], step, "heldout")
    cells = {}
    for (qk, tk), label in CELLS.items():
        tables, runners = runs[(qk, tk)]
        kl = harness.stack(runners, step, "heldout")
        key = f"q_{qk}__t_{tk}"
        cell = {"label": label, "query": lab[qk], "table": lab[tk], "heldout_kl": float(kl.mean()),
                "validation_kl": float(harness.stack(runners, step, "validation").mean())}
        if (qk, tk) != ("base", "base"):
            cell["non_inferiority_validation_DECIDES"] = val_verdicts[(qk, tk)]
            cell["non_inferiority_heldout_report_only"] = stats.non_inferior(kl, base, delta, **bkw)
            cell["secondary_vs_baseline_heldout"] = {
                m: stats.paired_bootstrap(harness.stack(runners, step, "heldout", m),
                                          harness.stack(runs[("base", "base")][1], step, "heldout", m),
                                          **bkw)
                for m in ("top1", "expected_hops", "argmax_hops")}
        cells[key] = cell
        for seed, r in runners.items():
            fitted = harness.save_fitted(out / "fitted" / f"{key}_s{seed}", r)
            rec = harness.make_record(
                fx=fx, enc=encs[qk], tables=tables, runner=r, export=exps[seed], seed=seed,
                cfg=cfg, tune={"mode": "frozen"}, device=device, dtype=base_dtype,
                timer=Timer.merged(timer, timers[(qk, tk)]), fitted=fitted,
                comparison={"reference_run": "q_base__t_base", "delta": delta,
                            "delta_sha256": inh["delta_sha256"], "evaluated_step": step,
                            "decision_split": "validation", "bootstrap": bkw,
                            "seeds": list(cfg["seeds"])},
                notes=[note] if note else [])
            write_json(out / "runs" / f"{key}_s{seed}.json", rec)
    for e in encs.values():
        e.release()
    result["cells"] = cells
    result["base_dtype"] = base_dtype
    rec = {"nf4": "NF4 folder table (QLoRA's default)",
           "base": f"{base_dtype} folder table, declared with its own quantization field",
           None: "no cell with an NF4 query encoder passes the margin on validation"}[choice]
    table = choice
    result["qlora_candidate_table"] = rec
    result["qlora_table"] = table
    result["sticky_error"] = flag.reasons
    write_json(out / "result.json", result)
    for k, c in cells.items():
        ni = c.get("non_inferiority_validation_DECIDES")
        print(f"{k:18s} val KL={c['validation_kl']:.6f} held-out KL={c['heldout_kl']:.6f} "
              + (f"val upper={ni['interval']['hi']:.6f} < delta={delta:.6f}: {ni['passed']}" if ni else "baseline"))
    print(f"QLoRA candidate table: {rec}; wrote {out}")
    flag.check()


if __name__ == "__main__":
    main()

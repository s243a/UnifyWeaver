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

NF4 is bitsandbytes NF4 when it runs on the device. Where it does not,
the cells are SKIPPED with the reason, unless `allow_standin: true`, in
which case the stand-in fake quantizer is used and every output is
labelled `standin_nf4` (not an NF4 result).

delta: `delta.absolute` in the config, else delta.json from phase 1
(`delta_from`). It must be fixed before this phase runs.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, harness, stats  # noqa: E402
from qes.common import StickyErrorFlag, write_json  # noqa: E402
from qes.record import Timer  # noqa: E402

CELLS = {("fp16", "fp16"): "baseline", ("fp16", "nf4"): "candidate side alone",
         ("nf4", "fp16"): "query side alone", ("nf4", "nf4"): "both (QLoRA's default)"}


def load_delta(cfg, fx):
    d = cfg.get("delta", {})
    if d.get("absolute") is not None:
        return float(d["absolute"]), "config delta.absolute"
    path = Path(cli.resolve_path(d["delta_from"], cfg, fx))
    return float(json.loads(path.read_text())["delta"]), str(path)


def main():
    cfg, fx, out = cli.setup(2, __doc__)
    device = cli.device_of(cfg)
    timer, flag = Timer(), StickyErrorFlag()
    delta, delta_src = load_delta(cfg, fx)
    name = cfg["subject_encoder"]
    enc_cfg = cfg["encoders"][name]
    qcfg = cfg.get("quantization", {})
    quant, note = harness.resolve_quant("nf4", qcfg, device, bool(cfg.get("allow_standin", False)))
    result = {"phase": 2, "delta": delta, "delta_from": delta_src, "nf4_backend": None}
    if quant is None:
        result["skipped"] = note
        write_json(out / "result.json", result)
        print(note)
        return
    result["nf4_backend"] = quant["type"]
    if note:
        result["nf4_note"] = note
        print(note)
    base_dtype = cfg.get("dtype", "fp16")
    with timer("encode"):
        encs = {"fp16": harness.build_encoder(name, enc_cfg, fx, base_dtype, device),
                "nf4": harness.build_encoder(name, enc_cfg, fx, base_dtype, device, quantization=quant)}
    exps = harness.exports(cfg, fx)
    step = int(cfg["run"]["evaluated_step"])
    bs = cfg.get("bootstrap", {})
    bkw = {"resamples": int(bs.get("resamples", 10000)), "seed": int(bs.get("seed", 0))}
    runs = {}
    for (qk, tk), label in CELLS.items():
        with timer("encode"):
            tables = harness.build_tables(fx, encs[qk], encs[tk])
        with timer("train"):
            runs[(qk, tk)] = (tables, harness.train_frozen(fx, tables, cfg, device, exps))
        for t, tab in tables.items():
            tab.save(out / "tables" / f"q{qk}_t{tk}_{t}")
    base = harness.stack(runs[("fp16", "fp16")][1], step, "heldout")
    cells = {}
    for (qk, tk), label in CELLS.items():
        tables, runners = runs[(qk, tk)]
        kl = harness.stack(runners, step, "heldout")
        cell = {"label": label, "query": qk if qk == "fp16" else quant["type"],
                "table": tk if tk == "fp16" else quant["type"],
                "heldout_kl": float(kl.mean())}
        if (qk, tk) != ("fp16", "fp16"):
            cell["non_inferiority"] = stats.non_inferior(kl, base, delta, **bkw)
            cell["secondary_vs_baseline"] = {
                m: stats.paired_bootstrap(harness.stack(runners, step, "heldout", m),
                                          harness.stack(runs[("fp16", "fp16")][1], step, "heldout", m),
                                          **bkw)
                for m in ("top1", "expected_hops", "argmax_hops")}
        cells[f"q_{qk}__t_{tk}"] = cell
        for seed, r in runners.items():
            rec = harness.make_record(
                fx=fx, enc=encs[qk], tables=tables, runner=r, export=exps[seed], seed=seed,
                cfg=cfg, tune={"mode": "frozen"}, device=device, dtype=base_dtype, timer=timer,
                comparison={"reference_run": "q_fp16__t_fp16", "delta": delta,
                            "evaluated_step": step, "bootstrap": bkw, "seeds": list(cfg["seeds"])},
                notes=[note] if note else [])
            write_json(out / "runs" / f"q{qk}_t{tk}_s{seed}.json", rec)
    result["cells"] = cells
    ok = {k: c.get("non_inferiority", {}).get("passed", True) for k, c in cells.items()}
    if ok["q_nf4__t_nf4"]:
        rec = "NF4 folder table (QLoRA's default)"
    elif ok["q_nf4__t_fp16"]:
        rec = "fp16 folder table, declared with its own quantization field"
    else:
        rec = "no cell with an NF4 query encoder passes the margin"
    result["qlora_candidate_table"] = rec
    result["sticky_error"] = flag.reasons
    write_json(out / "result.json", result)
    for k, c in cells.items():
        ni = c.get("non_inferiority")
        print(f"{k:18s} KL={c['heldout_kl']:.6f} "
              + (f"upper={ni['interval']['hi']:.6f} < delta={delta:.6f}: {ni['passed']}" if ni else "baseline"))
    print(f"QLoRA candidate table: {rec}; wrote {out}")
    flag.check()


if __name__ == "__main__":
    main()

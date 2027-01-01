#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fixed-pooler comparison for frozen Qwen (dot's review of the #4485
pooling addendum). Separate from phase 1, so phase 1's trial budget is
unchanged.

  - One encoder (the subject), frozen. Only `pooling` varies: last_token,
    mean, position_weighted. Layer, final norm, end-of-text rule, padding,
    token limit, template and student training are held fixed.
  - Centering is refit on training texts for every pooler (build_encoder
    fits it per contract).
  - Selection is by validation KL at the evaluated step. Held-out KL is
    written to heldout_locked.json for the locked comparison and is not
    printed or used here.
  - No learned pooling, no tuning of Qwen.

    python pooler_compare.py --config configs/pooler_compare_local.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, harness  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.contract import POOLINGS  # noqa: E402
from qes.record import Timer, peak_memory, reset_peak  # noqa: E402

PHASE = "pooling"


def host_peak_rss_bytes():
    """Peak resident set size of this process so far (VmHWM), or None."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def main(argv=None):
    cfg, fx, out = cli.setup(PHASE, __doc__, argv)
    device = cli.device_of(cfg)
    name = cfg["subject_encoder"]
    enc_cfg = cfg["encoders"][name]
    poolers = list(cfg.get("poolers") or POOLINGS)
    bad = [p for p in poolers if p not in POOLINGS]
    if bad:
        raise SystemExit(f"unknown poolers {bad}; known: {POOLINGS}")
    dtype = cfg.get("dtype", "fp16")
    exps = harness.exports(cfg, fx)
    step = int(cfg["run"]["evaluated_step"])
    per, held = {}, {}
    for pooling in poolers:
        timer = Timer()
        reset_peak(device)
        enc = harness.build_encoder(name, enc_cfg, fx, dtype, device,
                                    contract_overrides={"pooling": pooling}, timer=timer)
        with timer("encode"):
            tables = harness.build_tables(fx, enc)
        with timer("train"):
            runners = harness.train_frozen(fx, tables, cfg, device, exps)
        val = harness.stack(runners, step, "validation")
        per[pooling] = {
            "validation_kl": float(val.mean()),
            "validation_kl_per_seed": {str(s): float(v.mean()) for s, v in zip(cfg["seeds"], val)},
            "contract": enc.contract.to_dict(),
            "contract_hash": enc.contract_hash(),
            "peak_gpu": peak_memory(device),
            "host_peak_rss_bytes_so_far": host_peak_rss_bytes(),
            "wall_time_s": timer.phases,
        }
        held[pooling] = {"heldout_kl": float(harness.stack(runners, step, "heldout").mean())}
        print(f"{pooling}: validation KL {per[pooling]['validation_kl']:.6g}")
        enc.release()
    chosen = min(per, key=lambda k: per[k]["validation_kl"])
    result = {"phase": PHASE, "dataset": fx.handoff_ref(), "subject_encoder": name,
              "dtype": dtype, "evaluated_step": step, "seeds": list(cfg["seeds"]),
              "encode_batch": enc_cfg.get("encode_batch", 64),
              "held_fixed": {k: v for k, v in enc_cfg["contract"].items() if k != "pooling"},
              "poolers": per, "chosen_on_validation": chosen,
              "heldout": "written to heldout_locked.json; not used for selection"}
    write_json(out / "result.json", result)
    write_json(out / "heldout_locked.json", {"note": "for the locked comparison only", **held})
    print(f"chosen on validation KL: {chosen}; wrote {out}")


if __name__ == "__main__":
    main()

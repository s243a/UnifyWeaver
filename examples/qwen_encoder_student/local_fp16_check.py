#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Local fp16 check (dot's next step): MiniLM control, then Qwen health.

Runs ONLY the two fp16 checks of phase 1 on the local GPU:
  1. control: MiniLM fp16 against fp32 (a failure is the card or driver);
  2. Qwen fp16 health: largest |hidden| per layer against 65,504, the
     fp16/fp32 cosine of pooled vectors against a threshold, non-finite
     values.
Synthetic text only: no --data, no bookmarks, no Colab. The weights must
be pinned (40-hex commit plus weight and tokenizer sha256, from the pins
file that pin_models.py writes); unpinned checkpoints are refused.
One model is in memory at a time (fp16 captured, released, then fp32).

Writes <output_dir>/synthetic/local_fp16_check/record.json: the verdicts,
per-layer maxima, cosines, the dtype the phase-1 rule would pick,
hardware (GPU, memory, compute capability, driver, CUDA, WSL or not),
library versions, pinned commits and hashes, peak GPU memory per encoder
and wall times. It contains no text from any dataset.

    python local_fp16_check.py [--config configs/local_fp16_check.yaml]
                               [--device gpu|cpu] [--output-dir DIR]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli, harness, record  # noqa: E402
from qes.common import load_config, write_json  # noqa: E402
from qes.data import synthetic_fixture  # noqa: E402
from qes.health import capture, compare  # noqa: E402
from qes.models import is_pinned  # noqa: E402
from qes.privacy import output_dir_for  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).with_name("configs") / "local_fp16_check.yaml"))
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--data", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.data is not None:
        p.error("--data is refused: this check runs on synthetic text only")
    return a


def merged_sources(cfg, config_path):
    """Encoders with the pins file's revision and hashes filled in."""
    encs = cfg["encoders"]
    pins_name = cfg.get("pins_file")
    if pins_name:
        pins = load_config(Path(config_path).parent / pins_name)
        for name, pin in (pins.get("pins") or {}).items():
            if name in encs:
                encs[name]["source"].update({k: v for k, v in pin.items()
                                             if k in ("revision", "sha256", "tokenizer_sha256")})
    return encs


def main(argv=None):
    cli.quiet()
    a = parse(argv)
    cfg = load_config(a.config)
    if cfg.get("check") != "local_fp16":
        raise SystemExit(f"{a.config} is not a local_fp16 check config")
    if (cfg.get("data") or {}).get("kind", "synthetic") != "synthetic":
        raise SystemExit("this check runs on synthetic text only")
    encs = merged_sources(cfg, a.config)
    unpinned = [n for n, e in encs.items() if not is_pinned(e["source"])]
    if unpinned:
        raise SystemExit(f"unpinned weights for {unpinned}: run "
                         f"`python pin_models.py --config {a.config} --write` first "
                         f"(it fills {cfg.get('pins_file')} with the commit and sha256 values)")
    device = cli.device_of({"device": a.device})
    opts = {k: v for k, v in (cfg.get("data") or {}).items() if k != "kind"}
    fx = synthetic_fixture(**opts)
    root = output_dir_for(a.output_dir, fx.visibility)
    import os
    os.environ["QES_CACHE"] = str(root / "model_cache")
    out = root / "local_fp16_check"
    out.mkdir(parents=True, exist_ok=True)
    h = cfg.get("health", {})
    texts = fx.query_texts[: int(h.get("sample", 256))]
    t_all = time.perf_counter()
    rec = {"check": "local_fp16", "dataset": fx.handoff_ref(), "samples": len(texts),
           "texts": "synthetic (qes.data.synthetic_fixture); no dataset text",
           "config": cfg, "encoders": {}, "reports": {}}
    for name in (cfg["control_encoder"], cfg["subject_encoder"]):
        caps, info = {}, {}
        for dtype in ("fp16", "fp32"):
            record.reset_peak(device)
            t0 = time.perf_counter()
            enc = harness.build_encoder(name, encs[name], fx, dtype, device)
            t1 = time.perf_counter()
            caps[dtype] = capture(enc, texts, batch_size=int(h.get("batch_size", 64)))
            info[dtype] = {"load_s": t1 - t0, "encode_s": time.perf_counter() - t1,
                           "peak_memory": record.peak_memory(device)}
            if dtype == "fp32":
                rec["encoders"][name] = dict(record.encoder_fields(enc), contract=enc.contract.to_dict(),
                                             per_dtype=info)
            enc.release()
            del enc
        rec["reports"][name] = compare(caps["fp16"], caps["fp32"],
                                       cos_threshold=float(h.get("cos_threshold", 0.999)),
                                       headroom=float(h.get("headroom", 1.0)))
    c, s = rec["reports"][cfg["control_encoder"]], rec["reports"][cfg["subject_encoder"]]
    rec["verdict"] = {
        "control_passed": c["passed"], "subject_passed": s["passed"],
        "dtype_phase1_would_pick": "fp16" if c["passed"] and s["passed"] else "fp32",
        "diagnosis": None if c["passed"] else "control failed: suspect the card or driver",
    }
    rec["hardware"] = record.hardware(device)
    rec["library_versions"] = record.library_versions()
    rec["wall_time_s"] = time.perf_counter() - t_all
    path = write_json(out / "record.json", rec)
    for n, r in rec["reports"].items():
        print(f"{n}: fp16 passed={r['passed']} cos_min={r['cos_min']:.6f} "
              f"max|hidden|={max(r['absmax_per_layer_fp16']):.1f} non-finite layers={r['nonfinite_layers']}")
    print(f"dtype phase 1 would pick: {rec['verdict']['dtype_phase1_would_pick']}; "
          f"wall {rec['wall_time_s']:.1f} s; wrote {path}")


if __name__ == "__main__":
    main()

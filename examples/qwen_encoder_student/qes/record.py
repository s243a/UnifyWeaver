# SPDX-License-Identifier: MIT OR Apache-2.0
"""The run record (proposal, "What the run record adds"; #4474 "The run record").

Every field the proposal lists is present. A field that does not apply to
a run is written as None with the reason in `notes`, never dropped.
"""

import os
import platform
import resource
import subprocess
import time

from .common import sha256_json


def library_versions():
    out = {}
    for mod in ("torch", "transformers", "peft", "bitsandbytes", "jax", "numpy", "tokenizers"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = None
    return out


def host_kind():
    from .privacy import hosted_notebook
    hosted = hosted_notebook()
    if hosted:
        tier = os.environ.get("COLAB_TIER") or os.environ.get("COLAB_GPU") or "unknown"
        return f"{hosted} (tier: {tier})"
    try:
        if "microsoft" in open("/proc/version").read().lower():
            return "local (WSL)"
    except OSError:
        pass
    return "local"


def hardware(device):
    import torch
    hw = {"device": str(device), "host_kind": host_kind(), "platform": platform.platform(),
          "cpu": platform.processor() or platform.machine(),
          "gpu_name": None, "gpu_memory_bytes": None, "compute_capability": None,
          "driver": None, "cuda_version": torch.version.cuda}
    if getattr(device, "type", str(device)) == "cuda":
        props = torch.cuda.get_device_properties(device)
        hw.update(gpu_name=props.name, gpu_memory_bytes=props.total_memory,
                  compute_capability=f"{props.major}.{props.minor}")
        try:
            hw["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip() or None
        except (OSError, subprocess.TimeoutExpired):
            pass
    return hw


def reset_peak(device):
    import torch
    if getattr(device, "type", "") == "cuda":
        # torch 2.15 rejects an explicit device ("Invalid device argument")
        # when CUDA is not yet initialised in this process; init is idempotent.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device):
    """Peak dedicated device memory on CUDA; host max RSS on CPU (labelled)."""
    import torch
    if getattr(device, "type", "") == "cuda":
        torch.cuda.init()
        return {"kind": "cuda_max_memory_allocated", "bytes": torch.cuda.max_memory_allocated(device),
                "reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"kind": "host_max_rss (cpu run; not device memory)",
            "bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


class Timer:
    def __init__(self):
        self.phases = {}

    @classmethod
    def merged(cls, *timers):
        t = cls()
        for x in timers:
            for k, v in x.phases.items():
                t.phases[k] = t.phases.get(k, 0.0) + v
        return t

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                timer.phases[name] = timer.phases.get(name, 0.0) + time.perf_counter() - self.t
        return _T()


REQUIRED = (
    "encoder", "contract", "tables", "truncation_fraction", "tune", "quantize",
    "optimizer", "comparison", "sampler", "hardware", "dtype", "runner_flags",
    "library_versions", "measured", "spec_hash", "fixture", "seed", "steps", "start",
    "fitted",
)


def build_record(**fields):
    """Assemble and validate a run record. Missing required fields raise."""
    missing = [k for k in REQUIRED if k not in fields]
    if missing:
        raise ValueError(f"run record missing fields: {missing}")
    rec = dict(fields)
    rec.setdefault("notes", [])
    rec["record_sha256"] = sha256_json({k: v for k, v in rec.items() if k != "measured"})
    return rec


def encoder_fields(enc):
    """Encoder name, checkpoint revision and sha256, tokenizer sha256."""
    s = enc.source
    return {"name": enc.name, "source_kind": s["kind"], "path": s.get("path"),
            "revision": s.get("revision"), "resolved_commit": s.get("resolved_commit"),
            "revision_pinned": s.get("revision_pinned"), "sha256": s["sha256"],
            "sha256_kind": "sha256 of the sorted JSON map {weight file: sha256 of its bytes}",
            "weight_files": s.get("weight_files"), "tokenizer_files": s.get("tokenizer_files"),
            "sha256_verified": s["sha256_verified"],
            "tokenizer_revision": s.get("revision"), "tokenizer_sha256": s["tokenizer_sha256"],
            "tokenizer_sha256_verified": s["tokenizer_sha256_verified"]}


def contract_fields(enc):
    c = enc.contract.to_dict()
    c["centering_sha256_per_role"] = enc.center_hashes()
    c["contract_hash"] = enc.contract_hash()
    return c

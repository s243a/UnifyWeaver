# SPDX-License-Identifier: MIT OR Apache-2.0
"""Common command line of the phase entry points.

    python phaseN_*.py --config configs/phaseN_*.yaml [--device gpu|cpu]
                       [--data PATH] [--output-dir DIR]

--device is the existing `--device gpu|cpu` runner option (#4469);
there is no other placement option. --data is the dataset file John
supplies; it overrides `data:` in the config. Outputs go to
<output_dir>/<visibility>/<phase>/, so public and private runs never
share a directory.

Colab (`colab:` in the config):
  mount_drive: false   default. The dataset is copied in by explicit
                       path; Drive is not mounted. If true, Google Drive
                       is mounted at /content/drive before the dataset is
                       read. With a mount, ANY code in the notebook,
                       including the agent driving it, can read all of
                       Drive.
  dataset_sha256: ...  optional; the dataset file must hash to it.
"""

import argparse
import os
import sys
from pathlib import Path

from .common import load_config, sha256_file, write_json
from .data import fixture_from_config
from .privacy import hosted_notebook, output_dir_for


def quiet():
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # needed by torch.use_deterministic_algorithms(True) on CUDA (cuBLAS)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def parse(phase, doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--config", required=True)
    p.add_argument("--device", choices=("gpu", "cpu"), default=None,
                   help="overrides `device:` in the config")
    p.add_argument("--data", default=None, help="dataset JSON file (overrides `data:`)")
    p.add_argument("--output-dir", default=None, help="overrides `output_dir:`")
    a = p.parse_args()
    cfg = load_config(a.config)
    if cfg.get("phase") != phase:
        p.error(f"{a.config} is a phase {cfg.get('phase')} config, not phase {phase}")
    cfg["device"] = a.device or cfg.get("device", "cpu")
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    return a, cfg


def maybe_mount_drive(cfg):
    colab = cfg.get("colab") or {}
    if not colab.get("mount_drive", False):
        return False
    if hosted_notebook() not in ("colab",):
        print("colab.mount_drive is set but this is not Colab; not mounting", file=sys.stderr)
        return False
    print("WARNING: mounting Google Drive. Any code in this notebook, including the "
          "agent driving it, can now read all of Drive.", file=sys.stderr)
    from google.colab import drive  # noqa: only on Colab
    drive.mount("/content/drive")
    return True


def setup(phase, doc):
    """Parse, mount if asked, load the dataset (guarded), make the output dir."""
    quiet()
    args, cfg = parse(phase, doc)
    mounted = maybe_mount_drive(cfg)
    data_path = args.data or (cfg.get("data") or {}).get("path")
    expect = (cfg.get("colab") or {}).get("dataset_sha256")
    if data_path and expect and sha256_file(data_path) != expect:
        raise SystemExit(f"{data_path} does not hash to colab.dataset_sha256")
    fx = fixture_from_config(cfg.get("data"), args.data)
    out = output_dir_for(cfg.get("output_dir", "outputs"), fx.visibility) / f"phase{phase}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config_used.json", dict(cfg, _drive_mounted=mounted,
                                              _dataset_path=data_path))
    print(f"phase {phase}: dataset visibility={fx.visibility} sha256={fx.fixture_hash()[:12]} "
          f"folders={fx.n_folders} queries={len(fx.query_ids)} device={cfg['device']} out={out}")
    return cfg, fx, Path(out)


def resolve_path(template, cfg, fx):
    """Paths in configs may use {output_dir} and {visibility}."""
    return template.format(output_dir=cfg.get("output_dir", "outputs"), visibility=fx.visibility)


def device_of(cfg):
    from .common import select_device
    return select_device(cfg["device"])

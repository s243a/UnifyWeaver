# SPDX-License-Identifier: MIT OR Apache-2.0
"""Common command line of the phase entry points.

    python phaseN_*.py --config configs/phaseN_*.yaml [--device gpu|cpu]
                       [--data PATH] [--output-dir DIR] [--allow-private-local]

--device is the existing `--device gpu|cpu` runner option (#4469);
there is no other placement option. --data is the dataset file John
supplies; it overrides `data:` in the config. Outputs, and the cache of
tiny models and tokenizers trained on the dataset's texts, go to
<output_dir>/<visibility>/, so public and private runs never share a
directory. --allow-private-local is the explicit opt-in a dataset not
marked public needs; it is refused on a hosted notebook anyway.

Colab (`colab:` in the config):
  mount_drive: false   default. The dataset is copied in by explicit
                       path. The scripts never mount Drive themselves (a
                       mount from a `!python` subprocess cannot reach the
                       notebook). If John sets true, he mounts Drive in a
                       notebook cell first (README); the run records
                       whether /content/drive is mounted and REFUSES to run
                       while it is mounted and mount_drive is false. With a
                       mount, ANY code in the notebook, including the agent
                       driving it, can read all of Drive.
  dataset_sha256: ...  optional; the dataset file must hash to it.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from .common import load_config, sha256_file, sha256_json, write_json
from .data import fixture_from_config
from .privacy import PrivateDataRefused, hosted_notebook, output_dir_for

DRIVE = "/content/drive"


def quiet():
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # needed by torch.use_deterministic_algorithms(True) on CUDA (cuBLAS)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def parse(phase, doc, argv=None):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--config", required=True)
    p.add_argument("--device", choices=("gpu", "cpu"), default=None,
                   help="overrides `device:` in the config")
    p.add_argument("--data", default=None, help="dataset JSON file (overrides `data:`)")
    p.add_argument("--output-dir", default=None, help="overrides `output_dir:`")
    p.add_argument("--allow-private-local", action="store_true",
                   help="opt in to a dataset not marked public (refused on hosted notebooks)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if cfg.get("phase") != phase:
        p.error(f"{a.config} is a phase {cfg.get('phase')} config, not phase {phase}")
    cfg["device"] = a.device or cfg.get("device", "cpu")
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    return a, cfg


def drive_state(cfg, ismount=os.path.ismount):
    """Check the Drive mount against the declared `colab.mount_drive`.

    Returns {'declared': bool, 'mounted': bool}. Refuses a mounted Drive
    that was not declared. The scripts never mount it themselves.
    """
    declared = bool((cfg.get("colab") or {}).get("mount_drive", False))
    mounted = bool(ismount(DRIVE))
    if mounted and not declared:
        raise PrivateDataRefused(
            f"{DRIVE} is mounted but colab.mount_drive is false: unmount it "
            f"(drive.flush_and_unmount()) or set mount_drive: true deliberately")
    if declared and not mounted and hosted_notebook():
        print(f"note: colab.mount_drive is true but {DRIVE} is not mounted; mount it in a "
              f"notebook cell if the dataset lives on Drive", file=sys.stderr)
    return {"declared": declared, "mounted": mounted}


def setup(phase, doc, argv=None):
    """Parse, check the mount, load the dataset (guarded), make the output dir."""
    quiet()
    args, cfg = parse(phase, doc, argv)
    drive = drive_state(cfg)
    data_path = args.data or (cfg.get("data") or {}).get("path")
    expect = (cfg.get("colab") or {}).get("dataset_sha256")
    if data_path and expect and sha256_file(data_path) != expect:
        raise SystemExit(f"{data_path} does not hash to colab.dataset_sha256")
    fx = fixture_from_config(cfg.get("data"), args.data, args.allow_private_local)
    root = output_dir_for(cfg.get("output_dir", "outputs"), fx.visibility)
    # Tiny models' tokenizers are trained on the dataset's texts: keep them
    # with that visibility's outputs, never in a shared cache.
    os.environ["QES_CACHE"] = str(root / "model_cache")
    out = root / f"phase{phase}"
    out.mkdir(parents=True, exist_ok=True)
    cfg["_root"] = str(root)
    write_json(out / "config_used.json", dict(cfg, _drive=drive, _dataset_path=data_path,
                                              _dataset_file_sha256=fx.file_sha256))
    cfg["_drive"] = drive
    print(f"phase {phase}: dataset visibility={fx.visibility} sha256={fx.fixture_hash()[:12]} "
          f"folders={fx.n_folders} queries={len(fx.query_ids)} device={cfg['device']} out={out}")
    return cfg, fx, Path(out)


def resolve_path(template, cfg, fx):
    """Paths in configs may use {output_dir} and {visibility}."""
    return template.format(output_dir=cfg.get("output_dir", "outputs"), visibility=fx.visibility)


def previous(cfg, phase, name="result.json"):
    """Read an earlier phase's output from this run's <output_dir>/<visibility>/."""
    path = Path(cfg["_root"]) / f"phase{phase}" / name
    if not path.exists():
        raise SystemExit(f"{path} is missing: run phase {phase} first (or set "
                         f"from_previous: false and declare the values in the config)")
    return json.loads(path.read_text()), sha256_file(path)


# Keys that change fitted values (#4474's sorting rule). Device, dtype,
# output paths, Colab options, report_every and eval_at are runner
# options or comparison settings, recorded elsewhere; seeds and steps are
# the run request, recorded beside the hash.
SPEC_RUN_KEYS = ("tau", "l2", "init", "experts", "batch", "optimizer", "prng", "student_dtype")
SPEC_TOP_KEYS = ("encoders", "subject_encoder", "control_encoder", "lora", "tuned_optimizer",
                 "quantization", "allow_standin", "tuning")


def spec_view(cfg):
    view = {k: cfg[k] for k in SPEC_TOP_KEYS if k in cfg}
    view["run"] = {k: cfg["run"][k] for k in SPEC_RUN_KEYS if k in cfg.get("run", {})}
    if "tuning" in view:
        view["tuning"] = {k: v for k, v in view["tuning"].items() if k != "gradient_checkpointing"}
    return view


def spec_hash(cfg):
    return sha256_json(spec_view(cfg))


def device_of(cfg):
    from .common import select_device
    return select_device(cfg["device"])

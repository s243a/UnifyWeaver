#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fill or verify the pinned commits and sha256 values of checkpoint sources.

    python pin_models.py --config configs/local_fp16_check.yaml          # print
    python pin_models.py --config configs/local_fp16_check.yaml --write  # fill the pins file
    python pin_models.py --config configs/local_fp16_check.yaml --verify # re-download, compare

For each `kind: checkpoint` encoder it downloads the snapshot (the same
files the harness loads) at the pinned commit, or at `main` while the pin
is still PIN_ME, and computes the weight and tokenizer hashes exactly as
the harness does. --write records the resolved 40-hex commit and both
hashes in the config's `pins_file`. Needs access to the model hub.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402

from qes.common import load_config  # noqa: E402
from qes.models import PLACEHOLDER, SNAPSHOT_PATTERNS, dir_hashes  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    pins_path = Path(a.config).parent / cfg["pins_file"]
    pins = load_config(pins_path) if pins_path.exists() else {}
    pins.setdefault("pins", {})
    from huggingface_hub import snapshot_download
    bad = []
    for name, enc in cfg["encoders"].items():
        src = enc["source"]
        if src.get("kind") != "checkpoint":
            continue
        pin = pins["pins"].get(name, {})
        rev = pin.get("revision") or PLACEHOLDER
        local = Path(snapshot_download(src["path"], revision="main" if rev == PLACEHOLDER else rev,
                                       allow_patterns=SNAPSHOT_PATTERNS))
        w, t = dir_hashes(local)
        found = {"path": src["path"], "revision": local.name, "sha256": w, "tokenizer_sha256": t}
        print(f"{name}: {found}")
        if a.verify:
            diff = [k for k in ("revision", "sha256", "tokenizer_sha256") if pin.get(k) != found[k]]
            if diff:
                bad.append((name, diff))
        pins["pins"][name] = found
    if a.verify:
        if bad:
            raise SystemExit(f"pins do not match: {bad}")
        print("pins verified")
    elif a.write:
        header = ("# Pinned by pin_models.py. Public model metadata only.\n"
                  "# Verify with: python pin_models.py --config <config> --verify\n")
        pins_path.write_text(header + yaml.safe_dump(pins, sort_keys=True))
        print(f"wrote {pins_path}")


if __name__ == "__main__":
    main()

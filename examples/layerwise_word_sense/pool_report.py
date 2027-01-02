# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Write the development run's report from its finished fits. It never fits anything.

pool_run.py finished all 35 fits, then stopped in its report step: Store.get() gives
float64, and BERT's masked-word head holds float32. The run's receipt names the digest
of every module that a number depends on, so pool_run.py may not be edited: the saved
fits belong to exactly that code. This module leaves it as it is and does one thing
more, which its output names. It hands the head the same states as float32, the type
they were saved in, after checking that no value changes.

    python3 examples/layerwise_word_sense/pool_report.py --receipt R.json --states S.npz --work DIR \\
        --out examples/layerwise_word_sense/results/dev_run_v1.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pool_plan as Pl  # noqa: E402
import pool_run as Pr  # noqa: E402

WHAT = "BERT's masked-word head was given the stored states as float32, as they were saved, not as float64. No value changed"
ORIGINAL = Pr.bert_mlm


def single(store):
    """The same store, whose states come out in the type they were saved in."""
    def get(masks):
        H = store.get(masks)
        h = H.astype(np.float32)
        if not np.array_equal(h, H):
            raise ValueError("a state is not a float32 number")
        return h
    return SimpleNamespace(get=get)


def bert_mlm(data, model, ids):
    return ORIGINAL(SimpleNamespace(plan=data.plan, dic=data.dic, store=single(data.store)), model, ids)


def no_fit(*_):
    raise ValueError("a fit is missing: this only reports")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a.split("=")[0] in ("--start", "--delta", "--shard", "--export-only") for a in argv) or "--out" not in argv \
            or "--work" not in argv:
        raise SystemExit("this only writes a report: --receipt, --states, --work and --out")
    out = Path(argv[argv.index("--out") + 1])
    work = Path(argv[argv.index("--work") + 1])
    missing = [f.name for f in Pl.fits() if not (work / f"{f.name}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fits are missing, first {missing[0]}")
    for flag in ("--receipt", "--states"):
        if flag in argv and not Path(argv[argv.index(flag) + 1]).exists():
            raise SystemExit(f"no such file for {flag}")
    part = out.with_name(out.name + ".part")
    argv[argv.index("--out") + 1] = str(part)
    with mock.patch.object(Pr, "bert_mlm", bert_mlm), mock.patch.object(Pr, "fit", no_fit):
        code = Pr.main(argv)
    r = json.loads(part.read_text())
    r["report_step"] = {"module": Path(__file__).name, "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "differs_from_pool_run": WHAT}
    part.write_text(json.dumps(r, indent=1, sort_keys=True, allow_nan=False) + "\n")
    part.replace(out)
    return code


if __name__ == "__main__":
    sys.exit(main())

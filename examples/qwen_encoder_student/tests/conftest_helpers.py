# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared setup for the tests: offline, quiet, a scratch model cache."""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("QES_CACHE", str(Path(tempfile.gettempdir()) / "qes_test_model_cache"))

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft"))
TORCH_SKIP = "needs torch, transformers and peft (see requirements.txt)"

QWEN = {"source": {"kind": "tiny_random", "family": "qwen2", "seed": 0, "hidden": 64,
                   "layers": 3, "heads": 4, "kv_heads": 2},
        "contract": {"dim": 64}}
BERT = {"source": {"kind": "tiny_random", "family": "bert", "seed": 0, "hidden": 32,
                   "layers": 2, "heads": 4},
        "contract": {"dim": 32, "final_norm": False, "pooling": "mean", "eos": "none",
                     "normalize": "l2", "max_tokens": 256, "add_special_tokens": True}}


def run_cfg(steps=8, report_every=4, eval_at=(0, 8), batch=8, opt=None, tau=1.0):
    return {"run": {"tau": tau, "l2": 0.01, "batch": batch, "steps": steps,
                    "report_every": report_every, "eval_at": list(eval_at),
                    "evaluated_step": steps, "optimizer": opt or {"name": "sgd", "lr": 0.1}},
            "seeds": [7]}

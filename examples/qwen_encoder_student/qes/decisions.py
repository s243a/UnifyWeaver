# SPDX-License-Identifier: MIT OR Apache-2.0
"""Decisions that steer later runs. They read VALIDATION KL only.

dot's rule (review 2 of #4486): held-out data never enters a decision;
it is reported only. The decisions that feed later work are:

- phase 1: the contract per encoder (lowest validation KL) and delta
  (2 % of validation KL) -- in phase1_frozen_compare.py;
- phase 2: QLoRA's candidate folder table -- `qlora_table`;
- phase 5: whether rank 64 on all seven projections is tried -- `rank_gate`.

Held-out verdicts (the grid cells, QLoRA non-inferiority, rank win, Qwen
vs MiniLM) are still computed and reported beside these, but nothing
downstream reads them. Each function here takes the runners and reads
the validation split itself, so a caller cannot pass held-out by
mistake.
"""

from . import stats
from .harness import stack

SPLIT = "validation"


def qlora_table(cells, step, delta, **bkw):
    """cells: {('base'|'nf4', 'base'|'nf4'): runners}. Returns (choice, verdicts).

    choice: 'nf4' if NF4 query + NF4 table is non-inferior to base/base on
    validation, else 'base' if NF4 query + base table is, else None.
    """
    base = stack(cells[("base", "base")], step, SPLIT)
    verdicts = {k: stats.non_inferior(stack(r, step, SPLIT), base, delta, **bkw)
                for k, r in cells.items() if k != ("base", "base")}
    if verdicts[("nf4", "nf4")]["passed"]:
        return "nf4", verdicts
    if verdicts[("nf4", "base")]["passed"]:
        return "base", verdicts
    return None, verdicts


def rank_gate(large, small, step, **bkw):
    """Whether the large rank wins on q/v on validation (then all seven are tried)."""
    v = stats.wins(stack(large, step, SPLIT), stack(small, step, SPLIT), **bkw)
    return v["passed"], v

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/locked_run_v1.png from the locked run's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def main():
    d = json.loads((HERE / "locked_run_v1.json").read_text())
    pr, joint, x = d["secondary"]["projection"], d["H1"]["beside_it"]["joint"], np.arange(1, 13)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor="white", sharey=True)
    for a, half, name in ((axes[0], "partial", "Partly hidden sentences"), (axes[1], "intact", "Whole sentences")):
        h, mixed = d["H1"][half], np.array(pr["projection_by_layer"][half][1:])
        # the mixed arm's word identity is 1 here, so its sense given the word is its joint score
        if abs(mixed.mean() - joint[half]["mixed"]) > 1e-4:
            raise ValueError("sense and joint differ in the mixed arm")
        a.plot(x, pr["raw_states_by_layer"][half][1:], color=INK, lw=1.6, ls=(0, (4, 2)), label="Raw states, no projection (sense only)")
        a.plot(x, mixed, color=BLUE, lw=2, marker="o", ms=4.5, label="Trained on the mixture")
        a.plot(x, mixed - np.array(joint[half]["difference_by_layer"]["mean"]), color=ORANGE, lw=2, marker="s", ms=4.5,
               label="Trained on whole sentences only")
        a.set_title(f"{name}\nmixture minus whole only: {h['diff']:+.3f}, 95% interval {h['ci95'][0]:+.3f} to {h['ci95'][1]:+.3f}",
                    loc="left", fontsize=11, color=INK)
        a.set_ylim(0.8, 1.0)
        a.set_xticks(x)
        a.set_xlabel("BERT layer", color=SOFT)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Share with the right word and sense", color=SOFT)
    axes[1].legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK)
    fig.text(0.01, 0.01, "Locked test, 48 families, three seeds averaged. The axis starts at 0.8. The intervals are for the mean over layers 1 to 12.",
             color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "locked_run_v1.png", dpi=150)


if __name__ == "__main__":
    main()

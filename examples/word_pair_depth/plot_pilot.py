# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/pair_pilot_v1.png from the pilot's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def main():
    d = json.loads((HERE / "pair_pilot_v1.json").read_text())
    acc, x = d["by setting"][d["decision"]["setting"]]["accuracy by layer"], np.arange(13)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="white", sharey=True)
    for a, part, title in ((axes[0], "new wording", "Sentence shapes it trained on, new wording"),
                           (axes[1], "new shape", "Two sentence shapes it never trained on")):
        for task, color, mark, name in (("partner", BLUE, "o", "Who did it with whom"), ("sense", ORANGE, "s", "Which sense one word has")):
            c = acc[task][part]
            a.fill_between(x, np.clip(c["low"], 0, 1), np.clip(c["high"], 0, 1), color=color, alpha=0.14, lw=0)
            a.plot(x, c["mean"], color=color, lw=2, marker=mark, ms=5, label=name)
        a.axhline(0.5, color=SOFT, lw=1)
        a.set_title(title, loc="left", fontsize=11.5, color=INK)
        a.set_ylim(0, 1.03)
        a.set_xticks(x)
        a.set_xlabel("BERT layer (0 = before any context)", color=SOFT)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Share right", color=SOFT)
    axes[0].text(12.1, 0.47, "guessing", color=SOFT, fontsize=9, ha="right", va="top")
    axes[0].legend(frameon=False, fontsize=10, loc="lower right", labelcolor=INK, bbox_to_anchor=(1, 0.08))
    fig.text(0.01, 0.01, "Practice run, 15 families, near clue, three seeds averaged. Shaded: 95% bands over families that hold for all layers together.",
             color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "pair_pilot_v1.png", dpi=150)


if __name__ == "__main__":
    main()

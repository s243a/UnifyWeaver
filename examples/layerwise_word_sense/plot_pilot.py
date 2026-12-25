# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/layer_pilot_v1.png from the pilot's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"


def main():
    d = json.loads((HERE / "layer_pilot_v1.json").read_text())["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, facecolor="white")
    x = list(range(13))
    cells = d["halfway/mixed"]["cells"]
    left = [("C2", "Target word hidden", ORANGE), ("C1", "Whole sentence", BLUE),
            ("C6", "Everything else hidden", AQUA)]
    for c, name, color in left:
        s = cells[f"crossed_v4/{c}/sense words"]["sense"]
        axes[0].fill_between(x, s["low"], s["high"], color=color, alpha=0.13, lw=0)
        axes[0].plot(x, s["mean"], color=color, lw=2, marker="o", ms=4.5, label=name)
    axes[0].axhline(0.5, color=SOFT, lw=1, ls=(0, (4, 3)))
    axes[0].text(0.0, 0.345, "guessing = 0.5", color=SOFT, fontsize=9)
    axes[0].set_title("Right sense of a known word\n192 crossed sentences, never trained on", loc="left",
                      fontsize=11, color=INK)
    for arm, name, color in (("halfway/mixed/rank64", "Rank-64 projection", INK),
                             ("halfway/mixed", "Full projection", BLUE)):
        s = d[arm]["cells"]["corpus_v2/C1/other words, never trained"]["word"]
        axes[1].fill_between(x, s["low"], s["high"], color=color, alpha=0.13, lw=0)
        axes[1].plot(x, s["mean"], color=color, lw=2, marker="o", ms=4.5, label=name)
    axes[1].set_title("Naming a visible word that was never trained on\n1 of 1,197 words, whole sentences", loc="left",
                      fontsize=11, color=INK)
    for a in axes:
        a.set_xticks(x)
        a.set_ylim(0, 1.03)
        a.set_xlabel("BERT layer (0 = input embeddings)", color=SOFT)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0, labelleft=True)
        for s in a.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Share right", color=SOFT)
    axes[0].legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, 0.02), labelcolor=INK)
    axes[1].legend(frameon=False, fontsize=9.5, loc="upper right", labelcolor=INK)
    fig.text(0.01, 0.01, "Development pilot on sentences already used in Part A. Bands: 95% bootstrap over families, "
             "descriptive only.", color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "layer_pilot_v1.png", dpi=150)


if __name__ == "__main__":
    main()

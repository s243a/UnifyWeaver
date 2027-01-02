# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/shape_development_v1.png from the development run's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def main():
    d = json.loads((HERE / "shape_development_v1.json").read_text())
    by, x = d["share right by shape and layer"]["partner"], np.arange(13)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="white", sharey=True)
    for a, kind, title in ((axes[0], "noun", "Practice kind 1: \"the news that …\""),
                           (axes[1], "conditional", "Practice kind 2: \"had … not …\"")):
        for low, high, name in ((3.5, 6.5, "low layers"), (7.5, 10.5, "high layers")):
            a.axvspan(low, high, color=GRID, alpha=0.6, lw=0)
            a.text((low + high) / 2, 1.055, name, color=SOFT, fontsize=9, ha="center", va="center")
        for shape, color, mark, name in (("nested", BLUE, "o", "One event inside the other"), ("side", ORANGE, "s", "Events side by side")):
            a.plot(x, by[kind][shape], color=color, lw=2, marker=mark, ms=5, label=name)
        a.axhline(0.5, color=SOFT, lw=1)
        m = d["by kind"][kind]
        a.set_title(f"{title}\nlow {m['low']:.2f}, high {m['high']:.2f}", loc="left", fontsize=11.5, color=INK)
        a.set_ylim(0, 1.09)
        a.set_yticks(np.arange(0, 1.01, 0.2))
        a.set_xticks(x)
        a.set_xlabel("BERT layer (0 = before any context)", color=SOFT)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Share right: who did it with whom", color=SOFT)
    axes[0].text(12.1, 0.475, "guessing", color=SOFT, fontsize=9, ha="right", va="top")
    axes[1].legend(frameon=False, fontsize=10, loc="lower right", labelcolor=INK, bbox_to_anchor=(1, 0.04))
    fig.text(0.01, 0.01, "Practice run on sentence shapes the readout never trained on. 16 sets of people, three seeds averaged. It decides nothing.",
             color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "shape_development_v1.png", dpi=150)


if __name__ == "__main__":
    main()

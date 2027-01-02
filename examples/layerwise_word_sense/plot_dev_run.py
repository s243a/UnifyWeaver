# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/dev_run_v1.png from the development run's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, GREEN, INK, SOFT, GRID = "#257de0", "#f47230", "#008a6e", "#191919", "#666666", "#e7e7e7"


def main():
    d = json.loads((HERE / "dev_run_v1.json").read_text())
    x = np.arange(13)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor="white")

    def partly(arm):                     # as H1 weighs them: C3, C4 and C5 equally, a marked clue left
        return np.mean([d["cells"][f"{arm} {c} clue left"]["joint"]["mean"] for c in ("C3 0.15", "C4 0.15", "C5")], 0)
    raw = np.mean([d["controls"][c]["raw_states"] for c in ("C3", "C4", "C5")], 0)
    a = axes[0]
    a.plot(x, raw, color=INK, lw=1.6, ls=(0, (4, 2)), label="Raw states, no projection (sense only)")
    a.plot(x, partly("mixed"), color=BLUE, lw=2, marker="o", ms=4.5, label="Trained on the mixture")
    a.plot(x, partly("intact"), color=ORANGE, lw=2, marker="s", ms=4.5, label="Trained on whole sentences only")
    a.set_ylim(0.45, 1.0)
    a.set_ylabel("Share right", color=SOFT)
    a.set_title("Right word and sense, partly masked sentences\n108 families, each scored by a model that never saw it",
                loc="left", fontsize=11, color=INK)
    a.legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK)

    a = axes[1]
    for kind, style, where in (("C6", "-", "all context hidden"), ("differing", (0, (2, 2)), "only the differing pieces hidden")):
        for arm, name, color, mark in (("mixed", "Mixture", BLUE, "o"), ("uniform", "Mixture and even odds", GREEN, "D")):
            s = d["doubt"][kind][arm]
            if kind == "C6":
                a.fill_between(x, s["low"], s["high"], color=color, alpha=0.13, lw=0)
            a.plot(x, s["mean"], color=color, lw=2, ls=style, marker=mark, ms=4.5, label=f"{name}, {where}")
    a.set_ylim(-0.05, 2.6)
    a.set_ylabel("Log loss above even odds (0 is right)", color=SOFT)
    a.set_title("Overconfidence where both senses look the same\none seed", loc="left", fontsize=11, color=INK)
    a.legend(frameon=False, fontsize=9.5, loc="upper right", labelcolor=INK)
    for a in axes:
        a.set_xticks(x)
        a.set_xlabel("BERT layer (0 = input embeddings)", color=SOFT)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(0.01, 0.01, "Development run on the practice sentences, not evidence for any hypothesis. Bands (solid lines, right): 95% bootstrap over families.",
             color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "dev_run_v1.png", dpi=150)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Draw results/shape_held_v1.png from the held-out run's JSON (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
NAMES = {"equative restrictive": '"The one who … was"', "question": '"Who …? X did."', "cleft": '"It was … who"',
         "perception": '"… saw X do it"', "complement": '"… told us that"'}


def main():
    d = json.loads((HERE / "shape_held_v1.json").read_text())
    by, x = d["share right by shape and layer"]["partner"], np.arange(13)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), facecolor="white", sharex=True, sharey=True)
    flat = axes.ravel()
    for i, kind in enumerate(d["kinds"]):
        a, m = flat[i], d["by kind"][kind]
        for low, high, name in ((3.5, 6.5, "low"), (7.5, 10.5, "high")):
            a.axvspan(low, high, color=GRID, alpha=0.6, lw=0)
            a.text((low + high) / 2, 1.06, name, color=SOFT, fontsize=9, ha="center", va="center")
        for shape, color, mark, name in (("nested", BLUE, "o", "One event inside the other"), ("side", ORANGE, "s", "Events side by side")):
            a.plot(x, by[kind][shape], color=color, lw=2, marker=mark, ms=4.5, label=name)
        a.axhline(0.5, color=SOFT, lw=1)
        a.set_title(f"{NAMES[kind]}\nlow {m['low']:.2f}, high {m['high']:.2f}", loc="left", fontsize=11, color=INK)
    last = flat[5]
    role = d["share right by layer"]
    last.plot(x, role["partner"], color=INK, lw=2, label="Who did it with whom")
    last.plot(x, role["role"], color=SOFT, lw=2, ls=(0, (4, 2)), label="Did this one person do it")
    last.axhline(0.5, color=SOFT, lw=1)
    last.set_title("All five kinds together\ntwo questions", loc="left", fontsize=11, color=INK)
    last.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK, bbox_to_anchor=(1, 0.03))
    flat[2].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK, bbox_to_anchor=(1, 0.01))
    for i, a in enumerate(flat):
        a.set_ylim(0, 1.1)
        a.set_yticks(np.arange(0, 1.01, 0.25))
        a.set_xticks(x)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0, labelbottom=True)
        for s in a.spines.values():
            s.set_visible(False)
        if i > 2:
            a.set_xlabel("BERT layer (0 = before any context)", color=SOFT)
        if i % 3 == 0:
            a.set_ylabel("Share right", color=SOFT)
    fig.text(0.01, 0.01, "The one held-out run: sentence shapes the readout never trained on. 24 sets of people, three seeds averaged. The line at 0.5 is guessing.",
             color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2)
    fig.savefig(HERE / "shape_held_v1.png", dpi=150)


if __name__ == "__main__":
    main()

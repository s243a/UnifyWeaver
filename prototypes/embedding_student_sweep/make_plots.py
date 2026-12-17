#!/usr/bin/env python3
"""Three summary plots from the committed result files. Writes plots/*.png."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False})
load = lambda n: json.load(open(os.path.join(HERE, n)))
save = lambda fig, n: (fig.savefig(os.path.join(HERE, "plots", n), dpi=200, bbox_inches="tight",
                                   facecolor="white"), plt.close(fig))

# 1. re-rankers: gain over no re-ranker, per student and list size
d = load("results_softmax_features.json")
rows = [("hop kernel", "Hop kernel"), ("single leak", "Single leak"),
        ("two-leak mix", "Two-leak mix"), ("student + hop + laplace", "Combined softmax")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, m in zip(axes, d["models"]):
    for j, (key, lab) in enumerate(rows):
        xs, ys, lo, hi = [], [], [], []
        for i, c in enumerate((10, 50, 120)):
            t = m["test"][key][f"hit@{c}"]["minus_none"]
            xs.append(i + (j - 1.5) * 0.17)
            ys.append(100 * t["minus_ref"])
            lo.append(100 * (t["minus_ref"] - t["minus_ref_ci95"][0]))
            hi.append(100 * (t["minus_ref_ci95"][1] - t["minus_ref"]))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=C[j], ms=7, lw=1.5, capsize=0,
                    label=lab, mec="white", mew=1)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(3), ["hit@10", "hit@50", "hit@120"])
    ax.set_title(f"Student: {m['name']}", fontsize=10, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Points gained over no re-ranker")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.6, -0.12), ncol=4)
fig.suptitle("Re-rankers on the fresh-split test items (bars: 95% interval)", x=0.07, y=1.03, ha="left",
             fontsize=11)
save(fig, "rerankers.png")

# 2. ideal one-hop transfer per child against the number of children
d = load("results_degree_exponent.json")
n = np.array(d["bin_mean_n"])
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for j, m in enumerate(d["models"]):
    y = 100 * np.array(m["to_children"]["per_child"])
    ax.plot(n, y, "-o", color=C[j], lw=2, ms=7, mec="white", mew=1,
            label=f"{m['name']} (slope {m['to_children']['per_child_slope']:+.2f})")
ref = 100 * np.array(d["models"][0]["to_children"]["per_child"])[0]
for e, lab in ((-1, "n⁻¹ (splitting alone)"), (-2, "n⁻² (learned network)")):
    yy = ref * (n / n[0]) ** e
    ax.plot(n, yy, "--", color=INK2, lw=1)
    k = 4 if e == -2 else 6
    ax.annotate(lab, (n[k], yy[k]), textcoords="offset points", xytext=(6, 4), color=INK2,
                fontsize=9)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.003, 3)
ax.set_xlabel("Child folders of the parent, n"); ax.set_ylabel("Share of the parent's weight, % per child")
ax.set_title("Weight that belongs in a given child falls as about n⁻⁰·⁴, not n⁻²", fontsize=10.5,
             loc="left")
ax.legend(loc="lower left")
save(fig, "degree_exponent.png")

# 3. the recall curve: measured points and two fitted forms
d = load("results_background_node.json")
m = next(x for x in d["models"] if x["label"] == "h64_k12_m10kl_sel10")
c = m["curves"]["none"]
k = np.logspace(0, np.log10(2048), 200)
pe = c["fits"]["exponential"]["params"]
pl = c["fits"]["log-logistic"]["params"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(k, 100 * pe[0] * np.exp(-k / pe[1]), color=C[1], lw=2,
        label=f"Single exponential fit (RMS error {c['fits']['exponential']['rms_error_points']:.1f} points)")
ax.plot(k, 100 / (1 + np.exp(pl[0] + pl[1] * np.log(k))), color=C[0], lw=2,
        label=f"Log-logistic fit (RMS error {c['fits']['log-logistic']['rms_error_points']:.1f} points)")
kk = [1, 10, 50, 120, 2048]
ax.plot(kk, [100 * c["miss"][str(x)] for x in kk], "o", color=INK, ms=7, mec="white", mew=1,
        label="Measured", zorder=5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.05, 100)
ax.set_xlabel("List size, folders"); ax.set_ylabel("Items whose folder is not in the list, %")
ax.set_title("The miss rate has a fat tail (student: KL + margin at 10, no re-ranker)",
             fontsize=10.5, loc="left")
ax.legend(loc="lower left")
save(fig, "recall_curve.png")

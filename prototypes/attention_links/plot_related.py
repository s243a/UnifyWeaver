#!/usr/bin/env python3
"""python3 plot_related.py run/related.json run/related.png"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LINES = {'attention': '#257de0', 'cosine of word states': '#f47230', 'cosine of head outputs': '#00b894',
         'sensitivity to masking': '#6a4ce2'}
MARKS = dict(zip(LINES, 'osD^'))
INK, GREY = '#191919', '#666666'

with open(sys.argv[1]) as f:
    d = json.load(f)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, kind, title in zip(axes, ('pair', 'triple'), ('Two words', 'Three words: subject, verb, object')):
    table = d[kind]['share right, 95% interval over paragraphs']
    for name, colour in LINES.items():
        x = [int(k) for k in table[name]]
        y, low, high = zip(*table[name].values())
        ax.fill_between(x, low, high, color=colour, alpha=.10, lw=0)
        ax.plot(x, y, color=colour, lw=2, marker=MARKS[name], ms=6, mec='white', mew=1, label=name.capitalize())
    ax.axhline(.5, color=GREY, lw=1, ls=(0, (4, 3)))
    ax.set_title(f'{title} (n = {d[kind]["n"]:,})', loc='left', fontsize=11, color=INK)
    ax.set_xlabel('Layer of BERT base', color=GREY)
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylim(.35, 1)
    ax.grid(axis='y', color='#e6e6e6', lw=.8)
    ax.tick_params(colors=GREY, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].text(12.3, .505, 'coin toss', color=GREY, fontsize=9, ha='right', va='bottom')
axes[0].set_ylabel('How often the true link scores higher', color=GREY)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, fontsize=10, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, .93))
fig.savefig(sys.argv[2], dpi=160, facecolor='white')

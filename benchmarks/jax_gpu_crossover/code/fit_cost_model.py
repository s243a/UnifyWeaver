#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fit the tree-distance cost model to the GPU crossover benchmark and plot the fit.

Usage: python3 fit_cost_model.py RESULTS_DIR OUT_DIR

RESULTS_DIR holds summary.md and summary_large_rerun.md from the crossover run
(no raw per-rep data needed). OUT_DIR gets model.json, fit_table.md and two PNG figures.

Model (integer distances; times per batch of B pairs):
  SWI:        T = B * c,        c = a + beta*(l + 1) + mu*[SWI table > LLC]
  JAX device: T = F + B * (g + h)
     GPU:  g = g0 + gw_gpu * W                 (W = max depth + 1, padded row width)
     CPU:  g = gw_warm * W                      if the JAX table fits in LLC
           g = c0 + gw_cold * W                 otherwise
     h = host pack + decode per pair (NumPy host)
  Crossovers: GPU vs SWI       B* = F_gpu_small / (c - g_gpu - h)
              GPU vs JAX-CPU   B* = (F_gpu - F_cpu) / (g_cpu - g_gpu)   (no crossover if g_cpu <= g_gpu)
F and g are fitted per config on B >= 16,384; the global constants above are fitted across configs,
and the model's crossovers use only the global constants. This is an in-sample fit for this machine:
the constants are fitted on the same workloads they are compared against, so it describes these
measurements and is not a validated placement rule. 'none ≤1M' means no sustained GPU win through the
largest tested batch.
"""
import json, re, sys, os
import numpy as np

LLC = 16e6  # i7-10700KF L3, bytes


def num(x):
    m = re.match(r'^\s*(-?[\d.,]+)', x.replace('*', ''))
    return float(m.group(1).replace(',', '')) if m else None


def parse(results):
    rows, meta = [], {}
    cfg = None
    for line in open(os.path.join(results, 'summary.md')):
        line = line.rstrip('\n')
        if line.startswith('| ') and not line.startswith('| config') and not line.startswith('|---') and cfg is None:
            c = [x.strip() for x in line.strip('|').split('|')]
            if len(c) > 4 and c[1].replace(',', '').isdigit() and c[2].isdigit():
                meta[c[0]] = dict(nodes=int(c[1].replace(',', '')), depth=int(c[2]), table_bytes=int(c[3].replace(',', '')))
        m = re.match(r'^### (\S+)$', line)
        if m:
            cfg = m.group(1)
            continue
        if cfg and re.match(r'^\| [\d,]+ \|', line):
            c = [x.strip() for x in line.strip('|').split('|')]
            rows.append(dict(src='main', config=cfg, B=int(c[0].replace(',', '')), arm=c[1], dev=c[2],
                             pack_np=num(c[4]), send=num(c[5]), compute=num(c[6]), copy=num(c[7]),
                             decode_np=num(c[9]), e2e_np=num(c[12]),
                             swi=num(c[13]) if c[13] and '*' not in c[13] else None))
    cfg = arm = None
    for line in open(os.path.join(results, 'summary_large_rerun.md')):
        m = re.match(r'^### (\S+) — (\w+)', line)
        if m:
            cfg, arm = m.groups()
            continue
        if cfg and re.match(r'^\| [\d,]+ \|', line):
            c = [x.strip() for x in line.strip('|').split('|')]
            for dev, dv, e in (('gpu', 3, 5), ('cpu', 4, 6)):
                rows.append(dict(src='rerun', config=cfg, B=int(c[0].replace(',', '')), arm=arm, dev=dev,
                                 dev_stages=num(c[dv]), e2e_np=num(c[e])))
    swi = {}  # SWI medians from the stage tables; '*' marks linear extrapolation, which is skipped
    for r in rows:
        if r['src'] == 'main' and r['dev'] == 'gpu' and r['swi'] is not None:
            swi.setdefault(r['config'], {}).setdefault(r['arm'], {})[r['B']] = r['swi']
    return rows, meta, swi


def branching(cfg):
    m = re.search(r'_k(\d+)', cfg)
    return int(m.group(1)) if m else 2


def mean_lca(cfg, meta):
    """Mean LCA depth of uniform random pairs, by sampling the same kary(n, k) tree."""
    if cfg.startswith('broom'):
        return float(meta[cfg]['depth'] - 1)          # two fan leaves share the handle's end
    if 'subtree' in cfg:
        return None                                    # set from the same-subtree rule below
    n, k = meta[cfg]['nodes'], branching(cfg)
    par = np.zeros(n + 1, np.int64)
    i = np.arange(2, n + 1)
    par[2:] = (i - 2) // k + 1
    dep = np.zeros(n + 1, np.int64)
    for v in range(2, n + 1):
        dep[v] = dep[par[v]] + 1
    rng = np.random.default_rng(0)
    a, b = rng.integers(1, n + 1, 20000), rng.integers(1, n + 1, 20000)
    da, db = dep[a].copy(), dep[b].copy()
    while True:
        m = da > db; a[m] = par[a[m]]; da[m] -= 1
        m = db > da; b[m] = par[b[m]]; db[m] -= 1
        ne = a != b
        if not ne.any():
            break
        a[ne] = par[a[ne]]; b[ne] = par[b[ne]]; da[ne] -= 1; db[ne] -= 1
    return float(dep[a].mean())


def series(rows, cfg, arm, dev, key):
    pts = {}
    for r in rows:
        if r['config'] == cfg and r['arm'] == arm and r['dev'] == dev and r['src'] == 'main':
            pts[r['B']] = (r['send'] + r['compute'] + r['copy']) if key == 'dev' else r['e2e_np']
    for r in rows:  # clean rerun replaces the main sweep where it exists
        if r['config'] == cfg and r['arm'] == arm and r['dev'] == dev and r['src'] == 'rerun':
            pts[r['B']] = r['dev_stages'] if key == 'dev' else r['e2e_np']
    return dict(sorted(pts.items()))


def lsfit(pts, bmin):
    B = np.array([b for b in pts if b >= bmin], float)
    T = np.array([pts[b] for b in pts if b >= bmin])
    A = np.vstack([np.ones_like(B), B]).T
    w = 1 / T
    s = np.linalg.lstsq(A * w[:, None], T * w, rcond=None)[0]
    return float(s[0]), float(s[1] * 1e6)  # F in ms, g in ns per pair


def bracket(gpu, other):
    """(last loss, first stable win) on the batch grid; None for 'below the grid' / 'none'."""
    Bs = [b for b in gpu if b in other]
    wins = [gpu[b] <= other[b] for b in Bs]
    if all(wins):
        return (None, Bs[0])
    if not wins[-1]:
        return (Bs[-1], None)
    k = max(i for i, w in enumerate(wins) if not w)
    return (Bs[k], Bs[k + 1])


def main(results, out):
    os.makedirs(out, exist_ok=True)
    rows, meta, swi = parse(results)
    cfgs = list(meta)
    per = {}
    for c in cfgs:
        n, D, tb = meta[c]['nodes'], meta[c]['depth'], meta[c]['table_bytes']
        p = dict(W=D + 1, nodes=n, table_MB=tb / 1e6, jax_cold=tb > LLC, swi_cold=n * (24 * D + 40) > LLC)
        for dev in ('gpu', 'cpu'):
            p[f'F_{dev}_ms'], p[f'g_{dev}_ns'] = lsfit(series(rows, c, 'integer', dev, 'dev'), 16384)
        s = swi[c]['integer']
        B = np.array(list(s), float); T = np.array(list(s.values()))
        p['swi_us'] = float(np.sum(T * B) / np.sum(B * B) * 1e3)
        big = max((r for r in rows if r['config'] == c and r['arm'] == 'integer' and r['dev'] == 'gpu'
                   and r['src'] == 'main' and r['pack_np'] is not None), key=lambda r: r['B'])
        p['h_np_ns'] = (big['pack_np'] + big['decode_np']) / big['B'] * 1e6
        p['e2e_gpu_256_ms'] = series(rows, c, 'integer', 'gpu', 'e2e')[256]
        p['lca'] = mean_lca(c, meta)
        if p['lca'] is None:  # same-subtree pairs: both ends at depth >= L = D-3 under one depth-L node
            L = max(1, D - 3)
            p['lca'] = L + 0.75
        # measured brackets
        swi_full = {b: p['swi_us'] * 1e-3 * b for b in series(rows, c, 'integer', 'gpu', 'e2e')}
        swi_full.update({b: v for b, v in s.items()})
        p['meas_vs_swi'] = bracket(series(rows, c, 'integer', 'gpu', 'e2e'), swi_full)
        p['meas_vs_cpu'] = bracket(series(rows, c, 'integer', 'gpu', 'dev'), series(rows, c, 'integer', 'cpu', 'dev'))
        per[c] = p

    cold = [c for c in cfgs if per[c]['jax_cold']]
    warm = [c for c in cfgs if not per[c]['jax_cold']]
    c0, gw_cold = np.linalg.lstsq(np.array([[1, per[c]['W']] for c in cold], float),
                                  np.array([per[c]['g_cpu_ns'] for c in cold]), rcond=None)[0]
    gw_warm = float(np.mean([per[c]['g_cpu_ns'] / per[c]['W'] for c in warm]))
    g0, gw_gpu = np.linalg.lstsq(np.array([[1, per[c]['W']] for c in cfgs], float),
                                 np.array([per[c]['g_gpu_ns'] for c in cfgs]), rcond=None)[0]
    dF = np.percentile([per[c]['F_gpu_ms'] - per[c]['F_cpu_ms'] for c in cfgs], [25, 50, 75])
    X = np.array([[1, per[c]['lca'] + 1, per[c]['swi_cold']] for c in cfgs], float)
    y = np.array([per[c]['swi_us'] for c in cfgs]); w = 1 / y
    a, beta, mu = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    G = dict(swi_a_us=a, swi_beta_us_per_level=beta, swi_mu_us=mu,
             gpu_g0_ns=g0, gpu_ns_per_col=gw_gpu, cpu_warm_ns_per_col=gw_warm, cpu_cold_c0_ns=c0, cpu_cold_ns_per_col=gw_cold,
             F_gpu_small_ms=float(np.median([per[c]['e2e_gpu_256_ms'] for c in cfgs])),
             F_gpu_large_ms=float(np.median([per[c]['F_gpu_ms'] for c in cfgs])),
             F_cpu_large_ms=float(np.median([per[c]['F_cpu_ms'] for c in cfgs])),
             dF_ms_quartiles=[float(x) for x in dF],
             h_np_ns=float(np.median([per[c]['h_np_ns'] for c in cfgs])))
    G = {k: (float(v) if not isinstance(v, list) else v) for k, v in G.items()}

    def g_cpu(p): return G['cpu_cold_c0_ns'] + G['cpu_cold_ns_per_col'] * p['W'] if p['jax_cold'] else G['cpu_warm_ns_per_col'] * p['W']
    def g_gpu(p): return G['gpu_g0_ns'] + G['gpu_ns_per_col'] * p['W']
    def c_swi(p): return G['swi_a_us'] + G['swi_beta_us_per_level'] * (p['lca'] + 1) + G['swi_mu_us'] * p['swi_cold']
    for c, p in per.items():
        p['g_cpu_pred'], p['g_gpu_pred'], p['swi_pred'] = g_cpu(p), g_gpu(p), c_swi(p)
        p['pred_vs_swi'] = G['F_gpu_small_ms'] / ((p['swi_pred'] * 1e3 - p['g_gpu_pred'] - G['h_np_ns']) * 1e-6)
        d = p['g_cpu_pred'] - p['g_gpu_pred']
        p['pred_vs_cpu'] = [q / (d * 1e-6) if d > 0 else None for q in G['dF_ms_quartiles']]
    json.dump(dict(globals=G, configs=per), open(os.path.join(out, 'model.json'), 'w'), indent=1)

    def fb(x):
        lo, hi = x
        if lo is None: return f'≤{hi:,}'
        if hi is None: return f'none ≤{lo // 2**20}M' if lo % 2**20 == 0 else f'none ≤{lo:,}'
        return f'{lo:,}–{hi:,}'
    def fp(v): return 'none' if v is None else f'{v:,.0f}'
    def fq(pc): return 'none' if all(v is None for v in pc) else f'{fp(pc[1])} ({fp(pc[0])}–{fp(pc[2])})'
    with open(os.path.join(out, 'fit_table.md'), 'w') as f:
        f.write('| config | W | JAX table MB | SWI µs/pair meas / model | JAX-CPU ns/pair meas / model | GPU ns/pair meas / model | vs SWI: meas / model | vs JAX-CPU: meas / model (median, IQR) |\n')
        f.write('|---|---:|---:|---|---|---|---|---|\n')
        for c, p in per.items():
            pc = p['pred_vs_cpu']
            f.write(f"| {c} | {p['W']} | {p['table_MB']:.1f} | {p['swi_us']:.2f} / {p['swi_pred']:.2f} | {p['g_cpu_ns']:.1f} / {p['g_cpu_pred']:.1f} | "
                    f"{p['g_gpu_ns']:.1f} / {p['g_gpu_pred']:.1f} | {fb(p['meas_vs_swi'])} / {p['pred_vs_swi']:,.0f} | "
                    f"{fb(p['meas_vs_cpu'])} / {fq(pc)} |\n")
    plots(rows, swi, per, G, out)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in G.items()}, indent=1))
    print(open(os.path.join(out, 'fit_table.md')).read())


SHORT = {'headline_bin1M_random': '1M binary', 'small_bin255_random': '255 binary', 'bin1M_subtree': '1M subtree',
         'n1M_k4': '1M k=4', 'n1M_k16': '1M k=16', 'n1M_k1024': '1M k=1024', 'd7_k4': 'depth 7 k=4',
         'd7_k6': 'depth 7 k=6', 'd7_k7': 'depth 7 k=7', 'broom_h498_200k': 'broom'}


# Label placement for the two crossover panels (offset points, alignment), keyed by the first config in a group.
OFF_SWI = {'headline_bin1M_random': (-6, 8, 'right'), 'small_bin255_random': (-6, 6, 'right'), 'n1M_k1024': (4, -14, 'left'),
           'd7_k4': (6, 4, 'left'), 'd7_k7': (6, -12, 'left'), 'bin1M_subtree': (6, -12, 'left')}
OFF_CPU = {'small_bin255_random': (-6, 6, 'right'), 'n1M_k16': (-8, -12, 'right'), 'd7_k6': (-6, 6, 'right'), 'd7_k7': (-8, 4, 'right'),
           'n1M_k4': (6, -12, 'left'), 'headline_bin1M_random': (6, -12, 'left'), 'bin1M_subtree': (-6, 6, 'right'), 'broom_h498_200k': (6, 4, 'left')}


def label_groups(ax, pts, color, offsets, tol):
    """pts: list of (name, x, y). Points that sit on top of each other share one label."""
    groups = []
    for n, x, y in pts:
        for g in groups:
            if abs(np.log(x / g[1])) < tol and abs(np.log(y / g[2])) < tol:
                g[0].append(n); break
        else:
            groups.append([[n], x, y])
    for ns, x, y in groups:
        dx, dy, ha = offsets.get(ns[0], (6, 6, 'left'))
        ax.annotate(', '.join(SHORT.get(n, n) for n in ns), (x, y), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.5, color=color, ha=ha)


def plots(rows, swi, per, G, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    C = dict(gpu='#257de0', cpu='#f47230', swi='#00b894'); INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    h = G['h_np_ns'] * 1e-6
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, c, title in ((axes[0], 'headline_bin1M_random', '1M-node binary tree, random pairs (depth 19)'),
                         (axes[1], 'broom_h498_200k', 'Broom, depth 499 (stress case)')):
        p = per[c]
        pg = series(rows, c, 'integer', 'gpu', 'e2e'); pc = series(rows, c, 'integer', 'cpu', 'e2e')
        Bm = np.logspace(np.log10(256), np.log10(max(pg)), 200)
        Fg = np.where(Bm <= 8192, G['F_gpu_small_ms'], G['F_gpu_large_ms'])
        Fc = np.where(Bm <= 8192, G['F_cpu_large_ms'] - 0.15, G['F_cpu_large_ms'])
        lines = ((Fg + (p['g_gpu_pred'] * 1e-6 + h) * Bm, 'gpu', 'GPU'), (Fc + (p['g_cpu_pred'] * 1e-6 + h) * Bm, 'cpu', 'JAX on CPU'),
                 (p['swi_pred'] * 1e-3 * Bm, 'swi', 'SWI'))
        for t, k, lab in lines:
            ax.plot(Bm, t, color=C[k], lw=2, alpha=0.85, zorder=2)
            ax.annotate(lab, (Bm[-1], t[-1]), xytext=(6, 0), textcoords='offset points', va='center', color=INK, fontsize=9.5)
        sw = swi[c]['integer']
        ax.plot(list(pg), list(pg.values()), 'o', ms=6, color=C['gpu'], mec='white', mew=1.5, zorder=3)
        ax.plot(list(pc), list(pc.values()), 's', ms=6, color=C['cpu'], mec='white', mew=1.5, zorder=3)
        ax.plot(list(sw), list(sw.values()), '^', ms=7, color=C['swi'], mec='white', mew=1.5, zorder=3)
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlabel('pairs per batch (B)'); ax.set_title(title, color=INK, fontsize=10.5, loc='left')
    axes[0].set_ylabel('ms per batch, end to end (NumPy host)')
    hd = [Line2D([], [], color=C['gpu'], marker='o', lw=2, mec='white', label='GPU'),
          Line2D([], [], color=C['cpu'], marker='s', lw=2, mec='white', label='JAX on CPU'),
          Line2D([], [], color=C['swi'], marker='^', lw=2, mec='white', label='SWI-Prolog')]
    fig.legend(handles=hd, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, 'Points: measured medians (GTX 1660 SUPER, i7-10700KF; clean rerun for B ≥ 16k on the 1M tree). '
             'Lines: in-sample fit with global constants. The GPU fixed cost steps from ~0.9 to ~2 ms above ~8k pairs.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(os.path.join(out, 'fit_time_vs_batch.png'), dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    TOP, INF = 1.1e6, 5e6
    ax = axes[0]; lim = (150, 1500); ax.plot(lim, lim, color=INK2, lw=1, ls='--', zorder=1)
    lab = []
    for c, p in per.items():
        lo, hi = p['meas_vs_swi']
        if lo is None or hi is None:
            continue
        x = np.sqrt(lo * hi)
        ax.errorbar(x, p['pred_vs_swi'], xerr=[[x - lo], [hi - x]], fmt='o', color=C['gpu'], mec='white', mew=1.2, ms=6, elinewidth=1.4, capsize=0, zorder=3)
        lab.append((c, x, p['pred_vs_swi']))
    label_groups(ax, lab, INK, OFF_SWI, 0.07)
    if 'broom_h498_200k' in per:
        ax.annotate(f"broom: measured ≤256, model {per['broom_h498_200k']['pred_vs_swi']:.0f} (off scale)", (160, 1300), fontsize=8, color=INK2)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_title('GPU vs SWI-Prolog', color=INK, fontsize=10.5, loc='left')
    ax.set_ylabel('crossover from the fit, pairs (in-sample)')
    ax = axes[1]; lim = (1000, INF * 1.6); ax.plot((1000, TOP), (1000, TOP), color=INK2, lw=1, ls='--', zorder=1)
    ax.axhspan(TOP, lim[1], color=GRID, alpha=0.6, zorder=0); ax.axvspan(TOP, lim[1], color=GRID, alpha=0.6, zorder=0)
    ax.annotate('model: beyond 1M or none', (1100, TOP * 1.25), fontsize=8, color=INK2)
    ax.annotate('no sustained win through 1M', (TOP * 1.15, 1300), fontsize=8, color=INK2, rotation=90)
    lab = []
    for c, p in per.items():
        lo, hi = p['meas_vs_cpu']
        if hi is None: lo, hi = INF * 0.8, INF * 1.25
        if lo is None: lo = hi / 1.5
        x = np.sqrt(lo * hi)
        plo, pm, phi = p['pred_vs_cpu']
        if pm is None: y, ye = INF, None
        elif pm > TOP: y, ye = min(pm, INF * 0.9), None
        else: y, ye = pm, [[pm - plo], [phi - pm]]
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], yerr=ye, fmt='o', color=C['gpu'], mec='white', mew=1.2, ms=6, elinewidth=1.4, capsize=0, zorder=3)
        lab.append((c, x, y))
    label_groups(ax, lab, INK, OFF_CPU, 0.12)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_title('GPU vs JAX on CPU (same algorithm)', color=INK, fontsize=10.5, loc='left')
    for a in axes:
        a.set_xscale('log'); a.set_yscale('log'); a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
        a.set_xlabel('measured crossover, pairs (bracket on the grid)')
    fig.text(0.01, 0.005, 'Integer distances, NumPy host code. Horizontal bars: last loss to first stable win. '
             'Vertical bars: spread of the GPU fixed cost (quartiles). Dashed: model = measurement. In-sample fit for this machine.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, 'fit_crossover_pred_vs_meas.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

# SPDX-License-Identifier: MIT OR Apache-2.0
"""Scratch crossover benchmark helpers (NOT PR code). Imports #4469's
resident_jax unchanged; adds generators, a level-wise NumPy prepare, and
Python-loop vs NumPy host pack/decode."""
import math, os, sys
from pathlib import Path
import numpy as np

# The #4469 example directory (resident_jax.py, tree_distance_phases.pl). Not on main yet:
# check out the #4469 branch, or point UW_DEMO_DIR at a checkout of it.
REPO = Path(__file__).resolve().parents[3]
EX = Path(os.environ.get("UW_DEMO_DIR", REPO / "examples" / "declarative_phase_distance_demo"))
sys.path.insert(0, str(EX))
import resident_jax as demo  # noqa: E402

# ---- trees (same formulas in swi_bench.pl) ----
def parents_of(shape):
    kind = shape["kind"]
    if kind == "kary":
        n, k = shape["n"], shape["k"]
        i = np.arange(2, n + 1, dtype=np.int64)
        return np.concatenate([[0], (i - 2) // k + 1])
    if kind == "broom":
        n, h = shape["n"], shape["h"]
        i = np.arange(2, n + 1, dtype=np.int64)
        return np.concatenate([[0], np.where(i <= h + 1, i - 1, h + 1)])
    raise ValueError(kind)

def prepare_np(parents, codec):
    """Level-wise NumPy equivalent of demo.prepare (same arrays, asserted in selftest)."""
    parents = np.asarray(parents, dtype=np.int64)
    n = len(parents)
    if n == 0 or parents[0] != 0:
        raise ValueError("expected one rooted tree")
    node = np.arange(1, n + 1)
    if n > 1 and not np.all((parents[1:] >= 1) & (parents[1:] < node[1:])):
        raise ValueError("expected one topologically numbered tree")
    depth = np.zeros(n, dtype=np.int64)
    # parents are strictly smaller, so a level sweep converges in max_depth passes
    depth[:] = -1; depth[0] = 0
    while True:
        todo = depth < 0
        if not todo.any():
            break
        idx = np.nonzero(todo)[0]
        pd = depth[parents[idx] - 1]
        ok = pd >= 0
        depth[idx[ok]] = pd[ok] + 1
    maxd = int(depth.max())
    if 2 * maxd > codec.HI:
        raise ValueError(f"tree_distance_range({codec.HI // 2 + 1})")  # first violating depth, as demo.prepare reports
    padded = np.zeros((n, maxd + 1), dtype=np.int32)
    order = np.argsort(depth, kind="stable")
    bounds = np.searchsorted(depth[order], np.arange(maxd + 2))
    for d in range(maxd + 1):
        idx = order[bounds[d]:bounds[d + 1]]
        if d:
            padded[idx] = padded[parents[idx] - 1]
        padded[idx, d] = idx + 1
    depths = depth.astype(np.int32)
    pairs = np.asarray(codec.TABLE, dtype=np.float32)[depths]
    codes = pairs[..., 0] + 1j * pairs[..., 1]
    return padded, depths, codes

def make_pairs(kind, paths, depths, count, seed):
    rng = np.random.default_rng(seed)
    n = len(depths)
    if kind == "random":
        return rng.integers(1, n + 1, size=(count, 2), dtype=np.int64)
    if kind == "subtree":  # both ends inside one subtree rooted at depth L
        L = max(1, int(depths.max()) - 3)
        cand = np.nonzero(depths >= L)[0]
        key = paths[cand, L]
        order = np.argsort(key, kind="stable")
        cand, key = cand[order], key[order]
        a = rng.integers(0, len(cand), size=count)
        lo = np.searchsorted(key, key[a], "left"); hi = np.searchsorted(key, key[a], "right")
        b = lo + (rng.random(count) * (hi - lo)).astype(np.int64)
        return np.stack([cand[a] + 1, cand[b] + 1], axis=1).astype(np.int64)
    raise ValueError(kind)

# ---- host pack ----
def pack_python(pairs):
    """Verbatim body of ResidentTree.inputs before device_put (PR code path)."""
    def word(x):
        if type(x) is not int:
            raise TypeError("integer node ID required")
        return x if -(2**31) <= x < 2**31 else 0
    ids = np.array([(word(a), word(b)) for a, b in pairs], dtype=np.int32)
    return ids.reshape(-1, 2)

def pack_numpy(arr):
    if arr.dtype.kind != "i" or arr.ndim != 2 or arr.shape[1] != 2:
        raise TypeError("expected integer [batch, 2] array")
    return np.where((arr >= -(2**31)) & (arr < 2**31), arr, 0).astype(np.int32)

# ---- NumPy host decode ----
OK, NOT_FINITE, SMALL, HALF, MISMATCH, OUT_OF_GRID, BAD_ID = range(7)

def make_np_decoder(codec):
    periods = np.array(codec.PERIODS, dtype=np.float64)
    mods = codec.MODULI
    crt = np.zeros(mods, dtype=np.int64)  # same iterative CRT as the codec
    for x in range(math.prod(mods)):
        crt[tuple(x % m for m in mods)] = x
    nm = len(mods); r0 = codec.MIN_RADIUS; margin = codec.SNAP_MARGIN

    def decode_phase(host_output):
        bad, vals = host_output
        c = vals.real.astype(np.float64); s = vals.imag.astype(np.float64)
        finite = np.isfinite(c) & np.isfinite(s)
        a, b = np.abs(c), np.abs(s)
        mx, mn = np.maximum(a, b), np.minimum(a, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(mx > 0, mn / np.where(mx > 0, mx, 1), 0)
            rad = (mx > 0) & (mx >= r0 / np.sqrt(1 + q * q))
            t = np.arctan2(s, c) * periods / (2 * np.pi)
        lv = np.where(t >= 0, np.floor(t + 0.5), -np.floor(-t + 0.5))
        half = np.abs(t - lv) >= 0.5 - margin
        chan = np.where(~finite, NOT_FINITE, np.where(~rad, SMALL, np.where(half, HALF, OK)))
        levels = np.mod(np.where(chan == OK, lv, 0).astype(np.int64), periods.astype(np.int64))
        failed = chan != OK
        first = np.argmax(failed, axis=1)
        anyfail = failed.any(axis=1)
        rows = np.arange(len(bad))
        status = np.where(anyfail, chan[rows, first], OK)
        v = crt[tuple(levels[:, i] for i in range(nm))]
        chk = np.all(v[:, None] % np.array(codec.CHECK_MODULI) == levels[:, nm:], axis=1)
        status = np.where(status == OK, np.where(~chk, MISMATCH, np.where(v + codec.LO > codec.HI, OUT_OF_GRID, OK)), status)
        status = np.where(bad > 0, BAD_ID, status)
        value = np.where(status == OK, v + codec.LO, 0)
        return status, value, first, levels

    def decode_integer(host_output):
        bad, vals = host_output
        return np.where(bad > 0, BAD_ID, OK), np.where(bad > 0, 0, vals)

    def to_strings(pairs, bad, res, phase):
        periods_i = codec.PERIODS; out = []
        if phase:
            status, value, first, levels = res
        else:
            status, value = res
        for i, (p, st) in enumerate(zip(pairs, status)):
            if st == BAD_ID:
                out.append(f"error(existence_error(tree_node,{p[bad[i] - 1]}))")
            elif not phase:
                out.append(str(int(value[i])))
            elif st == OK:
                out.append(f"value({int(value[i])})")
            elif st == MISMATCH:
                out.append("refused(check_mismatch([%s]))" % ",".join(map(str, levels[i])))
            elif st == OUT_OF_GRID:
                out.append(f"refused(out_of_grid({int(value[i]) or int(crt[tuple(levels[i, :nm])]) + codec.LO}))")
            else:
                name = {NOT_FINITE: "not_finite", SMALL: "small_radius", HALF: "near_half_bin"}[st]
                out.append(f"refused({name}({periods_i[first[i]]}))")
        return out
    return decode_phase, decode_integer, to_strings

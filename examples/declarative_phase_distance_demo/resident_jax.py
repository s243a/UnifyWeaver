# SPDX-License-Identifier: MIT OR Apache-2.0
"""One prepared JAX tree. Only pair IDs go in and masked results come out."""

import argparse
import itertools
import json
import runpy
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

SWI = Path(__file__).with_name("resident_reference.pl")


def select_device(platform):
    try:
        device = jax.devices(platform)[0]
    except (RuntimeError, IndexError) as exc:
        raise RuntimeError(f"Requested JAX {platform} unavailable: {exc}") from exc
    if device.platform != platform:
        raise RuntimeError(f"Requested {platform}, got {device.platform}")
    return device


def swi(command, data=None):
    return subprocess.run(
        ["swipl", "-q", str(SWI), command], check=True, text=True,
        input=json.dumps(data), stdout=subprocess.PIPE,
    ).stdout


def load_codec():
    # Generate once from the same declaration that the SWI oracle includes.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "codec.py"
        path.write_text(swi("codec"), encoding="utf-8")
        return SimpleNamespace(**runpy.run_path(str(path)))


def prepare(parents, codec):
    """Root-first paths padded with 0, scalar depths and checked depth codes."""
    if not parents or parents[0] != 0:
        raise ValueError("expected one rooted tree")
    paths = []
    for node, parent in enumerate(parents, 1):
        if type(parent) is not int:
            raise TypeError("integer parent required")
        if node > 1 and not 1 <= parent < node:
            raise ValueError("expected one topologically numbered tree")
        path = paths[parent - 1] + [node] if parent else [node]
        if 2 * (len(path) - 1) > codec.HI:
            raise ValueError(f"tree_distance_range({len(path) - 1})")
        paths.append(path)
    depths = np.array([len(p) - 1 for p in paths], dtype=np.int32)
    padded = np.zeros((len(paths), int(depths.max()) + 1), dtype=np.int32)
    for row, path in zip(padded, paths):
        row[:len(path)] = path
    pairs = np.asarray(codec.TABLE, dtype=np.float32)[depths]
    codes = pairs[..., 0] + 1j * pairs[..., 1]
    return padded, depths, codes


def _lookup(paths, pairs):
    valid = (pairs >= 1) & (pairs <= paths.shape[0])
    # Select safe IDs before subtracting 1, even for INT_MIN.
    a, b = (jnp.where(valid, pairs, 1) - 1).T
    left, right = paths[a], paths[b]
    # Parent IDs strictly increase towards a leaf. Equal padding is zero.
    lca = jnp.max(jnp.where(left == right, left, 0), axis=1) - 1
    bad = jnp.where(~valid[:, 0], 1, jnp.where(~valid[:, 1], 2, 0))
    return a, b, lca, bad


@jax.jit
def integer_batch(paths, depths, pairs):
    a, b, lca, bad = _lookup(paths, pairs)
    distance = depths[a] + depths[b] - 2 * depths[lca]
    return bad, jnp.where(bad == 0, distance, 0)


@jax.jit
def phase_batch(paths, codes, pairs):
    a, b, lca, bad = _lookup(paths, pairs)
    # The scalar depth table is deliberately absent from this signature.
    inverse = jnp.conj(codes[lca])
    result = (codes[a] * codes[b]) * (inverse * inverse)
    return bad, jnp.where(bad[:, None] == 0, result, 0)


class ResidentTree:
    def __init__(self, host_tables, device):
        self.device = device
        self.paths, self.depths, self.codes = jax.device_put(host_tables, device)

    def inputs(self, pairs):
        return jax.device_put(pack_ids(pairs), self.device)

    def run(self, mode, ids):
        if ids.device != self.device or ids.dtype != jnp.int32 or ids.shape[1:] != (2,):
            raise ValueError("expected a resident int32 [batch, 2] ID array")
        # JAX places zero-size outputs on the default backend, not on the
        # inputs' device, so pin the default to this tree's device.
        with jax.default_device(self.device):
            if mode == "integer":
                return integer_batch(self.paths, self.depths, ids)
            if mode == "phase":
                return phase_batch(self.paths, self.codes, ids)
        raise ValueError(mode)


INT32 = np.iinfo(np.int32)
_SNAP_REASONS = (None, "not_finite", "small_radius", "near_half_bin")
# Guard bands around the decoder's two thresholds. np.arctan2 and
# math.atan2 may differ in the last bit (dot reproduced one with NumPy
# 2.3.5), so a row whose angle is this close to a half-bin edge (in units
# of levels), or whose radius is this close to MIN_RADIUS (relative), is
# decided by the generated scalar codec.decode instead of the vector path.
SNAP_GUARD = 1e-9
RADIUS_GUARD = 1e-12


def pack_ids(pairs):
    """ID pairs -> host int32 [batch, 2] in one NumPy pass.

    Python IDs must be exact ints (bool and float are TypeErrors); an
    integer ndarray (not bool) is taken as is. IDs outside int32 become
    the invalid sentinel 0, so e.g. 2**32+1 cannot alias node 1. Readout
    reports bad IDs from the caller's original pairs.
    """
    if isinstance(pairs, np.ndarray):
        if pairs.dtype.kind not in "iu":
            raise TypeError("integer node ID array required")
        ids = pairs
    else:
        if not set(map(type, itertools.chain.from_iterable(pairs))) <= {int}:
            raise TypeError("integer node ID required")
        try:
            ids = np.array(pairs, dtype=np.int64)
        except OverflowError:  # beyond int64: compare as Python ints
            ids = np.array(pairs, dtype=object)
        if ids.shape == (0,):  # an empty list is an empty batch
            ids = ids.reshape(0, 2)
    if ids.ndim != 2 or ids.shape[1] != 2:
        raise ValueError("expected [batch, 2] node ID pairs")
    inside = (ids >= INT32.min) & (ids <= INT32.max)
    return np.where(inside, ids, 0).astype(np.int32)


def _crt_table(codec):
    """Residue levels of MODULI -> the unique v in [0, prod(MODULI))."""
    span = int(np.prod(codec.MODULI))
    v = np.arange(span)
    table = np.empty(codec.MODULI, dtype=np.int64)
    table[tuple(v % m for m in codec.MODULI)] = v
    return table


def decode_codes(codes, codec):
    """Vectorised codec.decode over complex [rows, len(PERIODS)] codes.

    Returns (distance, reasons): distance is int64 with -1 for refused rows
    and reasons maps each refused row to the reason codec.decode gives,
    checked in the same order (per component: finite, radius, half bin;
    then the check residues, then the grid). Nothing is repaired. Rows with
    a component inside SNAP_GUARD or RADIUS_GUARD of a threshold are decided
    by the generated scalar decoder, so the two never disagree there.
    """
    codes = np.asarray(codes)
    periods = np.asarray(codec.PERIODS)
    rows = codes.shape[0]
    if codes.ndim != 2 or codes.shape[1] != len(periods):
        reason = "pair_count(%d)" % len(periods)
        return np.full(rows, -1, dtype=np.int64), dict.fromkeys(range(rows), reason)
    c = codes.real.astype(np.float64)
    s = codes.imag.astype(np.float64)
    finite = np.isfinite(c) & np.isfinite(s)
    a, b = np.abs(c), np.abs(s)
    big, small = np.maximum(a, b), np.minimum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = small / big
        limit = codec.MIN_RADIUS / np.sqrt(1 + q * q)
        radius = finite & (big != 0) & (big >= limit)
        # Same operation order as codec._snap: atan2(s, c) * p / (2 pi).
        t = np.arctan2(s, c) * periods / (2 * np.pi)
        lv = np.where(t >= 0, np.floor(t + 0.5), -np.floor(-t + 0.5))
        edge = radius & (np.abs(t - lv) < 0.5 - codec.SNAP_MARGIN)
        near = finite & (
            (np.abs(big - limit) <= RADIUS_GUARD * limit)
            | (radius & (np.abs(np.abs(t - lv) - (0.5 - codec.SNAP_MARGIN)) <= SNAP_GUARD)))
    fail = np.where(~finite, 1, np.where(~radius, 2, np.where(~edge, 3, 0)))
    snapped = ~fail.any(axis=1)
    first = np.argmax(fail != 0, axis=1)
    levels = np.mod(np.where(edge, lv, 0).astype(np.int64), periods)
    k = len(codec.MODULI)
    v = _crt_table(codec)[tuple(levels[:, i] for i in range(k))]
    mismatch = snapped & (v[:, None] % periods[k:] != levels[:, k:]).any(axis=1)
    x = v + codec.LO
    outside = snapped & ~mismatch & (x > codec.HI)
    distance = np.where(snapped & ~mismatch & ~outside, x, -1)
    reasons = {}
    for row in np.flatnonzero(distance < 0).tolist():
        if not snapped[row]:
            j = first[row]
            reasons[row] = "%s(%d)" % (_SNAP_REASONS[fail[row, j]], periods[j])
        elif mismatch[row]:
            reasons[row] = "check_mismatch([%s])" % ",".join(map(str, levels[row].tolist()))
        else:
            reasons[row] = "out_of_grid(%d)" % x[row]
    for row in np.flatnonzero(near.any(axis=1)).tolist():
        kind, value = codec.decode(list(zip(c[row].tolist(), s[row].tolist())))
        if kind == "value":
            distance[row] = value
            reasons.pop(row, None)
        else:
            distance[row] = -1
            reasons[row] = value
    return distance, reasons


def readout(pairs, host_output, codec):
    """Host-only readout, in #4468 term notation. Refusals never fall back."""
    bad, values = (np.asarray(x) for x in host_output)
    if len(bad) != len(pairs):
        raise ValueError("readout rows do not match the batch")
    if np.iscomplexobj(values):
        valid = np.flatnonzero(bad == 0)
        distance, reasons = decode_codes(values[valid], codec)
        full = np.zeros(len(bad), dtype=np.int64)
        full[valid] = distance
        results = [f"value({d})" for d in full.tolist()]
        for i, reason in reasons.items():
            results[valid[i]] = f"refused({reason})"
    else:
        results = [str(v) for v in values.tolist()]
    for row in np.flatnonzero(bad).tolist():
        results[row] = f"error(existence_error(tree_node,{pairs[row][bad[row] - 1]}))"
    return results


def timed(fn, *args, sync=False):
    start = time.perf_counter()
    output = fn(*args)
    if sync:
        jax.block_until_ready(output)
    return output, 1000 * (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("gpu", "cpu"), required=True)
    args = parser.parse_args()
    try:
        device = select_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    print(f"JAX {jax.__version__} {device.platform} {device.device_kind} id={device.id}")
    codec, generation = timed(load_codec)
    parents = [i // 2 for i in range(1, 256)]
    host, prep = timed(prepare, parents, codec)
    start = time.perf_counter()
    tree = ResidentTree(host, device)
    jax.block_until_ready((tree.paths, tree.depths, tree.codes))
    upload = 1000 * (time.perf_counter() - start)
    print(f"codec={generation:.3f} ms prepare={prep:.3f} ms "
          f"tables={sum(t.nbytes for t in host)} bytes placement={upload:.3f} ms")

    pairs = [(1 + i % 255, 1 + (i * i + 53 * i + 7) % 255) for i in range(256)]
    expected = json.loads(swi("reference", {"parents": parents, "pairs": pairs}))
    for mode in ("integer", "phase"):
        ids = tree.inputs(pairs)
        output, first = timed(tree.run, mode, ids.block_until_ready(), sync=True)
        if readout(pairs, jax.device_get(output), codec) != expected[mode]:
            raise RuntimeError(f"{mode} disagrees with SWI")
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            ids, send = timed(tree.inputs, pairs, sync=True)
            output, compute = timed(tree.run, mode, ids, sync=True)
            host_output, receive = timed(jax.device_get, output)
            results, read = timed(readout, pairs, host_output, codec)
            total = 1000 * (time.perf_counter() - start)
            if results != expected[mode]:
                raise RuntimeError(f"{mode} repeat disagrees with SWI")
            samples.append((send, compute, receive, read, total))
        send, compute, receive, read, total = map(statistics.median, zip(*samples))
        print(f"{mode}: {len(pairs)} pairs match SWI, first call={first:.3f} ms, "
              f"warm input={send:.3f} ms compute={compute:.3f} ms "
              f"to-host={receive:.3f} ms readout={read:.3f} ms "
              f"end-to-end={total:.3f} ms")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT OR Apache-2.0
"""One prepared JAX tree. Only pair IDs go in and masked results come out."""

import argparse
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
        # Avoid aliasing e.g. 2**32+1 to node 1. Keep originals for errors.
        def word(x):
            if type(x) is not int:
                raise TypeError("integer node ID required")
            return x if -(2**31) <= x < 2**31 else 0

        ids = np.array([(word(a), word(b)) for a, b in pairs], dtype=np.int32)
        return jax.device_put(ids.reshape(-1, 2), self.device)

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


def readout(pairs, host_output, codec):
    """Host-only readout, in #4468 term notation. Refusals never fall back."""
    bad, values = host_output
    results = []
    for pair, index, value in zip(pairs, bad, values, strict=True):
        if index:
            results.append(f"error(existence_error(tree_node,{pair[index - 1]}))")
        elif np.iscomplexobj(value):
            kind, result = codec.decode(list(zip(value.real, value.imag)))
            results.append(f"{kind}({result})")
        else:
            results.append(str(int(value)))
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

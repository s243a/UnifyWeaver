#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""First PTX predicate (tree_distance/3) on the CPU: parity, bounds, gradient stop.

The op runs its PTX row kernel on CUDA tensors; on CPU tensors it runs the
same instruction list on the PTX-semantics simulator, which is what these
tests exercise. The GPU checks are in
``examples/ptx_tree_distance/gpu_check.py``.

* parity with SWI-Prolog (the #4469 oracle, ``resident_reference.pl``) on
  every ordered pair of several trees, including unknown IDs (0, n + 1,
  negative, beyond int64 range, non-integer floats);
* parity with the integer arm of #4469 (``resident_jax.integer_batch``)
  when JAX is installed;
* the depth bound applies to each node: two depth-64 leaves that meet only
  at the root are at distance 128 under ``max_depth(64)``; a depth-65 node
  is refused when the tree is prepared;
* invalid IDs are checked before any table read: every ``index_read`` uses
  the substituted safe ID, and an unknown ID never makes a read go out of
  range (which would mark the row incomplete);
* gradient stop: a trainable layer after the op learns, nothing flows back
  through it, and its outputs do not require grad;
* per-row status, and the ``checked`` debug wrapper;
* the row kernel assembles with ``ptxas`` (when available);
* the Prolog declaration exports, and refuses what the first slice cannot do.
"""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
sys.path.insert(0, str(TARGETS))

ORACLE = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_reference.pl"
RESIDENT_JAX = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_jax.py"
EXPORT = REPO_ROOT / "scripts" / "ptx_predicate_export.pl"
DECL = REPO_ROOT / "examples" / "ptx_tree_distance" / "tree_distance_decl.pl"

try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import jax  # noqa: F401

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

HAVE_SWIPL = shutil.which("swipl") is not None

if HAVE_TORCH:
    from wam_circuit_py.ptx_backend import assemble_ptx, find_ptxas
    from wam_circuit_py.ptx_codegen import ROW_CHECK_FAILED, ROW_OK
    from wam_circuit_py.ptx_tree_distance import (
        TreeDistanceOp,
        ancestry_case,
        build_case,
        max_nodes,
        prepare_tree,
    )


def swi_reference(parents, pairs):
    """#4469's SWI oracle: integer distances or the unknown-node error."""
    out = subprocess.run(
        ["swipl", "-q", str(ORACLE), "reference"],
        input=json.dumps({"parents": parents, "pairs": [list(p) for p in pairs]}),
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["integer"]


def as_terms(pairs, dist, bad):
    """Op output in the oracle's notation."""
    terms = []
    for (a, b), d, k in zip(pairs, dist.tolist(), bad.tolist()):
        terms.append(str(d) if k == 0 else f"error(existence_error(tree_node,{(a, b)[k - 1]}))")
    return terms


def chain_tree(depth):
    """Two chains of ``depth`` nodes under one root: leaves meet only at 1."""
    parents = [0]
    prev = 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    left_leaf = prev
    prev = 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    return parents, left_leaf, prev


TREES = {
    "root_only": [0],
    "binary_255": [i // 2 for i in range(1, 256)],
    "decl_example": [0, 1, 1, 2, 2, 3, 6],
    "broom": [0, 1, 2, 3, 4, 5, 5, 5, 5, 5],
}


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "torch and swipl required")
class TestTreeDistanceOpCpu(unittest.TestCase):
    def _check_against_swi(self, parents, max_depth, pairs):
        op = TreeDistanceOp(parents, max_depth=max_depth)
        dist, bad, status = op(torch.tensor(pairs, dtype=torch.int64))
        self.assertTrue(bool((status == ROW_OK).all()))
        got = as_terms(pairs, dist, bad)
        want = swi_reference(parents, pairs)
        self.assertEqual(got, want)
        return op

    def test_every_pair_matches_swi(self):
        for name, parents in TREES.items():
            n = len(parents)
            ids = list(range(0, n + 2))
            pairs = [(a, b) for a in ids for b in ids]
            if name == "binary_255":  # keep it quick: a fixed sample
                pairs = [(1 + i % 257 - 1, 1 + (i * i + 53 * i + 7) % 257) for i in range(400)]
            with self.subTest(tree=name):
                self._check_against_swi(parents, 16, pairs)

    def test_unknown_ids_of_every_kind(self):
        parents = TREES["decl_example"]
        op = TreeDistanceOp(parents, max_depth=8)
        n = len(parents)
        pairs = [(0, 1), (1, 0), (-3, 2), (n + 1, 1), (1, n + 1), (2**40, 1),
                 (1, -(2**40)), (2**24 + 1, 1)]
        dist, bad, status = op(torch.tensor(pairs, dtype=torch.int64))
        self.assertEqual(as_terms(pairs, dist, bad)[:5], swi_reference(parents, pairs[:5]))
        self.assertEqual(bad.tolist(), [1, 2, 1, 1, 2, 1, 2, 1])
        self.assertEqual(dist.tolist(), [0] * len(pairs))
        # No unknown ID made a table read go out of range.
        self.assertTrue(bool((status == ROW_OK).all()))
        # Non-integer floats are not node IDs.
        dist, bad, status = op(torch.tensor([[1.5, 2.0], [2.0, 3.0]]))
        self.assertEqual(bad.tolist(), [1, 0])
        self.assertEqual(dist.tolist(), [0, 2])

    def test_depth_bound_is_per_node(self):
        parents, left, right = chain_tree(64)
        op = self._check_against_swi(parents, 64, [(left, right), (right, left), (left, left)])
        dist, bad, _status = op(torch.tensor([[left, right]]))
        self.assertEqual(dist.tolist(), [128])
        self.assertEqual(bad.tolist(), [0])
        too_deep, _l, _r = chain_tree(65)
        with self.assertRaises(ValueError):
            prepare_tree(too_deep, 64)

    def test_ids_are_checked_before_any_table_read(self):
        case = build_case(10, 4)
        ops = case["ops"]
        first_read = next(i for i, op in enumerate(ops) if op["op"] == "index_read")
        checks = [i for i, op in enumerate(ops) if op["op"] == "boolean" and op["out"] in ("va", "vb", "both")]
        self.assertTrue(all(i < first_read for i in checks))
        # Every read index is computed from the safe IDs sa / sb, never a / b.
        derived = {"sa", "sb"}
        for op in ops:
            if op["op"] == "affine" and any(t["x"] in derived for t in op["terms"]):
                derived.add(op["out"])
            if op["op"] == "index_read":
                self.assertIn(op["index"], derived, op)

    def test_gradient_stop(self):
        torch.manual_seed(0)
        op = TreeDistanceOp(TREES["decl_example"], max_depth=8)
        before = torch.nn.Linear(2, 2)
        after = torch.nn.Linear(1, 1)
        with torch.no_grad():  # make `before` produce exact node IDs
            before.weight.copy_(torch.eye(2))
            before.bias.zero_()
        ids = before(torch.tensor([[4.0, 7.0], [2.0, 3.0]]))
        self.assertTrue(ids.requires_grad)
        dist, bad, status = op(ids)
        for t in (dist, bad, status):
            self.assertFalse(t.requires_grad)
        self.assertEqual(dist.tolist(), [5, 2])
        loss = after(dist.to(torch.float32).unsqueeze(1)).sum()
        loss.backward()
        self.assertIsNotNone(after.weight.grad)
        self.assertNotEqual(float(after.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(before.weight.grad)
        self.assertIsNone(before.bias.grad)
        self.assertEqual(list(op.__dict__.get("parameters", [])), [])

    def test_status_and_checked_wrapper(self):
        op = TreeDistanceOp(TREES["decl_example"], max_depth=8)
        dist, _bad, status = op.checked(torch.tensor([[4, 7]]))
        self.assertEqual(dist.tolist(), [5])
        # Corrupt a depth beyond its grid: the distance check fails on that row.
        corrupt = TreeDistanceOp(TREES["decl_example"], max_depth=8)
        depth_at = corrupt.prog.table_offset["depth"]
        corrupt._host_tables[depth_at + 3] = 1000.0   # node 4
        _dist, _bad, status = corrupt(torch.tensor([[4, 7], [2, 3]]))
        self.assertEqual(status.tolist(), [ROW_CHECK_FAILED, ROW_OK])
        with self.assertRaises(ValueError):
            corrupt.checked(torch.tensor([[4, 7]]))

    def test_empty_batch(self):
        op = TreeDistanceOp(TREES["decl_example"], max_depth=8)
        dist, bad, status = op(torch.zeros((0, 2), dtype=torch.int64))
        self.assertEqual((dist.numel(), bad.numel(), status.numel()), (0, 0, 0))

    def test_rejects_bad_input_shapes(self):
        op = TreeDistanceOp(TREES["decl_example"], max_depth=8)
        with self.assertRaises(ValueError):
            op(torch.tensor([1, 2, 3]))
        with self.assertRaises(TypeError):
            op(torch.tensor([[True, False]]))


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "torch and swipl required")
class TestDotProductVersions(unittest.TestCase):
    """The ancestor-row dot-product versions give the PTX op's answers.

    Dense (``AncestorDotDistance``: N x N matrix, gathered rows or
    ``M @ M.T``) and sparse (``AncestorListDistance``: padded root-first
    ancestor lists). Both must equal SWI and the PTX row kernel (on the
    CPU simulator) on every pair, including unknown IDs and the depth-64
    pair.
    """

    def _versions(self, parents, max_depth):
        from wam_circuit_py.tree_distance_dot import AncestorDotDistance, AncestorListDistance

        return {
            "ptx": TreeDistanceOp(parents, max_depth=max_depth),
            "ptx_ancestry": TreeDistanceOp(parents, max_depth=max_depth, lowering="ancestry"),
            "dense": AncestorDotDistance(parents, max_depth=max_depth),
            "dense_chunked": AncestorDotDistance(parents, max_depth=max_depth, max_chunk_elems=64),
            "list": AncestorListDistance(parents, max_depth=max_depth),
        }

    def test_same_answers_as_swi_and_the_ptx_op(self):
        for name, parents in TREES.items():
            n = len(parents)
            ids = list(range(-1, n + 3))
            pairs = [(a, b) for a in ids for b in ids]
            if name == "binary_255":
                pairs = [(i % 258 - 1, (i * i + 53 * i + 7) % 258) for i in range(500)]
            pairs += [(2**40, 1), (1, 2**24 + 1)]
            want = swi_reference(parents, pairs[:-2])
            versions = self._versions(parents, 16)
            ref = None
            for vname, fn in versions.items():
                with self.subTest(tree=name, version=vname):
                    dist, bad, status = fn(torch.tensor(pairs, dtype=torch.int64))
                    self.assertEqual(as_terms(pairs[:-2], dist[:-2], bad[:-2]), want)
                    self.assertEqual(bad[-2:].tolist(), [1, 2])
                    self.assertEqual(dist[-2:].tolist(), [0, 0])
                    self.assertTrue(bool((status == ROW_OK).all()))
                    out = (dist.tolist(), bad.tolist())
                    if ref is None:
                        ref = out
                    self.assertEqual(out, ref)

    def test_depth_64_pair_is_128(self):
        parents, left, right = chain_tree(64)
        for vname, fn in self._versions(parents, 64).items():
            with self.subTest(version=vname):
                dist, bad, _s = fn(torch.tensor([[left, right], [right, left], [left, 1]]))
                self.assertEqual(dist.tolist(), [128, 128, 64])
                self.assertEqual(bad.tolist(), [0, 0, 0])

    def test_all_pairs_matrix_product(self):
        from wam_circuit_py.tree_distance_dot import AncestorDotDistance

        parents = TREES["broom"]
        dense = AncestorDotDistance(parents, max_depth=16)
        nodes = torch.arange(1, len(parents) + 1)
        grid = dense.all_pairs(nodes)
        pairs = [(a, b) for a in nodes.tolist() for b in nodes.tolist()]
        dist, _bad, _s = dense(torch.tensor(pairs))
        self.assertEqual(grid.flatten().tolist(), dist.tolist())
        self.assertEqual([str(d) for d in dist.tolist()], swi_reference(parents, pairs))
        with self.assertRaises(ValueError):
            dense.all_pairs(torch.tensor([0, 1]))

    def test_gradient_stop_and_empty_batch(self):
        from wam_circuit_py.tree_distance_dot import AncestorDotDistance, AncestorListDistance

        for cls in (AncestorDotDistance, AncestorListDistance):
            with self.subTest(version=cls.__name__):
                fn = cls(TREES["decl_example"], max_depth=8)
                before = torch.nn.Linear(2, 2)
                with torch.no_grad():
                    before.weight.copy_(torch.eye(2))
                    before.bias.zero_()
                x = before(torch.tensor([[4.0, 7.0]]))
                dist, bad, status = fn(x)
                self.assertEqual(dist.tolist(), [5])
                for t in (dist, bad, status):
                    self.assertFalse(t.requires_grad)
                d0, b0, s0 = fn(torch.zeros((0, 2), dtype=torch.int64))
                self.assertEqual((d0.numel(), b0.numel(), s0.numel()), (0, 0, 0))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSizePreflight(unittest.TestCase):
    """Row offsets n * (max_depth + 1) must stay within float32's exact 2^24.

    Past that, the op used to build and then fail every row at run time with
    an exact-mode check; it now refuses the tree when it is built.
    """

    def test_limit_values(self):
        self.assertEqual(max_nodes(64), 258111)
        self.assertEqual(max_nodes(1023), 16384)
        self.assertEqual(max_nodes(0), 1 << 24)

    def test_largest_tree_at_depth_64_is_accepted_and_exact(self):
        n = max_nodes(64)
        op = TreeDistanceOp([i // 2 for i in range(1, n + 1)], max_depth=64)
        dist, bad, _status = op.checked(torch.tensor([[n, n], [n, 1], [n - 1, n]]))
        self.assertEqual(dist.tolist(), [0, 17, 2])
        self.assertEqual(bad.tolist(), [0, 0, 0])

    def test_one_more_node_is_refused_before_launch(self):
        for max_depth in (64, 1023):
            n = max_nodes(max_depth) + 1
            parents = [i // 2 for i in range(1, n + 1)]
            with self.assertRaisesRegex(ValueError, f"at most {n - 1} nodes"):
                TreeDistanceOp(parents, max_depth=max_depth)
            with self.assertRaisesRegex(ValueError, "tree too large for the PTX op"):
                build_case(n, max_depth)


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL and HAVE_JAX, "torch, swipl and jax required")
class TestAgainstIntegerArm(unittest.TestCase):
    """The like-for-like baseline: #4469's resident integer arm (JAX, CPU)."""

    def test_matches_integer_batch(self):
        import jax.numpy as jnp
        import numpy as np

        rj = runpy.run_path(str(RESIDENT_JAX))
        codec = rj["load_codec"]()
        parents = TREES["binary_255"]
        paths, depths, _codes = rj["prepare"](parents, codec)
        pairs = [(1 + i % 255, 1 + (i * i + 53 * i + 7) % 255) for i in range(256)]
        pairs += [(0, 3), (3, 0), (256, 1), (-1, 2)]
        bad_j, dist_j = rj["integer_batch"](jnp.asarray(paths), jnp.asarray(depths),
                                            jnp.asarray(np.array(pairs, dtype=np.int32)))
        op = TreeDistanceOp(parents, max_depth=int(depths.max()))
        dist, bad, status = op(torch.tensor(pairs))
        self.assertEqual(dist.tolist(), np.asarray(dist_j).tolist())
        self.assertEqual(bad.tolist(), np.asarray(bad_j).tolist())
        self.assertTrue(bool((status == ROW_OK).all()))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRowKernelAssembles(unittest.TestCase):
    def test_ptxas(self):
        if find_ptxas() is None:
            self.skipTest("ptxas not found (pip install nvidia-cuda-nvcc-cu12)")
        for target in ("sm_75", "sm_86"):
            for max_depth in (8, 64):
                with self.subTest(target=target, max_depth=max_depth):
                    parents, _l, _r = chain_tree(max_depth)
                    lowerings = (("builder", "ancestry") if HAVE_SWIPL else ("builder",)) + ("bsearch",)
                    for lowering in lowerings:
                        op = TreeDistanceOp(parents, max_depth=max_depth, target=target,
                                            ptx_version="7.0" if target == "sm_75" else "7.1",
                                            lowering=lowering)
                        ok, err = assemble_ptx(op.ptx, target=target)
                        self.assertTrue(ok, (lowering, err))


def _op_inputs(node, skip=("op", "out", "table")):
    """Every wire name an op (or a nested boolean expression) reads."""
    if isinstance(node, str):
        return {node}
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in skip:
                found |= _op_inputs(value)
    elif isinstance(node, list):
        for value in node:
            found |= _op_inputs(value)
    return found


def raw_id_reads(ops, sanitized):
    """``index_read`` ops whose index depends on a raw ``a`` / ``b``.

    Taint flows from ``a`` and ``b`` through every op except those whose
    outputs are in ``sanitized`` (the gated safe IDs) and ``boolean`` ops,
    whose 0/1 outputs (the validity flags) never carry the raw value.
    """
    tainted = {"a", "b"}
    bad = []
    for op in ops:
        reads = _op_inputs(op)
        if op["op"] == "index_read" and op["index"] in tainted:
            bad.append(op)
        if op.get("out") in sanitized or op["op"] == "boolean":
            continue
        if reads & tainted:
            tainted.add(op["out"])
    return bad


class TestBsearchLowering(unittest.TestCase):
    """The bsearch kernel's tables and search, checked on the CPU.

    The kernel itself runs only on CUDA (tests/test_ptx_tree_distance_jax.py
    checks it there against SWI and the other lowerings). Here the same
    tables and the same search, written in Python, are compared with the
    distance from full path rows on random deep trees.
    """

    @staticmethod
    def search(tables, n, width, a, b):
        depth, paths = tables[:n], tables[n:]
        if not (1 <= a <= n):
            return 0, 1
        if not (1 <= b <= n):
            return 0, 2
        da, db = int(depth[a - 1]), int(depth[b - 1])
        ra, rb = (a - 1) * width, (b - 1) * width
        lo, hi = 0, min(da, db)
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if paths[ra + mid] == paths[rb + mid]:
                lo = mid
            else:
                hi = mid - 1
        return da + db - 2 * lo, 0

    def test_search_matches_full_rows(self):
        import random

        from wam_circuit_py.ptx_tree_distance_bsearch import bsearch_tables

        rng = random.Random(4)
        trees = [chain_tree(64)[0], [i // 2 for i in range(1, 256)]]
        for n in (50, 300):
            parents = [0]
            for v in range(2, n + 1):
                parents.append(rng.randrange(max(1, v - 3), v))   # deep and uneven
            trees.append(parents)
        for parents in trees:
            tree = prepare_tree(parents, 64 if len(parents) < 300 else 299)
            t = bsearch_tables(tree)
            self.assertEqual(t["width"], max(tree["depth"]) + 1)
            n, w = tree["n"], tree["width"]
            for _ in range(400):
                a, b = rng.randint(-1, n + 1), rng.randint(-1, n + 1)
                got = self.search(t["host"], n, t["width"], a, b)
                if 1 <= a <= n and 1 <= b <= n:
                    pa = tree["paths"][(a - 1) * w:a * w]
                    pb = tree["paths"][(b - 1) * w:b * w]
                    shared = sum(1 for x, y in zip(pa, pb) if x == y and x != 0)
                    want = (tree["depth"][a - 1] + tree["depth"][b - 1] - 2 * (shared - 1), 0)
                else:
                    want = (0, 1 if not 1 <= a <= n else 2)
                self.assertEqual(got, want, (a, b))

    @unittest.skipUnless(HAVE_TORCH, "torch required")
    def test_cpu_tensor_is_refused(self):
        op = TreeDistanceOp([0, 1, 1], max_depth=4, lowering="bsearch")
        with self.assertRaises(NotImplementedError):
            op(torch.tensor([[1, 2]]))


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "torch and swipl required")
class TestAncestryLowering(unittest.TestCase):
    """``wam_circuit_ancestry.pl``'s ``tree_dist(table)`` on the row interface.

    ``anc_lower_rows/4`` puts #4498's ID checks in front of the module's
    count-to-dot ops; ``TreeDistanceOp(lowering="ancestry")`` runs it
    through the same row kernel. Answer parity with the builder and SWI is
    in ``TestDotProductVersions`` (it is one of the versions there); these
    are the structural checks.
    """

    def test_reads_never_use_a_raw_id(self):
        for name, parents in TREES.items():
            with self.subTest(tree=name):
                case = ancestry_case(parents)
                ops = case["ops"]
                self.assertTrue(any(op["op"] == "index_read" for op in ops))
                self.assertEqual(raw_id_reads(ops, {"q_node", "q_anc"}), [])
                # the gates are the validity flags, computed before any read
                gates = {op["out"]: op["gate"] for op in ops if op["out"] in ("q_node", "q_anc")}
                self.assertEqual(gates, {"q_node": "row_va", "q_anc": "row_vb"})
                first_read = next(i for i, op in enumerate(ops) if op["op"] == "index_read")
                flags = [i for i, op in enumerate(ops) if op["out"] in ("row_va", "row_vb")]
                self.assertTrue(all(i < first_read for i in flags))
        # and the same taint check holds for the builder
        self.assertEqual(raw_id_reads(build_case(10, 4)["ops"], {"sa_g", "sb_g"}), [])

    def test_unknown_ids_never_mark_a_row_incomplete(self):
        parents = TREES["decl_example"]
        op = TreeDistanceOp(parents, max_depth=8, lowering="ancestry")
        ids = torch.tensor([[0, 1], [8, 2], [-5, 99], [2**24, 3], [3, 2**24], [4, 7]])
        dist, bad, status = op(ids)
        self.assertEqual(bad.tolist(), [1, 1, 1, 1, 2, 0])
        self.assertEqual(dist.tolist(), [0, 0, 0, 0, 0, 5])
        self.assertTrue(bool((status == ROW_OK).all()))

    def test_case_comes_from_the_module(self):
        case = ancestry_case(TREES["decl_example"])
        self.assertEqual([t["name"] for t in case["decls"]["tables"]], ["chain", "anc_count"])
        self.assertEqual(case["state0"]["tables"]["anc_count"], [0, 1, 2, 2, 3, 3, 3, 4])
        with self.assertRaisesRegex(RuntimeError, "ancestry lowering failed"):
            ancestry_case([0, 3, 1])  # not topologically numbered


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "torch and swipl required")
class TestDeclaration(unittest.TestCase):
    def _export(self, path):
        return subprocess.run(["swipl", str(EXPORT), "--", str(path), "tree_distance/3"],
                              capture_output=True, text=True)

    def test_example_exports_and_builds(self):
        proc = self._export(DECL)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        spec = json.loads(proc.stdout)
        self.assertEqual((spec["params"], spec["gradient"], spec["max_depth"]), ("frozen", "stop", 64))
        self.assertEqual(spec["parents"], TREES["decl_example"])
        op = TreeDistanceOp.from_export(spec)
        dist, _bad, _status = op(torch.tensor([[4, 7]]))
        self.assertEqual(dist.tolist(), [5])

    def test_refusals(self):
        import tempfile

        base = DECL.read_text(encoding="utf-8")
        cases = {
            "gradient_by": ("gradient(stop)", "gradient(by(g/5, wrt([a]), exact))"),
            "learnable": ("params(frozen)", "params(learnable)"),
            "missing_bound": ("bound(max_depth(64)),", ""),
            "bad_arity": ("outputs([dist-int]),", "outputs([dist-int, extra-int]),"),
        }
        for name, (old, new) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                text = base.replace(old, new).replace(
                    "'../../src/unifyweaver/targets/ptx_predicate'",
                    repr(str(TARGETS / "ptx_predicate")))
                path = Path(td) / "decl.pl"
                path.write_text(text, encoding="utf-8")
                proc = self._export(path)
                self.assertNotEqual(proc.returncode, 0, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

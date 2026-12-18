# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The PTX tree-distance kernel as a JAX op through XLA FFI.

The boundary checks need only JAX (any platform). The rest needs JAX with a
CUDA GPU (skipped otherwise), swipl for the SWI oracle and a C++ compiler
with cuda.h for the handler. The comparison with the PyTorch
op runs when torch with CUDA is importable in the same process.

    python3 tests/test_ptx_tree_distance_jax.py

Checks, for every lowering (builder, ancestry, bsearch):
  * every answer equals SWI's on the declared example tree (every ordered
    pair, unknown IDs included) and on 4,475 rows of a 255-node tree
    (including IDs beyond 2^24);
  * the same rows equal the PyTorch op's (dist, bad, status);
  * two depth-64 leaves meeting only at the root: 128;
  * under jax.jit: identical results, one custom call in the compiled
    program and no host callback, and it runs with transfers disallowed;
  * gradient stop: grad through the IDs is zero, the rest of the program
    still differentiates;
  * an empty batch, bad shapes and boolean IDs;
  * host IDs that are not integers, do not fit int32 or leave an explicitly
    declared range raise, with jax_enable_x64 off and on, and never wrap;
  * a batch mixing valid and unknown IDs: the unknown rows are bad and the
    valid ones keep their distances, from the host and via put_ids -> jit;
  * a table whose size is not the lowering's raises before the launch;
  * with CPU-only JAX (a subprocess, JAX_PLATFORMS=cpu) the call raises a
    RuntimeError naming the CUDA requirement.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import warnings
import unittest
from unittest import mock
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

try:
    import jax

    jax.config.update("jax_enable_x64", True)  # int64 IDs beyond 2^31 in the parity rows
    import jax.numpy as jnp
    import numpy as np

    HAVE_JAX = True
    HAVE_GPU = any(d.platform == "gpu" for d in jax.devices())
except Exception:  # noqa: BLE001 - no JAX or no GPU: skip
    HAVE_JAX = HAVE_GPU = False

ORACLE = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_reference.pl"
EXPORT = REPO_ROOT / "scripts" / "ptx_predicate_export.pl"
DECL = REPO_ROOT / "examples" / "ptx_tree_distance" / "tree_distance_decl.pl"
LOWERINGS = ("builder", "ancestry", "bsearch")


def swi_reference(parents, pairs):
    out = subprocess.run(["swipl", "-q", str(ORACLE), "reference"],
                         input=json.dumps({"parents": parents, "pairs": [list(p) for p in pairs]}),
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["integer"]


def as_terms(pairs, dist, bad):
    return [str(int(d)) if k == 0 else f"error(existence_error(tree_node,{(a, b)[k - 1]}))"
            for (a, b), d, k in zip(pairs, list(dist), list(bad))]


def chain_tree(depth):
    parents, prev = [0], 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    left, prev = prev, 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    return parents, left, prev


def torch_cuda():
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


@unittest.skipUnless(HAVE_JAX, "needs JAX")
class BoundaryTest(unittest.TestCase):
    """The checks before a launch. No GPU, compiler or cuda.h: the FFI
    library is replaced, and any launch fails the test."""

    PARENTS = [i // 2 for i in range(1, 8)]   # 7 nodes

    def setUp(self):
        from wam_circuit_py import ptx_tree_distance_jax as mod

        self.mod = mod
        lib = mock.Mock()
        lib.ptx_ffi_register.return_value = 0
        self.launch = mock.Mock(side_effect=AssertionError("launched"))
        for target, name, new in ((mod, "_library", lambda: lib),
                                  (mod, "_require_gpu", lambda: None),
                                  (jax.ffi, "ffi_call", self.launch)):
            patch = mock.patch.object(target, name, new)
            patch.start()
            self.addCleanup(patch.stop)

    def op(self, lowering="builder", parents=None, **kw):
        if lowering == "ancestry" and shutil.which("swipl") is None:
            self.skipTest("the ancestry lowering needs swipl")
        return self.mod.TreeDistanceJax(parents or self.PARENTS, max_depth=4, lowering=lowering, **kw)

    def test_wide_host_ids_raise(self):
        op = self.op()
        for x64 in (False, True):
            with jax.experimental.enable_x64(x64):
                for big in (2**31, 2**32 + 1, 2**40, -2**31 - 1, -2**32 + 1):
                    for ids in ([[1, big]], np.array([[big, 2]], dtype=np.int64)):
                        for call in (op, op.put_ids, lambda i: op.apply(op._host_tables, i)):
                            with self.subTest(x64=x64, big=big, kind=type(ids).__name__):
                                with self.assertRaisesRegex(ValueError, "does not fit int32"):
                                    call(ids)
        for ids in ([[1, 2**70]], [[2**63, -1]], np.array([[2**64 - 1, 1]], dtype=np.uint64)):
            with self.assertRaisesRegex(ValueError, "does not fit int32"):
                op(ids)
        self.launch.assert_not_called()

    def test_x64_off_would_wrap_without_the_check(self):
        # What the check guards against: 2^32 + 1 is node 1 after JAX narrows it.
        with jax.experimental.enable_x64(False), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(int(jnp.asarray(np.array([2**32 + 1], dtype=np.int64))[0]), 1)

    def test_no_declared_range_accepts_any_int32(self):
        op = self.op()                          # 7 nodes, but 1..7 is not a declaration
        self.assertIsNone(op.id_range)
        ids = [[1, 0], [-1, 8], [2**31 - 1, -2**31]]
        for x64 in (False, True):
            with jax.experimental.enable_x64(x64):
                for kind in (ids, np.array(ids, dtype=np.int64)):
                    got = op.put_ids(kind)
                    self.assertEqual((got.dtype, got.tolist()), (jnp.int32, ids))
                    with self.assertRaisesRegex(AssertionError, "launched"):  # left to the kernel
                        op(kind)

    def test_declared_range(self):
        op = self.op(id_range=(2, 5))           # narrower than the 7 loaded nodes
        np.testing.assert_array_equal(op.put_ids([[2, 5]]), [[2, 5]])
        with mock.patch.object(jax, "device_put", side_effect=AssertionError("converted")):
            for bad in (1, 6, 0, 8):
                for ids in ([[2, bad]], np.array([[bad, 2]])):
                    for call in (op, op.put_ids, lambda i: op.apply(op._host_tables, i)):
                        with self.assertRaisesRegex(ValueError, r"outside the declared range \[2, 5\]"):
                            call(ids)
        self.launch.assert_not_called()
        wide = self.op(id_range=(-5, 1000))     # in range but no such node: the kernel's bad row
        np.testing.assert_array_equal(wide.put_ids([[-5, 1000]]), [[-5, 1000]])
        for bad_range in ((1, 2**31), (-2**31 - 1, 7), (5, 4)):
            with self.assertRaises(ValueError):
                self.op(id_range=bad_range)

    def test_host_dtype_and_shape(self):
        op = self.op()
        for ids in ([[1.0, 2]], [[True, 2]], [["1", 2]], np.ones((2, 2)), np.ones((2, 2), dtype=bool),
                    np.array([[1, 2]], dtype=object)):
            with self.assertRaises(TypeError):
                op(ids)
        for ids in ([[1, 2, 3]], [[1, 2], [3]], np.ones(2, dtype=int), np.ones((2, 3), dtype=int)):
            with self.assertRaises(ValueError):
                op(ids)
        for ids in ([[1, 7]], [(np.int64(1), 7)], np.array([[1, 7]], dtype=np.uint8)):
            got = op.put_ids(ids)
            self.assertEqual((got.dtype, got.tolist()), (jnp.int32, [[1, 7]]))
        for ids in ([], np.zeros((0, 2), dtype=np.int64)):
            self.assertEqual(op.put_ids(ids).shape, (0, 2))
        self.launch.assert_not_called()

    def test_bsearch_declares_its_own_layout(self):
        # 7 nodes, real depth 2, declared bound 4: bsearch rows are 3 wide, the builder's 5.
        builder, bsearch = self.op("builder"), self.op("bsearch")
        self.assertEqual(bsearch.table_layout, (("depth", 7), ("paths", 7 * 3)))
        self.assertEqual(dict(builder.table_layout), {"depth": 7, "paths": 7 * 5})
        for op, other in ((bsearch, builder), (builder, bsearch)):
            with self.assertRaisesRegex(ValueError, f"does not match the '{op.lowering}' lowering"):
                op.apply(other._host_tables, [[1, 2]])
        self.launch.assert_not_called()

    def test_wrong_table_raises_before_launch(self):
        for lw in LOWERINGS:
            with self.subTest(lowering=lw):
                op = self.op(lw)
                good = op._host_tables
                self.assertEqual(good.shape, (sum(size for _, size in op.table_layout),))
                other = self.op(lw, parents=[i // 2 for i in range(1, 16)])._host_tables
                x = jnp.ones((1, 2), dtype=jnp.float32)
                for bad in (good[:-1], np.append(good, 0), good[None, :], good[:0], other):
                    for call in (lambda t: op.apply(t, [[1, 2]]), lambda t: op.forward_rows(t, x),
                                 lambda t: jax.jit(op.apply)(t, op.put_ids([[1, 2]]))):
                        with self.assertRaisesRegex(ValueError, f"does not match the '{lw}' lowering"):
                            call(bad)
                self.launch.assert_not_called()
                with self.assertRaisesRegex(AssertionError, "launched"):   # the right one gets there
                    op.apply(good, [[1, 2]])
                self.launch.reset_mock()


@unittest.skipUnless(HAVE_GPU, "needs JAX with a CUDA GPU")
class TreeDistanceJaxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wam_circuit_py.ptx_codegen import ROW_OK
        from wam_circuit_py.ptx_tree_distance_jax import TreeDistanceJax

        cls.ROW_OK, cls.TreeDistanceJax = ROW_OK, TreeDistanceJax
        cls.parents = [i // 2 for i in range(1, 256)]
        pairs = [(a, b) for a in range(0, 258, 3) for b in range(0, 258, 5)]
        cls.pairs = pairs + [(-1, 2), (2, 2**40), (2**24 + 1, 1)]
        cls.want = swi_reference(cls.parents, cls.pairs)
        cls.ops = {lw: TreeDistanceJax(cls.parents, max_depth=8, lowering=lw) for lw in LOWERINGS}

    def run_op(self, op, pairs):
        dist, bad, status = jax.device_get(op(jnp.asarray(pairs, dtype=jnp.int64)))
        return dist, bad, status

    def test_declared_tree_matches_swi(self):
        spec = json.loads(subprocess.run(["swipl", str(EXPORT), "--", str(DECL), "tree_distance/3"],
                                         capture_output=True, text=True, check=True).stdout)
        small = [(a, b) for a in range(0, 9) for b in range(0, 9)]
        want = swi_reference(spec["parents"], small)
        for lw in LOWERINGS:
            op = self.TreeDistanceJax(spec["parents"], max_depth=int(spec["max_depth"]), lowering=lw)
            dist, bad, status = self.run_op(op, small)
            self.assertEqual(as_terms(small, dist, bad), want, lw)
            self.assertTrue((status == self.ROW_OK).all(), lw)

    def test_255_node_tree_matches_swi(self):
        for lw, op in self.ops.items():
            dist, bad, status = self.run_op(op, self.pairs)
            got = as_terms(self.pairs, dist, bad)
            mism = [i for i, (g, w) in enumerate(zip(got, self.want)) if g != w]
            self.assertEqual(mism, [], f"{lw}: first mismatch {mism[:1]}")
            self.assertTrue((status == self.ROW_OK).all(), lw)
            self.assertEqual(len(self.pairs), 4475)

    def test_matches_pytorch_op(self):
        torch = torch_cuda()
        if torch is None:
            self.skipTest("torch with CUDA not importable here")
        from wam_circuit_py.ptx_tree_distance import TreeDistanceOp

        ids = torch.tensor(self.pairs, dtype=torch.int64, device="cuda")
        for lw, op in self.ops.items():
            ref = [t.cpu().numpy() for t in TreeDistanceOp(self.parents, max_depth=8, lowering=lw)(ids)]
            got = self.run_op(op, self.pairs)
            for r, g, name in zip(ref, got, ("dist", "bad", "status")):
                np.testing.assert_array_equal(g, r, err_msg=f"{lw} {name}")

    def test_depth_64_pair_is_128(self):
        parents, left, right = chain_tree(64)
        for lw in LOWERINGS:
            op = self.TreeDistanceJax(parents, max_depth=64, lowering=lw)
            dist, bad, status = self.run_op(op, [(left, right), (right, left)])
            self.assertEqual(list(dist), [128, 128], lw)
            self.assertEqual(list(bad), [0, 0], lw)

    def test_under_jit(self):
        for lw, op in self.ops.items():
            with self.subTest(lowering=lw):
                self._under_jit(op)

    def _under_jit(self, op):
        ids = jax.device_put(jnp.asarray(self.pairs, dtype=jnp.int64))
        eager = jax.device_get(op(ids))
        f = jax.jit(op.apply)
        with jax.transfer_guard("disallow"):
            jitted = f(op.tables, ids)
            jax.block_until_ready(jitted)
        for e, j in zip(eager, jax.device_get(jitted)):
            np.testing.assert_array_equal(e, j)
        hlo = f.lower(op.tables, ids).as_text()
        self.assertEqual(hlo.count("custom_call @uw_ptx_row_kernel"), 1)
        self.assertNotIn("callback", hlo.lower())

        # inside a larger program, with the tables as an argument
        @jax.jit
        def total(tables, ids):
            dist, bad, _ = op.apply(tables, ids)
            return jnp.where(bad == 0, dist, 0).sum()
        want = int(np.where(eager[1] == 0, eager[0], 0).sum())
        self.assertEqual(int(total(op.tables, ids)), want)

    def test_host_ids_match_device_ids(self):
        known = [p for p in self.pairs if 1 <= min(p) and max(p) <= 255]
        for lw, op in self.ops.items():
            want = self.run_op(op, known)
            for x64 in (False, True):
                with jax.experimental.enable_x64(x64):
                    for got in (op(known), op(np.array(known)),
                                jax.jit(op.apply)(op.tables, op.put_ids(known))):
                        for w, g in zip(want, jax.device_get(got)):
                            np.testing.assert_array_equal(g, w, err_msg=f"{lw} x64={x64}")

    def test_mixed_valid_and_unknown_ids(self):
        # (a, b, bad): 255 nodes, so 0, negatives and 256 up name no node
        rows = [(4, 7, 0), (0, 7, 1), (255, 1, 0), (7, 256, 2), (128, 255, 0), (-1, 300, 1),
                (1, -2**31, 2), (5, 5, 0), (2**31 - 1, 5, 1), (9, 2**24 + 1, 2), (200, 3, 0)]
        pairs = [(a, b) for a, b, _ in rows]
        want_bad = [bad for _, _, bad in rows]
        want = swi_reference(self.parents, pairs)
        valid = [i for i, bad in enumerate(want_bad) if bad == 0]
        for lw, op in self.ops.items():
            self.assertIsNone(op.id_range)
            alone = self.run_op(op, [pairs[i] for i in valid])[0]
            for x64 in (False, True):
                with jax.experimental.enable_x64(x64):
                    for path, got in (("list", op(pairs)), ("numpy", op(np.array(pairs, dtype=np.int64))),
                                      ("put_ids -> jit", jax.jit(op.apply)(op.tables, op.put_ids(pairs)))):
                        with self.subTest(lowering=lw, x64=x64, path=path):
                            dist, bad, status = jax.device_get(got)
                            self.assertEqual(bad.tolist(), want_bad)
                            self.assertEqual(as_terms(pairs, dist, bad), want)
                            np.testing.assert_array_equal(dist[valid], alone)
                            self.assertTrue((status == self.ROW_OK).all())

    def test_wrong_table_raises(self):
        for op in self.ops.values():
            with self.assertRaisesRegex(ValueError, "does not match"):
                op.apply(op.tables[:-1], [[1, 2]])

    def test_gradient_stop(self):
        op = self.ops["builder"]
        ids = jnp.asarray([[4.0, 7.0], [2.0, 3.0]])

        def f(w):
            dist, _bad, _ = op(ids * w)                # IDs depend on w, but are stopped
            return (dist.astype(jnp.float32) * w).sum()  # this path still differentiates
        g = jax.grad(f)(jnp.float32(1.0))
        dist, _, _ = jax.device_get(op(ids))
        self.assertEqual(float(g), float(dist.sum()))

    def test_empty_and_bad_inputs(self):
        op = self.ops["builder"]
        dist, bad, status = op(jnp.zeros((0, 2), dtype=jnp.int32))
        self.assertEqual((dist.shape, bad.shape, status.shape), ((0,), (0,), (0,)))
        with self.assertRaises(ValueError):
            op(jnp.zeros((3,), dtype=jnp.int32))
        with self.assertRaises(ValueError):
            op(jnp.zeros((3, 3), dtype=jnp.int32))
        with self.assertRaises(TypeError):
            op(jnp.zeros((3, 2), dtype=bool))
        # float IDs that are not exact integers are unknown nodes, not rounded
        dist, bad, _ = jax.device_get(op(jnp.asarray([[4.5, 7.0], [4.0, 7.0]])))
        self.assertEqual(list(bad), [1, 0])

    def test_cpu_only_jax_raises(self):
        code = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(REPO_ROOT / 'src' / 'unifyweaver' / 'targets')!r})
            import jax.numpy as jnp
            from wam_circuit_py.ptx_tree_distance_jax import TreeDistanceJax
            op = TreeDistanceJax([0, 1, 1], max_depth=4)
            try:
                op(jnp.asarray([[1, 2]]))
            except RuntimeError as exc:
                print("RAISED", exc)
        """)
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertIn("RAISED", out.stdout, out.stderr[-2000:])
        self.assertIn("needs JAX with a CUDA GPU", out.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

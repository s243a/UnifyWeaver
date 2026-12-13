# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare the resident JAX plan on an explicit device with #4468."""
import argparse
import json
import unittest
from unittest.mock import patch

import jax
import numpy as np

import resident_jax as demo

# complex64 product of four unit codes; observed error is ~1e-7.
RAW_TOL = 1e-5


class ResidentTests(unittest.TestCase):
    platform = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.device = demo.select_device(cls.platform)
        cls.codec = demo.load_codec()

    def compare(self, tree, parents, pairs):
        expected = json.loads(demo.swi("reference", {"parents": parents, "pairs": pairs}))
        ids = tree.inputs(pairs)
        self.assertEqual(ids.device, self.device)
        for mode in ("integer", "phase"):
            with jax.transfer_guard("disallow_explicit"):
                output = tree.run(mode, ids)
                jax.block_until_ready(output)
            for array in output:
                self.assertEqual(array.device, self.device)
            actual = demo.readout(pairs, jax.device_get(output), self.codec)
            self.assertEqual(actual, expected[mode])

    def test_reuse_and_order(self):
        parents = [0, 1, 2, 2, 4]
        pairs = [(3, 5), (1, 1), (5, 3), (3, 5), (4, 5), (2, 5)]
        host = demo.prepare(parents, self.codec)
        with patch.object(jax, "device_put", wraps=jax.device_put) as put:
            tree = demo.ResidentTree(host, self.device)
            tables = (tree.paths, tree.depths, tree.codes)
            self.assertEqual(put.call_count, 1)
            put.reset_mock()
            for batch in (pairs, [(1, 5)], [], pairs[::-1], pairs):
                self.compare(tree, parents, batch)
            # One input array per batch, no table upload inside either arm.
            self.assertEqual(put.call_count, 5)
            for call in put.call_args_list:
                self.assertEqual(call.args[0].shape[1:], (2,))
            for old, current in zip(tables, (tree.paths, tree.depths, tree.codes)):
                self.assertIs(old, current)
                self.assertEqual(current.device, self.device)

    def test_same_shape_different_ancestry(self):
        # Same depths and compiled shapes. The LCA of 4 and 5 changes.
        a, b = [0, 1, 1, 2, 2], [0, 1, 1, 2, 3]
        first = demo.ResidentTree(demo.prepare(a, self.codec), self.device)
        second = demo.ResidentTree(demo.prepare(b, self.codec), self.device)
        pairs = [(4, 5), (0, 5), (5, 4), (4, 6), (0, 6), (4, 4)]
        for tree, parents in ((first, a), (second, b), (first, a)):
            self.compare(tree, parents, pairs)

    def assert_raw_parity(self, parents, pairs, raw, bad):
        """Raw complex rows equal SWI's encoding of each distance, before decoding."""
        encoded = json.loads(demo.swi("encoded", {"parents": parents, "pairs": pairs}))
        self.assertEqual(len(encoded), len(raw))
        for row, (expected, index) in enumerate(zip(encoded, bad)):
            if expected is None:
                self.assertNotEqual(index, 0, msg=f"row {row}: SWI refused, device did not")
                continue
            self.assertEqual(index, 0, msg=f"row {row}: device masked a valid pair")
            want = np.array([complex(c, s) for c, s in expected])
            err = np.abs(raw[row].astype(np.complex128) - want).max()
            self.assertLessEqual(err, RAW_TOL, msg=f"row {row} {pairs[row]}: |raw - SWI| = {err:.3g}")

    def raw_phase(self, tree, pairs):
        ids = tree.inputs(pairs)  # the one explicit upload per batch
        with jax.transfer_guard("disallow_explicit"):
            output = tree.run("phase", ids)
            jax.block_until_ready(output)
        return jax.device_get(output)

    def test_raw_phase_codes_match_swi_encoding(self):
        cases = [
            ([0, 1, 1, 3, 2, 4, 5], [(a, b) for a in range(1, 8) for b in range(1, 8)]),
            ([0, *range(1, 500), 1, *range(501, 999)], [(500, 999), (999, 500), (500, 499), (1, 500)]),
            ([0, 1, 1], [(0, 3), (1, 2), (3, 4), (2**32 + 1, 1), (3, 3)]),
        ]
        for parents, pairs in cases:
            tree = demo.ResidentTree(demo.prepare(parents, self.codec), self.device)
            bad, raw = self.raw_phase(tree, pairs)
            self.assert_raw_parity(parents, pairs, raw, bad)

    def test_raw_parity_catches_scale_down(self):
        # Scale every resident code by 0.9: each raw row shrinks to 0.9**4 = 0.66,
        # still above MIN_RADIUS, so every integer still decodes correctly ...
        parents = [0, 1, 1, 3, 2, 4, 5]
        pairs = [(a, b) for a in range(1, 8) for b in range(1, 8)]
        paths, depths, codes = demo.prepare(parents, self.codec)
        tree = demo.ResidentTree((paths, depths, (codes * 0.9).astype(codes.dtype)), self.device)
        bad, raw = self.raw_phase(tree, pairs)
        expected = json.loads(demo.swi("reference", {"parents": parents, "pairs": pairs}))
        self.assertEqual(demo.readout(pairs, (bad, raw), self.codec), expected["phase"])
        # ... but the raw parity check must still fail.
        with self.assertRaises(AssertionError):
            self.assert_raw_parity(parents, pairs, raw, bad)

    def test_empty_batch_stays_on_explicit_cpu(self):
        # With a GPU present and the CPU selected explicitly, an empty batch
        # must not come back on the default (GPU) backend.
        try:
            jax.devices("gpu")
        except RuntimeError:
            self.skipTest("needs a GPU-enabled JAX with a visible GPU")
        cpu = demo.select_device("cpu")
        tree = demo.ResidentTree(demo.prepare([0, 1, 1, 2], self.codec), cpu)
        ids = tree.inputs([])
        self.assertEqual(ids.device, cpu)
        for mode in ("integer", "phase"):
            with jax.transfer_guard("disallow_explicit"):
                output = tree.run(mode, ids)
                jax.block_until_ready(output)
            for array in output:
                self.assertEqual(array.shape[0], 0)
                self.assertEqual(array.device, cpu, msg=f"{mode} arm")

    def test_all_ordered_pairs(self):
        parents = [0, 1, 1, 3, 2, 4, 5]
        tree = demo.ResidentTree(demo.prepare(parents, self.codec), self.device)
        self.compare(tree, parents, [(a, b) for a in range(1, 8) for b in range(1, 8)])

    def test_bad_ids_do_not_alias_or_drop_rows(self):
        parents = [0, 1, 1]
        tree = demo.ResidentTree(demo.prepare(parents, self.codec), self.device)
        self.compare(tree, parents, [(0, 3), (1, 2), (3, 4), (-1, 0),
                                     (2**32 + 1, 1), (2, -(2**31)), (3, 3)])
        for bad in (True, 1.5, "1"):
            with self.assertRaises(TypeError):
                tree.inputs([(bad, 2)])

    def test_boundaries(self):
        parents = [0, *range(1, 500), 1, *range(501, 999)]
        tree = demo.ResidentTree(demo.prepare(parents, self.codec), self.device)
        self.compare(tree, parents, [(500, 999), (999, 500), (500, 499), (1, 500)])
        with self.assertRaisesRegex(ValueError, "tree_distance_range"):
            demo.prepare(list(range(501)), self.codec)
        for bad in ([], [0, 0], [0, 2]):
            with self.assertRaises(ValueError):
                demo.prepare(bad, self.codec)

    def test_refusals_and_no_scalar_shortcut(self):
        paths, depths, codes = demo.prepare([0, 1, 1, 1], self.codec)
        depths.fill(0)  # phase path must still give distance 1 for node 2
        codes[2, 0] = 0
        codes[3, 0] = complex(*self.codec.encode(2)[0])
        tree = demo.ResidentTree((paths, depths, codes), self.device)
        pairs = [(1, 2), (1, 3), (1, 4), (2, 1)]
        output = tree.run("phase", tree.inputs(pairs))
        actual = demo.readout(pairs, jax.device_get(output), self.codec)
        raw = jax.device_get(output[1])
        rows = np.stack([raw.real, raw.imag], axis=-1).tolist()
        self.assertEqual(actual, json.loads(demo.swi("decode", rows)))
        self.assertEqual(actual, ["value(1)", "refused(small_radius(7))",
                                  "refused(check_mismatch([2,1,1,1]))", "value(1)"])

    def test_no_implicit_fallback(self):
        with patch.object(jax, "devices", side_effect=RuntimeError("missing")):
            with self.assertRaisesRegex(RuntimeError, "gpu unavailable"):
                demo.select_device("gpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("gpu", "cpu"), required=True)
    ResidentTests.platform = parser.parse_args().device
    unittest.main(argv=[__file__], verbosity=2)

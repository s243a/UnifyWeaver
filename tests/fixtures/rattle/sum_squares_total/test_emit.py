#!/usr/bin/env python3
"""Independent deterministic derivation checks (not a native proof run)."""
import json
from pathlib import Path
import tempfile
import unittest

import emit


class TotalFixture(unittest.TestCase):
    def setUp(self):
        self.partial, self.meta = emit.load_anchor()
        self.variants = emit.derive(self.partial)
        self.total = self.variants["sqtot_length_20261230"]
        self.constant = self.variants["sqtot_const_20261230"]
        self.diagnostic = self.variants["sqtot_goals_20261230"]

    def changed(self, a, b):
        return {p for p in a if a[p] != b[p]}

    def test_partial_identical(self):
        self.assertEqual(self.variants["sqtot_partial_anchor_20261230"], self.partial)

    def test_total_narrow_delta(self):
        self.assertEqual(self.changed(self.partial, self.total),
                         {"src/lib.rt", "proofs/Invariants.antt"})
        self.assertEqual(self.total[emit.SOURCE].replace(b"#[total]", b"#[partial]"),
                         self.partial[emit.SOURCE])
        self.assertEqual(self.total[emit.INVARIANTS].replace(emit.LENGTH, b""),
                         self.partial[emit.INVARIANTS])
        self.assertIn(b"from native.List use length", self.total[emit.INVARIANTS])

    def test_constant_only(self):
        self.assertEqual(self.changed(self.total, self.constant), {emit.INVARIANTS})
        self.assertEqual(self.constant[emit.INVARIANTS].replace(emit.CONSTANT, emit.LENGTH),
                         self.total[emit.INVARIANTS])

    def test_diagnostic_only(self):
        self.assertEqual(self.changed(self.total, self.diagnostic), {emit.ANSWER})
        self.assertNotIn(b"pub sum_squares-", self.diagnostic[emit.ANSWER])

    def test_all_anchor_mutants_rejected(self):
        for p in self.partial:
            with self.subTest(p=p), self.assertRaises(ValueError):
                emit.derive({**self.partial, p: self.partial[p] + b"\n"})

    def test_missing_extra_anchor_rejected(self):
        for p in self.partial:
            with self.subTest(p=p), self.assertRaises(ValueError):
                emit.derive({q: b for q, b in self.partial.items() if p != q})
        with self.assertRaises(ValueError):
            emit.derive({**self.partial, "extra.txt": b"extra"})

    def test_manifest_and_reemission_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["a", "b"]:
                emit.emit(root / name, None)
            read = lambda x: {p.relative_to(root / x): p.read_bytes()
                              for p in (root / x).rglob("*") if p.is_file()}
            self.assertEqual(read("a"), read("b"))
            manifest = json.loads((root / "a/manifest.json").read_text())
            self.assertEqual(manifest["native_status"], "not_run")
            self.assertEqual(manifest["partial_source"], "pinned_archive")
            self.assertEqual(len(manifest["files"]), 26)
            for name, rec in manifest["files"].items():
                data = (root / "a" / name).read_bytes()
                self.assertEqual(rec, {"bytes": len(data), "sha256": emit.sha(data)})
            with self.assertRaises(FileExistsError):
                emit.emit(root / "a", None)

    def test_fresh_partial_pin_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fresh = root / "fresh"
            for name, data in self.partial.items():
                p = fresh / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            emit.emit(root / "out", fresh)
            manifest = json.loads((root / "out/manifest.json").read_text())
            self.assertEqual(manifest["partial_source"], "fresh_public_api_and_archive")
            (fresh / emit.SOURCE).write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                emit.emit(root / "bad", fresh)
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

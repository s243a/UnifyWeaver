#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy and JAX parity for the A7 counting quantifiers.

``at_least(K)``, ``at_most(K)``, ``exactly(K)`` and ``most`` from
``wam_circuit_quantifiers``, in K3 and the two-channel Belnap encoding,
dumped by ``main_counting`` in ``tests/wam_circuit_quantifier_parity_dump.pl``.
The counts are integer sums of the per-member body wires and the answer
is two boolean comparisons on them, so the backends must agree exactly.

As in ``test_wam_circuit_quantifier_parity``, every backend run must
match the Prolog final state exactly, decode to the reference fold's
answer, and, for a fixture, decode to the stated answer.

Backends: NumPy (every assignment), JAX eager (every assignment on
domains of up to 2 members and the fixtures, two assignments of every
other circuit) and whole-circuit ``jax.jit`` (every assignment, one
compile per circuit). All CPU. Skips cleanly when swipl, numpy or jax is
missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_counting_parity -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

from test_wam_circuit_quantifier_parity import (  # noqa: E402
    HAVE_JAX,
    HAVE_NUMPY,
    _case,
    _ParityMixin,
)
from wam_circuit_fixture_cache import cache_path, load_fixtures  # noqa: E402

_cached = cache_path("count")
HAVE_FIXTURES = shutil.which("swipl") is not None or (
    _cached is not None and _cached.is_file()
)

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_circuit
    from wam_circuit_py.numpy_backend import NumpyBackend

if HAVE_JAX:
    from wam_circuit_py.jax_backend import JaxBackend
    from wam_circuit_py.jax_circuit_jit import compile_whole_circuit

_CIRCUITS = None


def _circuits() -> list:
    global _CIRCUITS
    if _CIRCUITS is None:
        _CIRCUITS = load_fixtures("count", label="A7 counting quantifiers")
    return _CIRCUITS


def _family(quant: str) -> str:
    return quant.split("(")[0]


@unittest.skipUnless(HAVE_FIXTURES, "swipl (or a cached count.jsonl) required")
class TestCountingDump(unittest.TestCase):
    """The dump itself: coverage, and Prolog circuit = reference fold."""

    def test_coverage(self):
        circuits = _circuits()
        self.assertEqual(
            set(Counter(c["group"] for c in circuits)),
            {"exhaustive", "conflicts", "fixture", "deep"},
        )
        self.assertEqual({c["encoding"] for c in circuits}, {"k3", "belnap"})
        self.assertEqual(
            {_family(c["quant"]) for c in circuits},
            {"at_least", "at_most", "exactly", "most"},
        )
        self.assertEqual(max(c["n"] for c in circuits), 128)
        # On the large domains every family reaches true, false and
        # unknown in K3, so the thresholds are really crossed there.
        seen = defaultdict(set)
        for c in circuits:
            if c["group"] == "deep" and c["encoding"] == "k3":
                for a in c["assignments"]:
                    seen[_family(c["quant"])].add(a["reference"])
        for fam, refs in seen.items():
            self.assertEqual(refs, {"true", "false", "unknown"}, msg=fam)
        refs = {
            a["reference"]
            for c in circuits
            if c["group"] == "conflicts"
            for a in c["assignments"]
        }
        self.assertEqual(refs, {"true", "false", "unknown", "both"})

    def test_prolog_circuit_matches_reference(self):
        for c in _circuits():
            for a in c["assignments"]:
                self.assertEqual(a["circuit"], a["reference"], msg=c["name"])
                self.assertEqual(a["expected"]["status"], "ok", msg=c["name"])


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestCountingNumpy(_ParityMixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = NumpyBackend()
        n = 0
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))
                n += 1
        self.assertGreater(n, 10000)


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestCountingJaxEager(_ParityMixin, unittest.TestCase):
    def test_eager(self):
        backend = JaxBackend()
        for c in _circuits():
            every = c["group"] == "fixture" or c["n"] <= 2
            picked = c["assignments"] if every else c["assignments"][:2]
            for a in picked:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestCountingJaxWholeJit(_ParityMixin, unittest.TestCase):
    def test_compile_once_run_every_assignment(self):
        n = 0
        for c in _circuits():
            eng = compile_whole_circuit(_case(c, c["assignments"][0]))
            for a in c["assignments"]:
                self.check(c, a, eng.run_state0(a["state0"]))
                n += 1
        self.assertGreater(n, 10000)


if __name__ == "__main__":
    unittest.main()

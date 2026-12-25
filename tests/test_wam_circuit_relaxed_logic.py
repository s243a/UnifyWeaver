#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The relaxed (trainable) A7 logic reaches the exact answers as τ → 0.

``wam_circuit_py.relaxed_logic`` softens the A7 quantifiers (log-mean-exp
and its dual), the counting thresholds (sigmoids on exact counts) and the
staged gate (Boolean presence bit, weighted defaults, optional sigmoid
veto). This suite runs it on the inputs of the exact circuits' parity
dumps (``quant``, ``count`` and ``gates``, the same JSONL the NumPy / JAX
parity suites use) and checks, at each temperature in ``TAUS`` where the
error bound leaves the decision unambiguous, that the relaxed value

  * is within the stated error bound of the exact circuit's output wires
    (the Prolog evaluator's final state in the dump),
  * decodes to the reference fold's answer, and the stated answer of a
    fixture.

The bounds (module docstring of ``relaxed_logic``): ∀ / ∃ over N members
of a body with c binary connectives on its deepest path are within
τ (log N + c log 2); a count's L and U move by at most D · c · τ log 2
(twice that in K3, where told true is relu(2x - 1)), and a side whose
integer margin stays above that shift is within 2 τ log 2 + sigmoid
tail of the exact bit.

Separate tests check gradients (softmin weights, zero gradient to the
defaults where hard evidence is present), the sigmoid veto, masks for
padded batches (including non-finite padding), bounded values, an
explicit hard-presence bit, and jit / vmap. All CPU. Skips when jax is missing, and
the dump-based tests skip when neither swipl nor a fixture cache is there.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_relaxed_logic -v
  WAM_RELAXED_IMPL=circuits python3 -m unittest tests.test_wam_circuit_relaxed_logic -v
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

from wam_circuit_fixture_cache import cache_path, load_fixtures  # noqa: E402

try:
    import numpy as np

    import jax
    import jax.numpy as jnp

    # The rules as real circuits have the same functions and pass the same tests.
    if os.environ.get("WAM_RELAXED_IMPL", "jax") == "circuits":
        from wam_circuit_py import relaxed_circuits as rl
    else:
        from wam_circuit_py import relaxed_logic as rl

    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False


def _have(kind: str) -> bool:
    cached = cache_path(kind)
    return shutil.which("swipl") is not None or (cached is not None and cached.is_file())


TAUS = (1e-2, 1e-3, 1e-4)
LOG2 = math.log(2.0)
F32 = 2e-5  # float32 slack on values of order 1


def _quant_cases(kind: str, label: str):
    """Yield each dumped circuit of a fixture kind."""
    for circuit in load_fixtures(kind, label=label):
        yield circuit


def _member_arrays(circuit: dict, atoms: list):
    """Stack every assignment's tables: K3 values in [0, 1], or (for, against)."""
    n = int(circuit["n"])
    out = {}
    for atom in atoms:
        if circuit["encoding"] == "k3":
            rows = [a["state0"]["tables"][f"k3_{atom}"][:n] for a in circuit["assignments"]]
            out[atom] = np.asarray(rows, dtype=np.float32).reshape(len(rows), n) / 2.0
        else:
            fs = [a["state0"]["tables"][f"bf_{atom}"][:n] for a in circuit["assignments"]]
            as_ = [a["state0"]["tables"][f"ba_{atom}"][:n] for a in circuit["assignments"]]
            out[atom] = (np.asarray(fs, dtype=np.float32).reshape(len(fs), n),
                         np.asarray(as_, dtype=np.float32).reshape(len(as_), n))
    return out


def _exact_outputs(circuit: dict):
    w = [a["expected"]["wires"] for a in circuit["assignments"]]
    if circuit["encoding"] == "k3":
        return np.asarray([x["q_out"] for x in w], dtype=np.float64) / 2.0
    return (np.asarray([x["q_for"] for x in w], dtype=np.float64),
            np.asarray([x["q_against"] for x in w], dtype=np.float64))


def _sigmoid_tail(margin: float, tau: float) -> float:
    if margin <= 0:
        return 1.0
    return 1.0 / (1.0 + math.exp(min(margin / tau, 700.0)))


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class _DumpMixin:
    def check_quant_circuit(self, circuit: dict, counting: bool, stats: dict) -> None:
        body = rl.parse_term(circuit["body"])
        quant = circuit["quant"]
        atoms = rl.body_atoms(body)
        arrays = _member_arrays(circuit, atoms)
        exact = _exact_outputs(circuit)
        n = int(circuit["n"])
        c = rl.body_connectives(body)
        k3 = circuit["encoding"] == "k3"
        tested = 0
        for tau in TAUS:
            if counting:
                # Worst shift of L or U from the soft body, and the margin
                # that leaves the sigmoid after it.
                shift = n * c * tau * LOG2 * (2.0 if k3 else 1.0)
                if shift >= 0.25:
                    continue
                bound = 2.0 * tau * LOG2 + _sigmoid_tail(0.5 - shift, tau) + F32
            else:
                bound = tau * ((math.log(n) if n > 1 else 0.0) + c * LOG2) + F32
                if bound >= 0.25:
                    continue
            tested += 1
            if k3:
                got = np.asarray(rl.k3_quant(quant, body, arrays, tau))
                err = np.max(np.abs(got - exact)) if got.size else 0.0
                decoded = [rl.decode_k3(x) for x in got]
            else:
                f, a = rl.belnap_quant(quant, body, arrays, tau)
                f, a = np.asarray(f), np.asarray(a)
                err = max(np.max(np.abs(f - exact[0])), np.max(np.abs(a - exact[1])))
                decoded = [rl.decode_belnap(x, y) for x, y in zip(f, a)]
            label = f"{circuit['name']} tau={tau}"
            self.assertLessEqual(err, bound, msg=label)
            for got_s, asg in zip(decoded, circuit["assignments"]):
                self.assertEqual(got_s, asg["reference"], msg=f"{label}: {asg['state0']['tables']}")
                if "stated" in asg:
                    self.assertEqual(got_s, asg["stated"], msg=label)
            stats["inputs"] += len(circuit["assignments"])
            stats["max_err"][tau] = max(stats["max_err"].get(tau, 0.0), float(err))
        self.assertGreater(tested, 0, msg=f"{circuit['name']}: no temperature small enough")
        stats["circuits"] += 1


@unittest.skipUnless(HAVE_JAX, "jax not installed")
@unittest.skipUnless(_have("quant"), "swipl and fixture cache missing")
class TestRelaxedQuantifiersDump(_DumpMixin, unittest.TestCase):
    def test_forall_exists_reach_exact(self):
        stats = {"circuits": 0, "inputs": 0, "max_err": {}}
        for circuit in _quant_cases("quant", "A7 quantifiers"):
            with self.subTest(circuit=circuit["name"]):
                self.check_quant_circuit(circuit, counting=False, stats=stats)
        print(f"\n  relaxed forall/exists: {stats['circuits']} circuits, "
              f"{stats['inputs']} (input, tau) checks, max error by tau "
              f"{ {t: f'{e:.2e}' for t, e in sorted(stats['max_err'].items())} }")
        self.assertEqual(stats["circuits"], 214)


@unittest.skipUnless(HAVE_JAX, "jax not installed")
@unittest.skipUnless(_have("count"), "swipl and fixture cache missing")
class TestRelaxedCountingDump(_DumpMixin, unittest.TestCase):
    def test_counting_reaches_exact(self):
        stats = {"circuits": 0, "inputs": 0, "max_err": {}}
        for circuit in _quant_cases("count", "A7 counting"):
            with self.subTest(circuit=circuit["name"]):
                self.check_quant_circuit(circuit, counting=True, stats=stats)
        print(f"\n  relaxed counting: {stats['circuits']} circuits, "
              f"{stats['inputs']} (input, tau) checks, max error by tau "
              f"{ {t: f'{e:.2e}' for t, e in sorted(stats['max_err'].items())} }")
        self.assertEqual(stats["circuits"], 375)


@unittest.skipUnless(HAVE_JAX, "jax not installed")
@unittest.skipUnless(_have("gates"), "swipl and fixture cache missing")
class TestRelaxedGatesDump(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = {c["name"]: c for c in load_fixtures("gates", label="A7 gates")}

    def test_connectives(self):
        for op in ("and", "or", "not"):
            line = self.lines[f"connective_{op}"]
            for tau in TAUS:
                for asg in line["assignments"]:
                    w0, we = asg["state0"]["wires"], asg["expected"]["wires"]
                    x1 = (jnp.float32(w0["f1"]), jnp.float32(w0["a1"]))
                    x2 = (jnp.float32(w0["f2"]), jnp.float32(w0["a2"]))
                    body = ("not", "x") if op == "not" else (op, "x", "y")
                    f, a = rl.belnap_body(body, {"x": x1, "y": x2}, tau)
                    label = f"{op} tau={tau} {w0}"
                    self.assertLessEqual(abs(float(f) - we["fo"]), tau * LOG2 + F32, msg=label)
                    self.assertLessEqual(abs(float(a) - we["ao"]), tau * LOG2 + F32, msg=label)
                    self.assertEqual(rl.decode_belnap(f, a), asg["reference"], msg=label)

    def test_staged_gate(self):
        line = self.lines["gate"]
        wires = {"for": "g_for", "against": "g_against", "show": "g_show",
                 "keep": "g_keep", "hard_conflict": "g_hard_conflict",
                 "soft_conflict": "g_soft_conflict"}
        for tau in TAUS:
            for asg in line["assignments"]:
                w0, we = asg["state0"]["wires"], asg["expected"]["wires"]
                g = rl.soft_gate(*(jnp.float32(w0[k]) for k in
                                   ("h_for", "h_against", "s_for", "s_against")), tau)
                label = f"tau={tau} {w0}"
                for k, wk in wires.items():
                    self.assertLessEqual(abs(float(g[k]) - we[wk]), tau * LOG2 + F32,
                                         msg=f"{label} {k}")
                self.assertEqual(rl.decode_gate(g),
                                 asg["reference"], msg=label)

    def test_keep_mask(self):
        masks = [c for c in self.lines.values() if c["kind"] == "keep_mask"]
        self.assertEqual(len(masks), 5)
        for line in masks:
            for asg in line["assignments"]:
                ref = asg["reference"]
                n = len(ref["keep"])
                t = asg["state0"]["tables"]
                cols = [jnp.asarray(t[k][:n], dtype=jnp.float32)
                        for k in ("hf", "ha", "sf", "sa", "score")]
                for tau in TAUS:
                    out = rl.soft_keep_mask(*cols[:4], cols[4], tau)
                    label = f"{line['name']} tau={tau}"
                    one = tau * LOG2 + F32
                    np.testing.assert_allclose(np.asarray(out["keep"]), ref["keep"],
                                               atol=one, rtol=0, err_msg=label)
                    np.testing.assert_allclose(np.asarray(out["gated"]), ref["gated"],
                                               atol=9 * one, rtol=0, err_msg=label)
                    for k in ("kept", "shown", "hard_conflicts", "soft_conflicts"):
                        self.assertLessEqual(abs(float(out[k]) - ref[k]), max(n, 1) * one,
                                             msg=f"{label} {k}")
                        self.assertGreaterEqual(float(out[k]), 0.0, msg=f"{label} {k}")
                    self.assertEqual([int(float(x) > 0.5) for x in out["keep"]],
                                     ref["keep"], msg=label)


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class TestRelaxedGradients(unittest.TestCase):
    def test_softmin_weights(self):
        x = jnp.asarray([0.9, 0.2, 0.6, 0.21])
        for tau, conc in ((0.1, 0.4), (1e-3, 0.999)):
            g = jax.grad(lambda v: rl.k3_forall(v, tau))(x)
            self.assertAlmostEqual(float(jnp.sum(g)), 1.0, places=5)
            self.assertEqual(int(jnp.argmax(g)), 1)
            self.assertGreater(float(g[1]), conc)
        g = jax.grad(lambda v: rl.k3_exists(v, 1e-3))(x)
        self.assertEqual(int(jnp.argmax(g)), 0)

    def test_count_gradient_near_threshold(self):
        # Two members told true, one open: at_least(3) hinges on the open one.
        def f(v):
            return rl.k3_quant("at_least(3)", "p", {"p": v}, tau=1e-2, tau_count=0.5)
        v = jnp.asarray([1.0, 1.0, 0.8])
        g = jax.grad(f)(v)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
        self.assertGreater(float(g[2]), 0.0)

    def test_hard_evidence_blocks_default_gradient(self):
        def show(sf, wf, hf, ha):
            return rl.soft_gate(hf, ha, sf, 0.0, 0.05, w_for=wf)["show"]

        for hf, ha in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.2)):
            gs, gw = jax.grad(show, argnums=(0, 1))(0.7, 0.9, hf, ha)
            self.assertEqual(float(gs), 0.0, msg=(hf, ha))
            self.assertEqual(float(gw), 0.0, msg=(hf, ha))
        # No hard evidence: the default flows through with weight w.
        g = rl.soft_gate(0.0, 0.0, 0.7, 0.0, 0.05, w_for=0.9)
        self.assertAlmostEqual(float(g["for"]), 0.63, places=5)
        dfor = jax.grad(lambda sf, wf: rl.soft_gate(0.0, 0.0, sf, 0.0, 0.05, w_for=wf)["for"],
                        argnums=(0, 1))(0.7, 0.9)
        self.assertAlmostEqual(float(dfor[0]), 0.9, places=5)
        self.assertAlmostEqual(float(dfor[1]), 0.7, places=5)

    def test_presence_is_boolean(self):
        # A7: a gate of 1 - H_against would let 0.8 * w through; P vetoes.
        g = rl.soft_gate(0.0, 0.2, 1.0, 0.0, 1e-3)
        self.assertEqual(float(g["p"]), 1.0)
        self.assertEqual(float(g["s_for"]), 0.0)

    def test_sigmoid_veto(self):
        for tau in TAUS:
            self.assertLess(float(rl.sigmoid_veto(0.4, 0.5, tau)), 1e-4)
            self.assertGreater(float(rl.sigmoid_veto(0.6, 0.5, tau)), 1 - 1e-4)
            self.assertAlmostEqual(float(rl.sigmoid_veto(0.5, 0.5, tau)), 0.5, places=6)
        self.assertEqual(float(rl.hard_veto(0.5, 0.5)), 0.0)
        self.assertEqual(float(rl.hard_veto(0.51, 0.5)), 1.0)

        def s_for(h):
            v = rl.sigmoid_veto(h, 0.5, 0.1)
            return rl.soft_gate(0.0, 0.0, 1.0, 0.0, 0.05, veto=v)["s_for"]

        self.assertLess(float(jax.grad(s_for)(0.5)), 0.0)
        # The veto blocks the default; it never sets the against wire.
        g = rl.soft_gate(0.0, 0.0, 1.0, 0.0, 1e-3, veto=rl.hard_veto(0.9, 0.5))
        self.assertEqual(rl.decode_gate(g), "keep/unknown")
        self.assertEqual(float(g["against"]), 0.0)


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class TestRelaxedMasksAndJit(unittest.TestCase):
    def test_mask_matches_unpadded(self):
        key = jax.random.PRNGKey(4537)
        x = jax.random.uniform(key, (4, 7))
        lens = [7, 3, 1, 0]
        mask = jnp.arange(7)[None, :] < jnp.asarray(lens)[:, None]
        for quant in ("forall", "exists", "at_least(2)", "at_most(1)", "exactly(1)", "most"):
            padded = rl.k3_quant(quant, "p", {"p": x}, 0.05, mask=mask)
            for i, n in enumerate(lens):
                alone = rl.k3_quant(quant, "p", {"p": x[i, :n]}, 0.05)
                self.assertAlmostEqual(float(padded[i]), float(alone), places=5,
                                       msg=(quant, n))
            fa = rl.belnap_quant(quant, "p", {"p": (x, 1 - x)}, 0.05, mask=mask)
            for i, n in enumerate(lens):
                fb = rl.belnap_quant(quant, "p", {"p": (x[i, :n], 1 - x[i, :n])}, 0.05)
                for j in range(2):
                    self.assertAlmostEqual(float(fa[j][i]), float(fb[j]), places=5,
                                           msg=(quant, n))

    def test_empty_domain_identities(self):
        e = jnp.zeros((0,))
        self.assertEqual(float(rl.k3_quant("forall", "p", {"p": e}, 0.1)), 1.0)
        self.assertEqual(float(rl.k3_quant("exists", "p", {"p": e}, 0.1)), 0.0)
        f, a = rl.belnap_quant("forall", "p", {"p": (e, e)}, 0.1)
        self.assertEqual((float(f), float(a)), (1.0, 0.0))
        f, a = rl.belnap_quant("exists", "p", {"p": (e, e)}, 0.1)
        self.assertEqual((float(f), float(a)), (0.0, 1.0))
        mask = jnp.zeros((1, 3), dtype=bool)
        x = jnp.ones((1, 3))
        self.assertEqual(float(rl.k3_quant("forall", "p", {"p": x}, 0.1, mask=mask)[0]), 1.0)
        g = jax.grad(lambda v: rl.k3_quant("exists", "p", {"p": v}, 0.1, mask=mask)[0])(x)
        self.assertTrue(bool(jnp.all(g == 0.0)))

    def test_jit_vmap_training_step(self):
        # Learn a default weight so that "show" matches a target on rows
        # with no hard evidence; hard rows must not move the weight.
        hf = jnp.asarray([0.0, 0.0, 1.0, 0.0])
        ha = jnp.asarray([0.0, 0.0, 0.0, 1.0])
        sf = jnp.asarray([1.0, 0.8, 1.0, 1.0])
        target = jnp.asarray([1.0, 1.0, 1.0, 0.0])

        @jax.jit
        def loss(w):
            out = jax.vmap(lambda a, b, c: rl.soft_gate(a, b, c, 0.0, 0.05, w_for=w)["show"])(
                hf, ha, sf)
            return jnp.mean((out - target) ** 2)

        w = jnp.float32(0.3)
        start = float(loss(w))
        for _ in range(50):
            w = w - 0.5 * jax.grad(loss)(w)
        self.assertLess(float(loss(w)), start)
        self.assertGreater(float(w), 0.3)

    def test_parse_term(self):
        self.assertEqual(rl.parse_term("or(not(p),and(p,q))"),
                         ("or", ("not", "p"), ("and", "p", "q")))
        self.assertEqual(rl.parse_term("at_least(16777217)"), ("at_least", 16777217))
        self.assertEqual(rl.parse_term("feathers"), "feathers")
        with self.assertRaises(ValueError):
            rl.parse_term("and(p,")


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class TestRelaxedComposition(unittest.TestCase):
    """dot's review of 1fb808a: bounded values, hard presence, padding."""

    def test_values_stay_in_range(self):
        self.assertEqual(float(rl.soft_and2(0.0, 0.0, 0.1)), 0.0)
        self.assertEqual(float(rl.soft_or2(1.0, 1.0, 0.1)), 1.0)
        x = jax.random.uniform(jax.random.PRNGKey(7), (50, 9))
        lo, hi = jnp.min(x, axis=-1), jnp.max(x, axis=-1)
        for tau in (1.0, 0.1, 1e-3):
            for f in (rl.k3_forall, rl.k3_exists):
                v = f(x, tau)
                self.assertTrue(bool(jnp.all((v >= lo - 1e-6) & (v <= hi + 1e-6))))
        # All true: forall reads exactly 1, never above.
        self.assertEqual(float(rl.k3_forall(jnp.ones(128), 0.05)), 1.0)
        # Raising one input never lowers the result.
        y = x.at[:, 0].add(0.1)
        self.assertTrue(bool(jnp.all(rl.k3_exists(y, 0.1) >= rl.k3_exists(x, 0.1) - 1e-6)))

    def test_unknown_exists_lets_default_apply(self):
        # Two unknown members under Belnap exists: the relaxed hard wires
        # are exactly 0, so P = 0 and the default applies.
        z = jnp.zeros(2)
        hf, ha = rl.belnap_quant("exists", "p", {"p": (z, z)}, 1e-2)
        self.assertEqual((float(hf), float(ha)), (0.0, 0.0))
        g = rl.soft_gate(hf, ha, 1.0, 0.0, 1e-3)
        self.assertEqual(float(g["p"]), 0.0)
        self.assertEqual(rl.decode_gate(g), "show/soft")

    def test_explicit_presence(self):
        # Relaxed hard scores with no hard evidence: the hard path's bit
        # says absent, so the small scores reach neither readout nor flags.
        g = rl.soft_gate(1e-3, 2e-3, 0.0, 1.0, 1e-3, presence=False)
        self.assertEqual(float(g["p"]), 0.0)
        self.assertEqual(float(g["for"]), 0.0)
        self.assertEqual(float(g["against"]), 1.0)
        self.assertEqual(float(g["hard_conflict"]), 0.0)
        self.assertEqual(rl.decode_gate(g), "prune/soft")
        # Genuine weak hard evidence (0.2) with the bit set: default vetoed,
        # zero gradient to the default and its weight.
        def show(sf, wf):
            return rl.soft_gate(0.0, 0.2, sf, 0.0, 0.05, w_for=wf, presence=True)["show"]

        gs, gw = jax.grad(show, argnums=(0, 1))(0.7, 0.9)
        self.assertEqual((float(gs), float(gw)), (0.0, 0.0))
        g = rl.soft_gate(0.0, 0.2, 1.0, 0.0, 1e-3, presence=True)
        self.assertEqual(float(g["s_for"]), 0.0)
        self.assertAlmostEqual(float(g["against"]), 0.2, places=6)

    def test_mask_broadcast_counts_same_members(self):
        x = jnp.asarray([[1.0, 1.0]])
        for quant in ("at_least(2)", "at_most(1)", "exactly(2)", "most", "forall"):
            a = rl.k3_quant(quant, "p", {"p": x}, 1e-3, mask=jnp.asarray([True]))
            b = rl.k3_quant(quant, "p", {"p": x}, 1e-3)
            self.assertAlmostEqual(float(a[0]), float(b[0]), places=6, msg=quant)

    def test_nonfinite_padding(self):
        x = jnp.asarray([[1.0, 0.5, jnp.nan, jnp.inf], [0.0, -jnp.inf, jnp.nan, jnp.nan]])
        mask = jnp.asarray([[True, True, False, False], [True, False, False, False]])
        for quant in ("forall", "exists", "at_least(1)", "exactly(1)", "most"):
            for body in ("p", ("and", "p", ("not", "p"))):
                def f(v):
                    return jnp.sum(rl.k3_quant(quant, body, {"p": v}, 0.05, mask=mask))

                def g(v):
                    fa = rl.belnap_quant(quant, body, {"p": (v, 1 - v)}, 0.05, mask=mask)
                    return jnp.sum(fa[0] + fa[1])

                for fn in (f, g):
                    self.assertTrue(bool(jnp.isfinite(fn(x))), msg=(quant, body))
                    self.assertTrue(bool(jnp.all(jnp.isfinite(jax.grad(fn)(x)))),
                                    msg=(quant, body))
        out = rl.soft_keep_mask(x, x, x, x, x, 0.05, mask=mask)
        for k in ("kept", "shown", "hard_conflicts", "soft_conflicts"):
            self.assertTrue(bool(jnp.all(jnp.isfinite(out[k]))), msg=k)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out["gated"]))))

    def test_decode_basis_follows_presence_bit(self):
        # dot at 292ca3e: hard scores (1, 0) with an absent bit and soft
        # (0, 1): the defaults prune, so the basis is soft, not hard.
        g = rl.soft_gate(1.0, 0.0, 0.0, 1.0, 1e-3, presence=False)
        self.assertEqual(rl.decode_gate(g), "prune/soft")
        g = rl.soft_gate(1.0, 0.0, 0.0, 1.0, 1e-3, presence=True)
        self.assertEqual(rl.decode_gate(g), "show/hard")

    def test_tau_gradient_ignores_padding(self):
        x = jnp.asarray([0.3, 0.8, jnp.nan, jnp.inf])
        mask = jnp.asarray([True, True, False, False])
        for f in (rl.soft_max, rl.soft_min):
            v, dt = jax.value_and_grad(lambda tau: f(x, tau, mask=mask))(0.1)
            self.assertTrue(bool(jnp.isfinite(v)) and bool(jnp.isfinite(dt)), msg=f.__name__)
            dx = jax.grad(lambda v_: f(v_, 0.1, mask=mask))(x)
            self.assertTrue(bool(jnp.all(jnp.isfinite(dx))), msg=f.__name__)

    def test_keep_mask_scalar_broadcast(self):
        hf = jnp.asarray([0.0, jnp.nan])
        out = rl.soft_keep_mask(hf, 0.0, 1.0, 0.0, jnp.asarray([2.0, jnp.inf]), 1e-3,
                                veto=0.5, mask=[True, False])
        self.assertEqual(out["keep"].shape, (2,))
        self.assertAlmostEqual(float(out["kept"]), 1.0, delta=1e-3 * math.log(2) + 1e-6)
        self.assertEqual(float(out["keep"][1]), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out["gated"]))))
        # Veto 0.5 halves the default: for = 0.5, still shown.
        self.assertAlmostEqual(float(out["gate"]["for"][0]), 0.5, places=6)

    def test_keep_mask_nan_weight_in_padding(self):
        # dot at a8c0f72: a padded candidate's weight is cleaned too.
        w = jnp.asarray([0.8, jnp.nan])
        mask = jnp.asarray([True, False])

        def kept(sf, w_):
            return rl.soft_keep_mask(0.0, 0.0, sf, 0.0, 1.0, 0.05, w_for=w_, mask=mask)["kept"]

        sf = jnp.asarray([1.0, 1.0])
        out = rl.soft_keep_mask(0.0, 0.0, sf, 0.0, 1.0, 0.05, w_for=w, mask=mask)
        for k in ("for", "show", "keep", "s_for"):
            self.assertTrue(bool(jnp.all(jnp.isfinite(out["gate"][k]))), msg=k)
        gs, gw = jax.grad(kept, argnums=(0, 1))(sf, w)
        self.assertTrue(bool(jnp.all(jnp.isfinite(gs))) and bool(jnp.all(jnp.isfinite(gw))))
        self.assertEqual((float(gs[1]), float(gw[1])), (0.0, 0.0))

    def test_exactly_combines_at_truth_temperature(self):
        L = U = jnp.asarray(2.0)
        t, f = rl.soft_count_sides("exactly(2)", L, U, jnp.asarray(3.0), 1.0, 1e-3)
        t1, f1 = rl.soft_count_sides("at_least(2)", L, U, jnp.asarray(3.0), 1.0)
        t2, f2 = rl.soft_count_sides("at_most(2)", L, U, jnp.asarray(3.0), 1.0)
        self.assertAlmostEqual(float(t), float(rl.soft_and2(t1, t2, 1e-3)), places=6)
        self.assertAlmostEqual(float(f), float(rl.soft_or2(f1, f2, 1e-3)), places=6)


if __name__ == "__main__":
    unittest.main()

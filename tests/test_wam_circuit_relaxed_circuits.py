#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The relaxed A7 rules as real circuits: values, statuses and gradients.

The rules and all their tolerances are in ``wam_circuit_relaxed.pl``; the
dump is ``tests/wam_circuit_relaxed_parity_dump.pl``. Checks:

1. ``relaxed_rules.json``, which ``relaxed_circuits.py`` runs, is what the Prolog
   file exports now;
2. each rule and each whole formula on NumPy and JAX has the status of the
   float64 Prolog reference on every dumped case, and its values within the
   declared tolerance;
3. values and full Jacobians agree with the hand-written JAX in
   ``relaxed_logic.py``, run in float64, on random
   operands over each rule's declared range, every output against every
   input. That reference's own derivatives are checked by finite differences;
4. the public functions build a formula out of single rules: they agree with
   the whole-formula circuit;
5. a failing batch element is reported, gives NaN there and changes nothing
   elsewhere, and malformed bits are refused.

``test_wam_circuit_relaxed_logic.py`` also runs on this module, with
``WAM_RELAXED_IMPL=circuits``.

Set ``WAM_REAL_REPORT=1`` to print the measured errors beside the limits.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_relaxed_circuits -v
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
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
    import jax
    import jax.numpy as jnp
    import numpy as np

    from wam_circuit_py import real_circuit as rc
    from wam_circuit_py import relaxed_circuits as rl
    from wam_circuit_py import relaxed_logic as ref

    try:
        from jax import enable_x64
    except ImportError:
        from jax.experimental import enable_x64
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False

_cached = cache_path("relaxed")
HAVE_SWIPL = shutil.which("swipl") is not None
HAVE_FIXTURES = HAVE_SWIPL or (_cached is not None and _cached.is_file())
REPORT = os.environ.get("WAM_REAL_REPORT") == "1"
BATCH = 256
KINK = 1e-4  # a K3 count's relu(2v - 1) has a corner at v = 1/2


@functools.lru_cache(maxsize=None)
def _lines(kind: str) -> list:
    return [d for d in load_fixtures("relaxed", label="relaxed rules") if d["kind"] == kind]


def _circuit(d: dict) -> dict:
    return d["circuit"] if d["kind"] == "quant" else rl._rules()[d["name"]]


def _label(d: dict) -> str:
    return d["name"] if d["kind"] == "rule" else f"{d['encoding']} {d['quant']} {d['body']}"


# ---------------------------------------------------------------------------
# The hand-written JAX for each rule, by the rule's input and output names
# ---------------------------------------------------------------------------


def _tally(t, f, m):
    L, U, D = ref._counts(t, f, m)
    return {"l": L, "u": U, "d": D}


def _sides(name):
    # Thresholds are Python integers there, so shift the counts instead.
    def run(i):
        d = i.get("d", 0.0)
        k = i.get("k", 0.0)
        quant = name if name == "most" else (name, 0)
        t, f = ref.soft_count_sides(quant, i["l"] - k, i["u"] - k, d, i["tau_c"], i.get("tau"))
        return {"t": t, "f": f}
    return run


def _gate(i, **kw):
    g = ref.soft_gate(i["hf"], i["ha"], i["sf"], i["sa"], i["tau"], i["wf"], i["wa"], i["v"], **kw)
    g["present"] = g.pop("p")
    return g


def _keep(i, **kw):
    o = ref.soft_keep_mask(i["hf"], i["ha"], i["sf"], i["sa"], i["score"], i["tau"],
                           i["wf"], i["wa"], i["v"], i["m"], **kw)
    g = o.pop("gate")
    g["present"] = g.pop("p")
    # The circuit has 0 on every wire of a padded candidate.
    g = {k: jnp.where(i["m"], v, 0.0) for k, v in g.items()}
    return {**o, **g}


ORACLE = {
    "soft_or": lambda i: {"y": ref.soft_or2(i["a"], i["b"], i["tau"])},
    "soft_and": lambda i: {"y": ref.soft_and2(i["a"], i["b"], i["tau"])},
    "soft_not": lambda i: {"y": 1.0 - i["a"]},
    "soft_max": lambda i: {"y": ref.soft_max(i["x"], i["tau"], i["m"], i["empty"])},
    "soft_min": lambda i: {"y": ref.soft_min(i["x"], i["tau"], i["m"], i["empty"])},
    "k3_tally": lambda i: _tally(*ref.k3_told(i["x"]), i["m"]),
    "belnap_tally": lambda i: _tally(i["for"], i["against"], i["m"]),
    "at_least": _sides("at_least"),
    "at_most": _sides("at_most"),
    "exactly": _sides("exactly"),
    "most": _sides("most"),
    "k3_join": lambda i: {"y": 0.5 * (i["t"] + (1.0 - i["f"]))},
    "sigmoid_veto": lambda i: {"y": ref.sigmoid_veto(i["h"], i["theta"], i["tau"])},
    "hard_veto": lambda i: {"y": ref.hard_veto(i["h"], i["theta"])},
    "presence": lambda i: {"y": ref.presence(i["hf"], i["ha"], i["eps"])},
    "gate": lambda i: _gate(i, presence=i["p"]),
    "gate_exact_hard": lambda i: _gate(i, presence_eps=i["eps"]),
    "keep_mask": lambda i: _keep(i, presence=i["p"]),
    "keep_mask_exact_hard": lambda i: _keep(i, presence_eps=i["eps"]),
    "context_mix": lambda i: ref.context_mix(i["logits"], i["for_c"], i["against_c"], i["tau"]),
}


def _quant_oracle(d):
    quant, body = d["quant"], rl.parse_term(d["body"])
    names = rl.body_atoms(body)

    def run(i):
        tc = i.get("tau_c")
        if d["encoding"] == "k3":
            atoms = {a: i[f"x_{a}"] for a in names}
            return {"y": ref.k3_quant(quant, body, atoms, i["tau"], tc, i["m"])}
        atoms = {a: (i[f"for_{a}"], i[f"against_{a}"]) for a in names}
        t, f = ref.belnap_quant(quant, body, atoms, i["tau"], tc, i["m"])
        return {"t": t, "f": f}
    return run


# ---------------------------------------------------------------------------
# Random operands over a rule's declared range
# ---------------------------------------------------------------------------


def _draw(rng, name: str, r: dict, shape: tuple):
    lo, hi = r["lo"], r["hi"]
    if r["kind"] == "whole":
        v = rng.integers(lo, hi + 1, shape)
    elif r["kind"] == "scale":
        v = lo * np.exp(rng.random(shape) * np.log(hi / lo))
    else:
        v = lo + rng.random(shape) * (hi - lo)
        if name in ("hf", "ha"):  # both sides of the presence bit
            v = v * (rng.random(shape) < 0.5)
    return np.asarray(v, dtype=np.float32)


def _batch(rng, d: dict, n: int) -> tuple:
    """(reals, bits) for BATCH random calls of n members."""
    reals, bits = {}, {}
    for w in _circuit(d)["inputs"]:
        shape = (BATCH,) if w["size"] is None else (BATCH, n)
        if w["kind"] == "bit":
            bits[w["name"]] = rng.random(shape) < (0.8 if w["name"] == "m" else 0.5)
        else:
            reals[w["name"]] = _draw(rng, w["name"], d["ranges"][w["name"]], shape)
    return reals, bits


def _values_and_jacobian(fn, reals: dict, bits: dict):
    """Outputs and d output / d input for every pair, over the batch. One
    pullback of all outputs in one vector: a pullback for each output would
    compile the circuit's reverse pass as many times."""
    first = {k: v[0] for k, v in {**reals, **bits}.items()}
    shapes = {k: v.shape for k, v in jax.eval_shape(fn, first).items()}

    def both(r, b):
        def flat(v):
            out = fn({**v, **b})
            y = jnp.concatenate([jnp.ravel(out[k]) for k in shapes])
            return y, y
        jac, y = jax.jacrev(flat, has_aux=True)(r)
        return y, jac

    y, jac = jax.tree_util.tree_map(np.asarray, jax.jit(jax.vmap(both))(reals, bits))
    outs, jacs, at = {}, {}, 0
    for k, shape in shapes.items():
        size = int(np.prod(shape))
        outs[k] = y[:, at : at + size].reshape((BATCH,) + shape)
        jacs[k] = {w: v[:, at : at + size].reshape((BATCH,) + shape + v.shape[2:])
                   for w, v in jac.items()}
        at += size
    return outs, jacs


def _sizes(d: dict) -> list:
    if all(w["size"] is None for w in _circuit(d)["inputs"]):
        return [1]
    return ([4] if d["kind"] == "rule" else []) + [d["max_n"]]


class _Compare(unittest.TestCase):
    def compare(self, d: dict, oracle, grad_tol) -> None:
        circuit, label = _circuit(d), _label(d)
        tols = {o["name"]: o["abs"] for o in circuit["outputs"]}
        rng = np.random.default_rng(4600)
        worst: dict = {}

        def run(i):
            outs, op, _ = rc.trace(circuit, i, jnp)
            return {**{k: v for k, (v, _) in outs.items()}, "op": op.astype(jnp.float32)}

        for n in _sizes(d):
            reals, bits = _batch(rng, d, n)
            got, gjac = _values_and_jacobian(run, reals, bits)
            self.assertTrue(np.all(got.pop("op") == -1), (label, n))
            with enable_x64(True):
                r64 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in reals.items()}
                want, wjac = _values_and_jacobian(oracle, r64, bits)
                smooth = self.away_from_corners(d, r64, bits)
            self.assertGreater(np.mean(smooth), 0.95, (label, n))
            temps = [reals[t] for t in ("tau", "tau_c") if t in reals]
            T = np.min(temps, axis=0).astype(np.float64) if temps else np.ones(BATCH)
            for out, tol in tols.items():
                err = np.abs(got[out].astype(np.float64) - want[out])
                e = float(np.max(err, initial=0))
                self.assertLessEqual(e, tol, (label, n, out))
                worst[out] = max(worst.get(out, (0, 0)), (e / tol if tol else 0.0, e))
                for wrt in reals:
                    cs = grad_tol(out, wrt)
                    lim = sum(c / T**j for j, c in enumerate(cs))
                    g, w = gjac[out][wrt], wjac[out][wrt]
                    self.assertEqual(g.shape, w.shape, (label, out, wrt))
                    self.assertTrue(np.all(np.isfinite(g)), (label, n, out, wrt))
                    axes = tuple(range(1, g.ndim))
                    err = np.max(np.abs(g.astype(np.float64) - w), axis=axes, initial=0)
                    ratio = np.where(smooth, err / np.maximum(lim, 1e-30), 0.0)
                    k = int(np.argmax(ratio))
                    self.assertLessEqual(ratio[k], 1.0, (label, n, out, wrt, float(T[k]), float(err[k])))
                    key = f"d{out}/d{wrt}"
                    worst[key] = max(worst.get(key, (0, 0)), (float(ratio[k]), float(err[k])))
        if REPORT:
            for key, (ratio, e) in worst.items():
                print(f"RELAXED {label:40s} {key:28s} error {e:9.2e}, {100 * ratio:5.1f}% of limit")

    @staticmethod
    def away_from_corners(d, reals, bits):
        """Calls whose gradient is well defined. The one corner that rounding
        can cross is relu(2v - 1) in a K3 count over a computed body v."""
        if d["kind"] != "quant" or d["encoding"] != "k3" or "tau_c" not in reals:
            return np.ones(BATCH, dtype=bool)
        body = rl.parse_term(d["body"])
        atoms = {a: reals[f"x_{a}"] for a in rl.body_atoms(body)}
        v = jax.vmap(lambda a, t: ref.k3_body(body, a, t))(atoms, reals["tau"])
        return np.asarray(jnp.all((jnp.abs(2 * v - 1) > KINK) | ~bits["m"], axis=-1))


@unittest.skipUnless(HAVE_JAX and HAVE_SWIPL, "jax and swipl required")
class TestExport(unittest.TestCase):
    def test_rules_file_is_current(self):
        proc = subprocess.run(
            ["swipl", "-q", "-g", "relaxed_rules_write(user_output)", "-t", "halt",
             str(TARGETS / "wam_circuit_relaxed.pl")],
            capture_output=True, text=True, check=True, cwd=str(REPO_ROOT),
        )  # fmt: skip
        # Parsed, because SWI-Prolog versions differ in the spaces they write.
        self.assertEqual(json.loads(proc.stdout), json.loads(rl.RULES_FILE.read_text(encoding="utf-8")),
                         "relaxed_rules.json is stale: see relaxed_rules_write/1")


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax and swipl required")
class TestAgainstPrologReference(unittest.TestCase):
    def test_values_and_status(self):
        seen = set()
        for d in _lines("rule") + _lines("quant"):
            circuit, label = _circuit(d), _label(d)
            tols = {o["name"]: o["abs"] for o in circuit["outputs"]}
            runs = [("numpy", lambda i: rc.evaluate_real_numpy(circuit, i)),
                    ("jax", rc.compile_real_jax(circuit, jit=False))]
            for case in d["cases"]:
                want = case["expected"]
                seen.add(want["cause"])
                for name, run in runs:
                    got = run(case["inputs"])
                    msg = (label, name, case["inputs"])
                    self.assertEqual((got.status, got.op, got.cause),
                                     (want["status"], want["op"], want["cause"]), msg)
                    if want["status"] != "ok":
                        continue
                    for out, tol in tols.items():
                        g, w = got.outputs[out], want["outputs"][out]
                        self.assertNotIn(None, np.ravel(np.asarray(g, dtype=object)), msg)
                        err = np.abs(np.asarray(g, dtype=float) - np.asarray(w, dtype=float))
                        self.assertLessEqual(float(np.max(err, initial=0)), tol, (out, *msg))
        self.assertEqual(seen, {None, "domain", "non_finite"})

    def test_every_rule_is_covered(self):
        names = {d["name"] for d in _lines("rule")}
        self.assertEqual(names, set(rl._rules()))
        self.assertEqual(names, set(ORACLE))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax and swipl required")
class TestAgainstHandWrittenJax(_Compare):
    def test_rules(self):
        for d in _lines("rule"):
            tol = {(g["out"], g["in"]): g["tol"] for g in d["grads"]}
            with self.subTest(rule=d["name"]):
                self.compare(d, ORACLE[d["name"]], lambda o, i, tol=tol: tol[o, i])

    def test_whole_formulas(self):
        # Bodies with a connective only: compiling 48 reverse passes takes
        # minutes, and p and not(p) add nothing to the rules' own Jacobians.
        # The dump covers the values of all 48.
        self.assertEqual(len(_lines("quant")), 48)
        for d in (d for d in _lines("quant") if d["depth"] > 0):
            grads = d["grads"]
            with self.subTest(formula=_label(d)):
                self.compare(d, _quant_oracle(d), lambda o, i, g=grads: g.get(i, g["atom"]))

    def test_reference_derivatives(self):
        # The oracle's automatic derivatives against central differences.
        from jax.test_util import check_grads

        x = np.random.default_rng(1).uniform(0.1, 0.9, 6)
        with enable_x64(True):
            x = jnp.asarray(x)
            for f in [
                lambda v, t: ref.soft_max(v, t), lambda v, t: ref.soft_min(v, t),
                lambda v, t: ref.soft_and2(v[0], v[1], t),
                lambda v, t: ref.k3_quant("exactly(2)", "p", {"p": v}, t, 0.5),
                lambda v, t: ref.soft_gate(0.0, 0.0, v[0], v[1], t, v[2], v[3], v[4])["show"],
                lambda v, t: ref.context_mix(v, v[::-1], v**2, t)["for"],
            ]:
                check_grads(f, (x, 0.2), order=1, modes=["rev"], atol=1e-6, rtol=1e-6)


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax and swipl required")
class TestPublicFunctions(unittest.TestCase):
    def test_formulas_match_the_whole_circuit(self):
        rng = np.random.default_rng(4601)
        for d in _lines("quant"):
            circuit = d["circuit"]
            reals, bits = _batch(rng, d, 5)
            outs, op, _ = jax.vmap(lambda a: rc.trace(circuit, a, jnp))({**reals, **bits})
            self.assertTrue(np.all(op == -1))
            body = rl.parse_term(d["body"])

            # One call per batch row: the body is elementwise, so a batch of
            # temperatures would need a member axis there and none in the
            # quantifier.
            def call(r, mask, d=d, body=body):
                t_c = r.get("tau_c")
                if d["encoding"] == "k3":
                    atoms = {a: r[f"x_{a}"] for a in rl.body_atoms(body)}
                    return {"y": rl.k3_quant(d["quant"], body, atoms, r["tau"], t_c, mask)}
                atoms = {a: (r[f"for_{a}"], r[f"against_{a}"]) for a in rl.body_atoms(body)}
                return dict(zip("tf", rl.belnap_quant(d["quant"], body, atoms, r["tau"], t_c, mask)))

            got = jax.vmap(call)(reals, bits["m"])
            for o in circuit["outputs"]:
                np.testing.assert_allclose(got[o["name"]], outs[o["name"]][0], rtol=0,
                                           atol=2 * o["abs"], err_msg=_label(d))


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class TestErrorsAndBatches(unittest.TestCase):
    def test_a_failure_is_nan_in_its_own_batch_element(self):
        nan = float("nan")
        got = np.asarray(rl.soft_max(jnp.asarray([[0.2, 0.4], [0.2, nan], [0.1, 0.9]]), 0.1))
        np.testing.assert_array_equal(np.isnan(got), [False, True, False])
        got = np.asarray(rl.soft_or2(0.5, 0.5, jnp.asarray([0.1, 0.0])))
        np.testing.assert_array_equal(np.isnan(got), [False, True])
        _, op, cause = rl.run_rule("soft_or", a=0.5, b=0.5, tau=jnp.asarray([0.1, 0.0]))
        self.assertEqual(int(op[0]), -1)
        self.assertEqual(rc.CAUSES[int(cause[1])], "domain")

    def test_a_failure_changes_nothing_else(self):
        rng = np.random.default_rng(4602)
        x = rng.random((3, 5)).astype(np.float32)
        bad = x.copy()
        bad[1, 2] = np.inf

        def run(v):
            q = rl.k3_quant("at_least(2)", ("or", "p", ("not", "p")), {"p": v}, 0.1, 0.5)
            m = rl.context_mix(v, v, 1 - v, 0.3)["for"]
            # Test for failure, never skip it: here the failed row is left out.
            y = q + m
            return jnp.sum(jnp.where(jnp.isnan(y), 0.0, y)), y

        step = jax.jit(jax.value_and_grad(run, has_aux=True))
        (_, good_y), good_g = step(x)
        (_, bad_y), bad_g = step(bad)
        np.testing.assert_array_equal(np.isnan(bad_y), [False, True, False])
        for row in (0, 2):
            self.assertEqual(float(good_y[row]), float(bad_y[row]))
            np.testing.assert_array_equal(good_g[row], bad_g[row])

    def test_status_under_jit(self):
        @jax.jit
        def step(x, tau):
            out, op, cause = rl.run_rule("soft_max", x=x, m=jnp.ones(3, bool), tau=tau, empty=0.0)
            return out["y"], op, cause

        x = jnp.asarray([[0.1, 0.2, 0.3], [0.1, np.nan, 0.3], [0.5, 0.5, 0.5]])
        y, op, cause = step(x, jnp.asarray([0.1, 0.1, 0.0]))
        self.assertEqual([rc.CAUSES.get(int(c)) for c in cause], [None, "non_finite", "domain"])
        np.testing.assert_array_equal(op < 0, [True, False, False])
        np.testing.assert_array_equal(y[1:], [0.0, 0.0])

    @unittest.skipUnless(HAVE_FIXTURES, "swipl required")
    def test_status_of_a_whole_formula(self):
        d = next(d for d in _lines("quant") if (d["encoding"], d["quant"]) == ("k3", "most"))
        x = jnp.asarray([[1.0, 1.0, 0.0], [1.0, np.nan, 0.0]])
        out, op, cause = rl.run_circuit(d["circuit"], x_p=x, m=jnp.ones(3, bool), tau=0.1, tau_c=0.25)
        self.assertEqual((int(op[0]), rc.CAUSES[int(cause[1])]), (-1, "non_finite"))
        self.assertAlmostEqual(float(out["y"][0]), float(ref.k3_quant("most", "p", {"p": x[0]}, 0.1, 0.25)),
                               places=5)

    def test_bits_must_be_boolean_in_the_checked_api(self):
        x = jnp.asarray([0.1, 0.9])
        for m in ([1.0, np.nan], [1, 2], [1, 0]):
            with self.assertRaisesRegex(TypeError, "Boolean"):
                rl.run_rule("soft_max", x=x, m=jnp.asarray(m), tau=0.1, empty=0.0)
            with self.assertRaisesRegex(TypeError, "Boolean"):
                rc.trace(rl._rules()["soft_max"], {"x": x, "m": jnp.asarray(m), "tau": 0.1,
                                                   "empty": 0.0}, jnp)
        # The convenience functions coerce as relaxed_logic does.
        for f in (rl.soft_max, ref.soft_max):
            self.assertAlmostEqual(float(f(x, 0.1, mask=jnp.asarray([0, 2]))), 0.9, places=6)

    def test_scores_that_are_not_read_may_be_nan(self):
        nan = float("nan")
        g = rl.soft_gate(nan, nan, 0.7, 0.0, 0.05, presence=False)
        self.assertAlmostEqual(float(g["for"]), 0.7, places=6)
        g = rl.soft_gate(1.0, 0.0, nan, nan, 0.05, presence=True)
        self.assertEqual(float(g["for"]), 1.0)
        # A NaN hard score can't pass as "no hard evidence".
        g = rl.soft_gate(nan, 0.0, 0.7, 0.0, 0.05)
        self.assertTrue(np.isnan(float(g["for"])) and np.isnan(float(g["p"])))

    def test_shapes(self):
        z = jnp.zeros((3, 2, 4))
        g = rl.soft_gate(z, z[:1], 1.0, z[..., :1], 0.05, w_for=jnp.ones(4))
        self.assertEqual(g["show"].shape, (3, 2, 4))
        m = rl.context_mix(z, jnp.ones((2, 1)), jnp.zeros(4))
        self.assertEqual((m["for"].shape, m["pi"].shape), ((3, 2), (3, 2, 4)))
        self.assertEqual(rl.soft_max(jnp.zeros((0, 4)), 0.1).shape, (0,))
        self.assertEqual(rl.soft_max(jnp.zeros((3, 0)), 0.1, empty=0.25).tolist(), [0.25] * 3)

    def test_results_are_float32_in_x64_mode(self):
        with enable_x64(True):
            got = rl.soft_max(jnp.asarray([0.1, 0.9]), 0.1)
        self.assertEqual(got.dtype, jnp.float32)


if __name__ == "__main__":
    unittest.main()

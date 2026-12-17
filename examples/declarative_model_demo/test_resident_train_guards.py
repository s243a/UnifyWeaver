#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""What the resident training loop must refuse (resident_train.py).

test_resident_train.py shows that good runs are right. This file shows
that three kinds of bad run cannot pass for good ones:

  Tables     the trainer uses the tables the export names, bound to the
             right experts and queries, and refuses malformed ones;
  NonFinite  a NaN or infinity in the loss, gradient, parameters or
             held-out KL stops the run at the step where it appeared;
  Weights    saved weights are checked before they are used, by the rules
             SWI's own loader applies.

Usage: test_resident_train_guards.py --device gpu|cpu
"""

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_resident_train as base  # sets the JAX memory option first
import bench_resident_train as bench
import jax
import numpy as np
import resident_train as rt

DEVICE = None
SEED, HELDOUT = base.SEED, base.HELDOUT


class Quiet(base.Report):
    def add(self, name, ok, **detail):
        self.checks.append({"check": name, "ok": bool(ok), **detail})


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="dm_guards_")
        cls.work = Path(cls.tmp.name)
        cls.good = cls.work / "good"
        base.swipl("loop_export", "base", SEED, HELDOUT, cls.good)
        cls.json = json.loads((cls.good / "loop_data.json").read_text())
        cls.model = rt.load_model(cls.good)
        cls.names = base.param_names(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def data(self, change=None, model=None):
        """A copy of the good export with its JSON or generated code changed."""
        d = Path(tempfile.mkdtemp(dir=self.work))
        shutil.copy(self.good / "model_jax.py", d)
        x = copy.deepcopy(self.json)
        if change:
            change(x)
        (d / "loop_data.json").write_text(json.dumps(x))
        for old, new in model or ():
            text = (d / "model_jax.py").read_text()
            self.assertEqual(text.count(old), 1, old)
            (d / "model_jax.py").write_text(text.replace(old, new))
        return d

    def train(self, d, steps=50, report_every=50, **kw):
        return rt.train(d, DEVICE, steps, SEED, report_every=report_every, **kw)

    def cli(self, *args):
        env = dict(os.environ)
        env.pop("JAX_PLATFORMS", None)
        if DEVICE == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
        return subprocess.run([sys.executable, str(base.TRAIN), *map(str, args)],
                              capture_output=True, text=True, env=env)


class Tables(Case):
    def npz(self, d):
        """Move d's inline tables to a declared .npz; return its path."""
        x = json.loads((d / "loop_data.json").read_text())
        arrays = {}
        for pre in ("", "heldout_"):
            for k in ("candidates", "true_folder"):
                arrays[pre + k] = np.array(x[pre + k])
                x[pre + k] = []
            for f, v in x[pre + "features"].items():
                arrays[pre + "feat_" + f] = np.array(v)
            x[pre + "features"] = {}
        np.savez(d / "loop_tables.npz", **arrays)
        x["tables_npz"] = {"file": "loop_tables.npz",
                           "sha256": rt.file_sha256(d / "loop_tables.npz")}
        (d / "loop_data.json").write_text(json.dumps(x))
        return d / "loop_tables.npz"

    def swi_agrees(self, result):
        rep = Quiet()
        base.replay(None, "base", result, self.names, rep, "replay")
        return rep.checks[0]["ok"]

    def test_each_expert_is_bound_to_its_own_weight(self):
        # With the other weight at zero the logits are one expert's table.
        seen = []
        for wt, wc in ((1.0, 0.0), (0.0, 1.0), (0.3, 2.0)):
            f = self.work / "one.pl"
            f.write_text(f"fitted(w_title, {wt}, run(r)).\n"
                         f"fitted(w_content, {wc}, run(r)).\n")
            out = self.work / "one.json"
            base.swipl("loop_evaluate", "base", SEED, HELDOUT, "r", f, out)
            swi = json.loads(out.read_text())
            got = rt.infer(self.good, DEVICE, {"w_title": wt, "w_content": wc})
            for mine, theirs in (("train", "student_logits"),
                                 ("heldout", "heldout_student_logits")):
                np.testing.assert_allclose(got[mine], swi[theirs], rtol=0, atol=1e-12)
            seen.append(got["train"])
        self.assertGreater(np.abs(np.subtract(seen[0], seen[1])).max(), 0.01)

    def test_swi_replay_notices_a_wrong_table(self):
        # Well-formed but wrong: no shape check can see these, the oracle must.
        def swap(x):
            f = x["features"]
            f["log_title"], f["log_content"] = f["log_content"], f["log_title"]

        def shift(x):
            x["true_folder"] = x["true_folder"][1:] + x["true_folder"][:1]

        def wrong_rows(x):
            x["features"]["log_title"] = x["features"]["log_title"][::-1]

        def reorder(x):
            x["candidates"] = [c[::-1] for c in x["candidates"]]

        self.assertTrue(self.swi_agrees(self.train(self.good, trace=True)))
        for change in (swap, shift, wrong_rows, reorder):
            with self.subTest(change.__name__):
                self.assertFalse(self.swi_agrees(
                    self.train(self.data(change), trace=True)))

    def test_undeclared_npz_is_not_read(self):
        want = self.train(self.good)
        d = self.data()
        donor = self.npz(self.data(lambda x: x["true_folder"].reverse()))
        shutil.copy(donor, d / "loop_tables.npz")
        got = self.train(d)
        self.assertEqual(got["params"], want["params"])
        self.assertEqual(got["record"]["tables_sha256"], want["record"]["tables_sha256"])

    def test_declared_npz_is_the_same_run_and_must_match_its_hash(self):
        want = self.train(self.good)
        d = self.data()
        npz = self.npz(d)
        got = self.train(d)
        self.assertEqual(got["params"], want["params"])
        self.assertEqual(got["record"]["tables_sha256"], want["record"]["tables_sha256"])
        shutil.copy(self.npz(self.data(lambda x: x["true_folder"].reverse())), npz)
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            self.train(d)
        npz.unlink()
        with self.assertRaises(FileNotFoundError):
            self.train(d)

    def test_record_digest_follows_every_table(self):
        def digest(change=None, dtype=np.float64):
            return rt.load_tables(self.data(change), self.model, dtype)[0]["tables_sha256"]

        def bump(pre, f):
            def change(x):
                x[pre + "features"][f][0][0] -= 1e-9
            return change

        good = digest()
        self.assertEqual(good, digest(dtype=np.float32))
        seen = {good}
        for change in (bump("", "log_title"), bump("", "log_content"),
                       bump("heldout_", "log_title"),
                       lambda x: x["true_folder"].reverse(),
                       lambda x: x["candidates"][0].reverse(),
                       lambda x: x["train_queries"].reverse(),
                       lambda x: x["parents"].__setitem__(-1, 1 if x["parents"][-1] != 1 else 2)):
            seen.add(digest(change))
        self.assertEqual(len(seen), 8)

    def test_malformed_tables_are_refused(self):
        def features(pre="", f="log_title"):
            return lambda x: x[pre + "features"][f]

        def put(get, i, j, v):
            return lambda x: get(x)[i].__setitem__(j, v)

        def cands(x):
            return x["candidates"]

        n = len(self.json["parents"])
        cases = {
            "transposed expert": (lambda x: x["features"].update(
                log_title=np.array(x["features"]["log_title"]).T.tolist()), "shape"),
            "missing expert": (lambda x: x["features"].pop("log_content"), "features"),
            "extra expert": (lambda x: x["features"].update(
                other=x["features"]["log_title"]), "features"),
            "expert row short": (lambda x: x["features"]["log_title"].pop(), "shape"),
            "NaN expert": (put(features(), 0, 0, float("nan")), "non-finite"),
            "infinite held-out expert": (
                put(features("heldout_"), 0, 0, float("inf")), "non-finite"),
            "fractional ID": (put(cands, 0, 0, 1.5), "integer"),
            "boolean IDs": (lambda x: x.update(
                true_folder=[True] * len(x["true_folder"])), "integer"),
            "ID 0": (put(cands, 0, 0, 0), "outside"),
            "ID past the forest": (put(cands, 0, 0, n + 1), "outside"),
            "duplicate candidate": (put(cands, 0, 0, 2), "twice"),
            "true folder missing": (lambda x: x["true_folder"].pop(), "shape"),
            "K differs": (lambda x: x.update(k=x["k"] - 1), "shape"),
            "repeated query": (lambda x: x["train_queries"].__setitem__(1, "q1"), "twice"),
            "query in both splits": (
                lambda x: x["heldout_queries"].__setitem__(0, "q1"), "both"),
            "other spec": (lambda x: x.update(spec_hash="0" * 40), "different specs"),
        }
        for name, (change, message) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    rt.load_tables(self.data(change), self.model, np.float64)
        # Finite in float64, infinite once cast to the run's dtype.
        d = self.data(put(features(), 0, 0, -1e300))
        rt.load_tables(d, self.model, np.float64)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            rt.load_tables(d, self.model, np.float32)

    def test_numpy_tables_are_sampled_against_swi(self):
        out = self.work / "bench"
        info = bench.build_fixture(out, 60, 4, 6, 32, 8, 8, SEED)
        self.assertEqual(info["swi_spot_check"]["samples"], 500)
        rt.load_tables(out, rt.load_model(out), np.float64)
        rng = np.random.default_rng(0)
        parents = json.loads((out / "loop_data.json").read_text())["parents"]
        emb = rng.normal(size=(40, 8))
        views = {f: rng.normal(size=(60, 8)) for f in ("log_title", "log_content")}
        tables = {f: bench.log_scores(emb, v) for f, v in views.items()}
        true = rng.integers(1, 61, 40)
        bench.spot_check(out, parents, emb, views, tables, true, SEED)
        swapped = {"log_title": tables["log_content"], "log_content": tables["log_title"]}
        shifted = {f: np.roll(t, 1, axis=0) for f, t in tables.items()}
        for name, bad in (("swapped", swapped), ("shifted", shifted)):
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, "disagree"):
                bench.spot_check(out, parents, emb, views, bad, true, SEED)


LR = "LEARNING_RATE = 0.1"
# Zero at the starting value 1.0, with an infinite gradient there. SGD
# gives 1 - inf and the clamp turns that into a finite 0.0.
HIDDEN = [("    penalty = 0.0\n",
           '    penalty = jnp.sqrt(jnp.maximum(params["w_title"] - 1.0, 0.0))\n')]
NAN_LOSS = [("    penalty = 0.0\n",
             '    penalty = jax.lax.stop_gradient(jnp.where(params["w_title"] > 1.2, '
             'jnp.nan, 0.0))\n')]


class NonFinite(Case):
    def fails(self, d, message, **kw):
        with self.assertRaisesRegex(FloatingPointError, message) as caught:
            self.train(d, **kw)
        return str(caught.exception)

    def test_overflowing_run_does_not_end_as_zero_weights(self):
        # The reviewed version returned both weights as 0.0 here.
        self.fails(self.data(model=[(LR, "LEARNING_RATE = 1e200")]),
                   r"step 1 \(0-based\): non-finite loss")

    def test_infinite_gradient_hidden_by_the_clamp(self):
        for dtype in ("float64", "float32"):
            with self.subTest(dtype):
                said = self.fails(self.data(model=HIDDEN), "step 0 .*non-finite gradient",
                                  steps=1, report_every=1, dtype=dtype)
                self.assertNotIn("loss", said)

    def test_update_overflow_hidden_by_the_clamp(self):
        # Finite gradient, finite learning rate, infinite product: the raw
        # update is -inf and the clamp turns it into a valid-looking 0.0.
        # The added term gives w_title a gradient of about 100.
        steep = ("    penalty = 0.0\n", '    penalty = 1e4 * params["w_title"]\n')
        for dtype, rate in (("float64", 1e307), ("float32", 1e37)):
            with self.subTest(dtype):
                d = self.data(model=[steep, (LR, f"LEARNING_RATE = {rate}")])
                model = rt.load_model(d)
                # The premise: every input is finite, and so is the result.
                _, tree, train, _ = rt.load_tables(d, model, np.dtype(dtype))
                true = np.broadcast_to(train["true"][:, None], train["candidates"].shape)
                dist, _ = jax.jit(rt.tree_distance)(
                    tree["paths"], tree["depths"], train["candidates"], true)
                params = model.init_params(np.dtype(dtype))
                loss, grads = jax.value_and_grad(lambda p: model.loss(
                    p, model.student_logits(p, **rt.features(model, train)),
                    -dist.astype(dtype)))(params)
                self.assertTrue(np.isfinite(np.dtype(dtype).type(rate)))
                self.assertTrue(np.isfinite([loss, *grads.values()]).all())
                self.assertEqual(float(model.sgd_update(params, grads)["w_title"]), 0.0)
                said = self.fails(d, r"step 0 \(0-based\): non-finite update$",
                                  steps=1, report_every=1, dtype=dtype)
                self.assertNotIn("gradient", said)

    def test_parameter_overflow_on_the_last_step(self):
        # Finite loss and gradient; only the update overflows, and no later
        # step exists to notice it.
        said = self.fails(self.data(model=[(LR, "LEARNING_RATE = 1e40")]),
                          "step 0 .*non-finite update", steps=1,
                          report_every=1, dtype="float32")
        self.assertNotIn("loss", said)
        self.assertNotIn("gradient", said)

    def test_first_bad_step_does_not_depend_on_report_every(self):
        # A NaN loss with a finite gradient: parameters stay finite, so the
        # loss test alone must catch it, in the middle of a chunk.
        good = self.train(self.good, report_every=1, trace=True)
        first = int(np.argmax(good["trace"]["params_before"]["w_title"] > 1.1))
        self.assertGreater(first, 0)
        bad = [(a, b.replace("1.2", "1.1")) for a, b in NAN_LOSS]
        d = self.data(model=bad)
        said = {self.fails(d, rf"step {first} \(0-based\): non-finite loss$",
                           report_every=k) for k in (1, 25, 50)}
        self.assertEqual(len(said), 1)

    def test_nan_held_out_kl(self):
        # NaN only for the held-out table, which has 5 rows here, not B = 8.
        d = self.work / "held5"
        base.swipl("loop_export", "base", SEED, 5, d)
        p = d / "model_jax.py"
        text = p.read_text()
        old = "    return (jnp.exp(log_pt) * (log_pt - log_ps)).sum(axis=-1)\n"
        self.assertEqual(text.count(old), 1)
        p.write_text(text.replace(old, old.rstrip("\n")
                                  + " * (1.0 if student.shape[0] == BATCH_SIZE else jnp.nan)\n"))
        self.train(d)                              # training itself is fine
        self.fails(d, "non-finite held-out KL at step 50", eval_at=[50])

    def test_bad_folder_id_bit(self):
        # Host validation keeps these out, so set the flag on the device.
        dev = rt.select_device(DEVICE)
        _, tree, train, _ = rt.load_tables(self.good, self.model, np.float64)
        train["candidates"][:, 0] = 0
        with jax.default_device(dev):
            state, tree, train = jax.device_put(
                (rt.initial_state(self.model, SEED, np.float64), tree, train), dev)
            state, _ = rt.make_chunk(self.model, 16, 4, False)(state, tree, train)
        self.assertEqual(rt.describe_errors(int(state[3])), "bad folder ID")
        self.assertEqual(int(state[4]), 0)

    def test_failed_run_writes_nothing(self):
        d = self.data(model=[(LR, "LEARNING_RATE = 1e200")])
        args = ("--device", DEVICE, "--steps", 50, "--seed", SEED,
                "--report-every", 50)
        out, summary = self.work / "cli_out", self.work / "cli.json"
        proc = self.cli("train", "--data", d, *args, "--out", out, "--json", summary)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("non-finite loss", proc.stderr)
        self.assertFalse(out.exists() or summary.exists())
        proc = self.cli("train", "--data", self.good, *args, "--out", out, "--json", summary)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((out / "fitted.pl").exists() and summary.exists())


class Weights(Case):
    GOOD = "fitted(w_title, 1.5, run(r)).\nfitted(w_content, 0.25, run(r)).\n"

    def file(self, text):
        f = self.work / "weights.pl"
        f.write_text(text)
        return f

    def swi_accepts(self, f):
        proc = subprocess.run(
            ["swipl", str(base.MAIN), "loop_evaluate", "base", str(SEED), str(HELDOUT),
             "r", str(f), str(self.work / "w.json")], capture_output=True, text=True)
        return proc.returncode == 0

    def test_bad_weights_are_refused_here_and_by_swi(self):
        other = "fitted(w_content, 0.25, run(r)).\n"
        cases = {
            "missing": other,
            "two values": self.GOOD + "fitted(w_title, 1.5, run(r)).\n",
            "negative": "fitted(w_title, -0.5, run(r)).\n" + other,
            "nan": "fitted(w_title, nan, run(r)).\n" + other,
            "inf": "fitted(w_title, inf, run(r)).\n" + other,
            "SWI infinity": "fitted(w_title, 1.0Inf, run(r)).\n" + other,
            "SWI NaN": "fitted(w_title, 1.5NaN, run(r)).\n" + other,
            "not a number": "fitted(w_title, heavy, run(r)).\n" + other,
            "another run only": self.GOOD.replace("run(r)", "run(s)"),
            "a rule": self.GOOD + "fitted(w_title, 1.0, run(r)) :- true.\n",
            "empty file": "",
        }
        for name, text in cases.items():
            with self.subTest(name):
                f = self.file(text)
                with self.assertRaises(ValueError):
                    rt.read_fitted(f, "r", self.model)
                self.assertFalse(self.swi_accepts(f))

    def test_good_weights_are_read_here_and_by_swi(self):
        cases = {self.GOOD: (1.5, 0.25),
                 "fitted(w_title, 0.0, run(r)).\nfitted(w_content, 2, run(r)).\n": (0.0, 2.0),
                 "fitted(w_title, 1.0e-7, run(r)).\nfitted(w_content, 9.0, run(s)).\n"
                 "fitted(w_content, 3.0, run(r)).\n": (1e-7, 3.0)}
        for text, (title, content) in cases.items():
            with self.subTest(text):
                f = self.file(text)
                self.assertEqual(rt.read_fitted(f, "r", self.model),
                                 {"w_title": title, "w_content": content})
                self.assertTrue(self.swi_accepts(f))

    def test_undeclared_parameter(self):
        with self.assertRaisesRegex(ValueError, "expected values"):
            rt.read_fitted(self.file(self.GOOD + "fitted(w_other, 1.0, run(r)).\n"),
                           "r", self.model)

    def test_infer_checks_values_given_directly(self):
        ok = {"w_title": 1.0, "w_content": 1.0}
        for bad in ({"w_title": float("nan")}, {"w_title": float("inf")},
                    {"w_title": -1.0}):
            with self.subTest(bad), self.assertRaises(ValueError):
                rt.infer(self.good, DEVICE, {**ok, **bad})
        big = {**ok, "w_title": 1e300}             # finite only in float64
        rt.infer(self.good, DEVICE, big)
        with self.assertRaisesRegex(ValueError, "not finite in float32"):
            rt.infer(self.good, DEVICE, big, dtype="float32")

    def test_write_run_refuses_before_touching_the_files(self):
        result = self.train(self.good)
        out = self.work / "keep"
        rt.write_run(result, out, "r")
        before = {f.name: f.read_bytes() for f in out.iterdir()}
        for bad in (float("nan"), float("inf"), -1.0):
            with self.subTest(bad), self.assertRaises(ValueError):
                rt.write_run({**result, "params": {**result["params"], "w_title": bad}},
                             out, "r")
        for run in ("Run", "7", "a b", "r)", ""):  # not a plain Prolog atom
            with self.subTest(run), self.assertRaisesRegex(ValueError, "run name"):
                rt.write_run(result, out, run)
        self.assertEqual({f.name: f.read_bytes() for f in out.iterdir()}, before)

    def test_saved_run_must_match_its_record(self):
        result = self.train(self.good)

        def saved():
            out = Path(tempfile.mkdtemp(dir=self.work))
            rt.write_run(result, out, "r")
            return out / "fitted.pl"

        self.assertEqual(rt.load_run(saved(), "r", self.model), result["params"])
        f = saved()
        f.write_text(self.GOOD)                    # valid values, other weights
        with self.assertRaisesRegex(ValueError, "changed since"):
            rt.load_run(f, "r", self.model)
        with self.assertRaisesRegex(ValueError, "not run"):
            rt.load_run(saved(), "s", self.model)
        f = saved()
        f.with_name("run_record.json").unlink()
        with self.assertRaisesRegex(ValueError, "no run_record"):
            rt.load_run(f, "r", self.model)
        other = self.work / "tau"
        base.swipl("loop_export", "tau_half", SEED, HELDOUT, other)
        with self.assertRaisesRegex(ValueError, "different spec"):
            rt.load_run(saved(), "r", rt.load_model(other))

    def test_infer_command_uses_the_checked_path(self):
        result = self.train(self.good)
        out = self.work / "cli_run"
        rt.write_run(result, out, "r")
        args = ("infer", "--data", self.good, "--device", DEVICE, "--fitted",
                out / "fitted.pl", "--run", "r", "--json", out / "logits.json")
        proc = self.cli(*args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads((out / "logits.json").read_text()),
                         rt.infer(self.good, DEVICE, result["params"]))
        (out / "logits.json").unlink()
        (out / "fitted.pl").write_text(self.GOOD)
        proc = self.cli(*args)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("changed since", proc.stderr)
        self.assertFalse((out / "logits.json").exists())


if __name__ == "__main__":
    if "--device" not in sys.argv[:-1]:
        sys.exit("usage: test_resident_train_guards.py --device gpu|cpu")
    at = sys.argv.index("--device")
    DEVICE = sys.argv[at + 1]
    del sys.argv[at:at + 2]
    rt.select_device(DEVICE)
    unittest.main()

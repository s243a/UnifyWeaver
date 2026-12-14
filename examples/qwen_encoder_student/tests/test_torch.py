# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests with tiny random models (no downloads): contract, health check,
quantization, runner, LoRA gradient order, run record."""

import unittest

import numpy as np

from tests.conftest_helpers import BERT, HAVE_TORCH, QWEN, TORCH_SKIP, run_cfg

if HAVE_TORCH:
    import torch
    from qes import contract as C
    from qes import data, harness, lora_checks, quantize, record, reference
    from qes.common import StickyError, StickyErrorFlag
    from qes.health import fp16_health
    from qes.runner import FrozenQueries, Runner, teacher_table
    from qes.sampler import make_export


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        cls.enc = harness.build_encoder("qwen", QWEN, cls.fx, "fp32", "cpu")

    def batch(self, contract, texts):
        tok = C.tokenize(contract, self.enc.tokenizer, texts, "query")
        return tok, C.batch_tensors(contract, tok, np.arange(len(texts)), "cpu")

    def test_last_layer_with_final_norm_is_last_hidden_state(self):
        ct = self.enc.contract
        tok, (ids, mask, pos) = self.batch(ct, self.fx.query_texts[:5])
        with torch.no_grad():
            p, _ = C.forward_pooled(ct, self.enc.model, ids, mask, pos)
            full = self.enc.model(input_ids=ids, attention_mask=mask).last_hidden_state
        last = mask.sum(1) - 1
        self.assertEqual(float((p - full[torch.arange(5), last]).abs().max()), 0.0)

    def test_hooked_layer_is_pre_norm_block_output(self):
        ct = self.enc.contract.replace(layer=2, final_norm=False, pooling="mean")
        tok, (ids, mask, pos) = self.batch(ct, self.fx.query_texts[:4])
        with torch.no_grad():
            p, cap = C.forward_pooled(ct, self.enc.model, ids, mask, pos)
            hs = self.enc.model(input_ids=ids, attention_mask=mask,
                                output_hidden_states=True).hidden_states  # test only
        m = mask[..., None].float()
        ref = (hs[2] * m).sum(1) / m.sum(1)
        self.assertLess(float((p - ref).abs().max()), 1e-6)
        self.assertEqual(len(cap.handles), 0, "hooks are removed after the forward")

    def test_only_chosen_layer_is_hooked(self):
        cap = C.LayerCapture(self.enc.model, 2)
        self.assertEqual(len(cap.handles), 1)
        cap.close()

    def test_left_and_right_padding_agree(self):
        right = self.enc.contract
        left = right.replace(padding="left")
        vr = self._pooled(right)
        vl = self._pooled(left)
        np.testing.assert_allclose(vl, vr, atol=1e-5)

    def _pooled(self, ct):
        tok = C.tokenize(ct, self.enc.tokenizer, self.fx.query_texts, "query")
        rows = np.arange(len(tok.ids))
        ids, mask, pos = C.batch_tensors(ct, tok, rows, "cpu")
        with torch.no_grad():
            return C.forward_pooled(ct, self.enc.model, ids, mask, pos)[0].numpy()

    def test_last_token_at_unequal_lengths_equals_single_text(self):
        for padding in ("right", "left"):
            ct = self.enc.contract.replace(padding=padding)
            texts = [self.fx.query_texts[0], self.fx.query_texts[0] + " extra words here and more"]
            tok, (ids, mask, pos) = self.batch(ct, texts)
            self.assertNotEqual(tok.lengths[0], tok.lengths[1])
            with torch.no_grad():
                both = C.forward_pooled(ct, self.enc.model, ids, mask, pos)[0]
                for i, t in enumerate(texts):
                    _, (i1, m1, p1) = self.batch(ct, [t])
                    one = C.forward_pooled(ct, self.enc.model, i1, m1, p1)[0][0]
                    self.assertLess(float((both[i] - one).abs().max()), 1e-5, (padding, i))

    def test_empty_text_without_eos_is_rejected(self):
        with self.assertRaises(ValueError):
            C.tokenize(self.enc.contract.replace(eos="none"), self.enc.tokenizer, [""], "query")

    def test_middle_layer_stops_the_forward(self):
        ct = self.enc.contract.replace(layer=1, final_norm=False)
        seen = []
        h = self.enc.model.layers[2].register_forward_hook(lambda *a: seen.append(1))
        try:
            tok, (ids, mask, pos) = self.batch(ct, self.fx.query_texts[:2])
            with torch.no_grad():
                C.forward_pooled(ct, self.enc.model, ids, mask, pos)
        finally:
            h.remove()
        self.assertEqual(seen, [], "blocks above the pooled layer must not run")

    def test_mean_pooling_ignores_padding(self):
        ct = self.enc.contract.replace(pooling="mean")
        texts = [self.fx.query_texts[0], self.fx.query_texts[0] + " extra words here"]
        tok, (ids, mask, pos) = self.batch(ct, texts)
        tok1, (ids1, mask1, pos1) = self.batch(ct, texts[:1])
        with torch.no_grad():
            two = C.forward_pooled(ct, self.enc.model, ids, mask, pos)[0][0]
            one = C.forward_pooled(ct, self.enc.model, ids1, mask1, pos1)[0][0]
        self.assertLess(float((two - one).abs().max()), 1e-5)

    def test_position_weighted_toy(self):
        # dot's check: states 2, 4, 8 plus one masked pad -> (1*2 + 2*4 + 3*8) / 6 = 17/3
        for pad in ("right", "left"):
            ct = self.enc.contract.replace(pooling="position_weighted", padding=pad)
            vals = [2.0, 4.0, 8.0, 99.0] if pad == "right" else [99.0, 2.0, 4.0, 8.0]
            mask = [1, 1, 1, 0] if pad == "right" else [0, 1, 1, 1]
            h = torch.tensor(vals).reshape(1, 4, 1)
            got = C.pool(ct, h, torch.tensor([mask]))
            self.assertAlmostEqual(float(got[0, 0]), 17.0 / 3.0, places=6, msg=pad)

    def test_position_weighted_ignores_padding(self):
        ct = self.enc.contract.replace(pooling="position_weighted")
        texts = [self.fx.query_texts[0], self.fx.query_texts[0] + " extra words here"]
        tok, (ids, mask, pos) = self.batch(ct, texts)
        tok1, (ids1, mask1, pos1) = self.batch(ct, texts[:1])
        with torch.no_grad():
            two = C.forward_pooled(ct, self.enc.model, ids, mask, pos)[0][0]
            one = C.forward_pooled(ct, self.enc.model, ids1, mask1, pos1)[0][0]
        self.assertLess(float((two - one).abs().max()), 1e-5)

    def test_eos_and_truncation(self):
        ct = self.enc.contract.replace(max_tokens=4)
        tok = C.tokenize(ct, self.enc.tokenizer, self.fx.query_texts, "query")
        eos = self.enc.tokenizer.eos_token_id
        self.assertTrue((tok.lengths <= 4).all())
        for row, n in zip(tok.ids, tok.lengths):
            self.assertEqual(row[n - 1], eos)
        self.assertGreater(tok.truncation_fraction, 0.0)
        none = C.tokenize(ct.replace(eos="none", max_tokens=64), self.enc.tokenizer, ["ka lo"], "query")
        self.assertNotEqual(none.ids[0, none.lengths[0] - 1], eos)

    def test_centering_and_contract_hash(self):
        e = self.enc
        tab = e.table(self.fx.query_ids, self.fx.query_texts, "query", self.fx.dataset_ref())
        np.testing.assert_allclose(np.linalg.norm(tab.vectors, axis=1), 1.0, atol=1e-5)
        h = e.contract_hash()
        saved = e.centers["query"].copy()
        e.centers["query"] = saved + 1.0
        self.assertNotEqual(h, e.contract_hash(), "the centering vector is part of the contract")
        e.centers["query"] = saved
        self.assertEqual(tab.manifest["dataset_visibility"], "synthetic")
        self.assertEqual(tab.manifest["quantization"], {"type": "none"})

    def test_centering_uses_training_texts_only(self):
        import copy
        fx = copy.deepcopy(self.fx)
        before = self.enc.centers["query"].copy()
        try:
            for split in ("heldout", "validation"):
                i = fx.rows(split)[0]
                fx.query_texts[i] = fx.query_texts[i] + " changed text"
            harness.fit_centering(self.enc, fx)
            np.testing.assert_array_equal(self.enc.centers["query"], before)
            i = fx.rows("train")[0]
            fx.query_texts[i] = fx.query_texts[i] + " changed training text"
            harness.fit_centering(self.enc, fx)
            self.assertFalse(np.array_equal(self.enc.centers["query"], before))
        finally:
            harness.fit_centering(self.enc, self.fx)

    def test_bert_has_no_final_norm(self):
        b = harness.build_encoder("minilm", BERT, self.fx, "fp32", "cpu")
        tok = b.tokens(["ka lo"], "query")
        b.contract = b.contract.replace(final_norm=True)
        with self.assertRaises(ValueError):
            b.pooled(tok)


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class HealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        cls.e16 = harness.build_encoder("qwen", QWEN, cls.fx, "fp16", "cpu")
        cls.e32 = harness.build_encoder("qwen", QWEN, cls.fx, "fp32", "cpu")

    def test_passes_and_records_absmax_per_layer(self):
        r = fp16_health(self.e16, self.e32, self.fx.query_texts[:8], cos_threshold=0.99)
        self.assertTrue(r["passed"], r)
        self.assertEqual(len(r["absmax_per_layer_fp16"]), 3)
        self.assertTrue(all(m > 0 for m in r["absmax_per_layer_fp16"]))

    def test_overflow_limit_fails(self):
        r = fp16_health(self.e16, self.e32, self.fx.query_texts[:4], headroom=1e-9)
        self.assertFalse(r["passed"])
        self.assertEqual(r["layers_over_limit"], [1, 2, 3])

    def test_non_finite_sets_sticky_flag(self):
        bad = harness.build_encoder("qwen", QWEN, self.fx, "fp16", "cpu")
        with torch.no_grad():
            bad.model.layers[1].mlp.down_proj.weight.fill_(float("inf"))
        flag = StickyErrorFlag()
        r = fp16_health(bad, self.e32, self.fx.query_texts[:4], flag=flag)
        self.assertFalse(r["passed"])
        self.assertIn(2, r["nonfinite_layers"])
        with self.assertRaises(StickyError):
            flag.check()


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class QuantizeTests(unittest.TestCase):
    def test_standin_matches_bitsandbytes_nf4_without_double_quant(self):
        try:
            import bitsandbytes.functional as F
        except Exception as exc:
            self.skipTest(f"bitsandbytes not importable: {exc}")
        torch.manual_seed(0)
        w = torch.randn(32, 96) * 0.02
        q, s = F.quantize_4bit(w, quant_type="nf4", blocksize=64, compress_statistics=False)
        self.assertEqual(float((F.dequantize_4bit(q, s) - quantize.fake_nf4(w, 64)).abs().max()), 0.0)

    def test_standin_is_labelled(self):
        m = quantize.quant_manifest({"type": "standin_nf4"})
        self.assertIn("NOT bitsandbytes", m["label"])
        self.assertFalse(m["double_quant"])

    def test_bnb_nf4_status_matches_what_loads(self):
        ok, why = quantize.bnb_nf4_available("cpu")
        if not ok:
            self.skipTest(why)
        fx = data.synthetic_fixture()
        e = harness.build_encoder("qwen", QWEN, fx, "fp32", "cpu",
                                  quantization={"type": "nf4", "compute_dtype": "fp32"})
        kinds = {type(m).__name__ for m in e.model.modules()}
        self.assertIn("Linear4bit", kinds)

    def test_nf4_reported_available_when_bitsandbytes_runs(self):
        """Independently of bnb_nf4_available: if a Linear4bit matmul runs here,
        the harness must report NF4 as available (not silently fall back)."""
        try:
            import bitsandbytes as bnb
            lin = bnb.nn.Linear4bit(64, 8, bias=False, compute_dtype=torch.float32, quant_type="nf4")
            lin.weight = bnb.nn.Params4bit(torch.randn(8, 64), requires_grad=False, quant_type="nf4")
            lin.to("cpu")(torch.randn(1, 64))
        except Exception as exc:
            self.skipTest(f"bitsandbytes NF4 does not run here: {exc}")
        self.assertTrue(quantize.bnb_nf4_available("cpu")[0])
        q, note = harness.resolve_quant("nf4", {}, "cpu", allow_standin=True)
        self.assertEqual(q["type"], "nf4")

    def test_forced_unavailable(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"QES_FORCE_NO_BNB": "1"}):
            self.assertFalse(quantize.bnb_nf4_available("cpu")[0])
            q, note = harness.resolve_quant("nf4", {}, "cpu", allow_standin=False)
            self.assertIsNone(q)
            q, note = harness.resolve_quant("nf4", {}, "cpu", allow_standin=True)
            self.assertEqual(q["type"], "standin_nf4")


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        enc = harness.build_encoder("qwen", QWEN, cls.fx, "fp32", "cpu")
        cls.enc, cls.tables = enc, harness.build_tables(cls.fx, enc)

    def runner(self, steps=12, report_every=4, eval_at=(0, 12), tables=None, tau=1.0):
        cfg = run_cfg(steps, report_every, eval_at, tau=tau)
        ex = make_export(self.fx, 7, 8, steps)
        t = tables or self.tables
        rc = harness.run_config(cfg)
        return Runner(self.fx, ex, {e: t[e].vectors for e in rc.experts},
                      FrozenQueries(t["query"].vectors, "cpu"), rc, "cpu"), ex

    def test_parity_with_minimal_reference(self):
        for tau in (1.0, 0.7):
            r, ex = self.runner(tau=tau)
            r.run()
            tt = teacher_table(self.fx)
            tr = self.fx.rows("train")
            feats = np.stack([reference.clip_log(reference.cosines(self.tables["query"].vectors[tr],
                                                                   self.tables[e].vectors, tt["cands"][tr]))
                              for e in ("title", "contents")], -1)
            L, P = reference.sgd_reference(feats, data.teacher_log_probs(tt["dist"][tr], tau),
                                           ex.rows, [1.0, 1.0], tau, 0.01, 0.1)
            np.testing.assert_allclose(r.losses, L, atol=1e-12)
            np.testing.assert_allclose(r.student.w.detach().numpy(), P[-1], atol=1e-12)

    def test_nonneg_clamp_at_the_boundary(self):
        """#4474 check 5: an expert that hurts is clamped to exactly 0 while its
        raw gradient there is still positive; the other weight stays > 0."""
        # Hand-built tables: title row f is e_f, a query is e_(true folder) plus
        # noise, and contents row f is -e_f (it points away from the truth).
        F = self.fx.n_folders
        rng = np.random.default_rng(0)
        q = np.eye(F)[np.array(self.fx.true_folder) - 1] + 0.3 * rng.normal(size=(len(self.fx.query_ids), F))
        T = type(self.tables["title"])
        t = {"query": T(q, dict(self.tables["query"].manifest)),
             "title": T(np.eye(F), dict(self.tables["title"].manifest)),
             "contents": T(-np.eye(F), dict(self.tables["contents"].manifest))}
        r, ex = self.runner(steps=60, report_every=4, eval_at=(), tables=t)
        r.run()
        w = r.student.w.detach()
        self.assertEqual(float(w[1]), 0.0)
        self.assertGreater(float(w[0]), 0.0)
        rows = r.split_rows["train"]
        logits = r.student.logits(r.q.vectors(rows, grad=False), r.tables, r.cands[rows])
        total, _ = __import__("qes.student", fromlist=["loss"]).loss(
            r.student, logits, r.teacher_logp[rows], r.cfg.tau, r.cfg.l2)
        g = torch.autograd.grad(total, r.student.w)[0]
        self.assertGreater(float(g[1]), 0.0, "raw gradient at the clamp still pushes below zero")

    def test_report_every_does_not_change_training(self):
        a, _ = self.runner(report_every=1, eval_at=())
        b, _ = self.runner(report_every=4, eval_at=(0, 4, 8, 12))
        a.run(), b.run()
        self.assertEqual(a.losses, b.losses)
        self.assertTrue(torch.equal(a.student.w, b.student.w))

    def test_schedule_must_divide(self):
        with self.assertRaises(ValueError):
            self.runner(steps=10, report_every=4, eval_at=())
        with self.assertRaises(ValueError):
            self.runner(steps=12, report_every=4, eval_at=(6,))

    def test_non_finite_sets_sticky_flag(self):
        t = dict(self.tables)
        bad = t["query"].vectors.copy()
        bad[:] = np.nan
        t["query"] = type(t["query"])(bad, t["query"].manifest)
        r, _ = self.runner(tables=t, eval_at=())
        with self.assertRaises(StickyError):
            r.run()

    def test_evaluation_is_per_split_without_l2_and_changes_nothing(self):
        r, _ = self.runner()
        r.run()
        w = r.student.w.detach().clone()
        tau = r.cfg.tau
        for split in ("validation", "heldout"):
            ev = r.evaluate(split, batch=4)            # chunked
            self.assertTrue(torch.equal(w, r.student.w))
            rows = self.fx.rows(split)
            np.testing.assert_array_equal(r.eval_rows[split], rows)
            # direct computation, NumPy, from the tables and the integer distances
            wn = w.numpy()
            cands = teacher_table(self.fx)["cands"][rows]
            s = sum(wn[i] * reference.clip_log(reference.cosines(
                self.tables["query"].vectors[rows], self.tables[e].vectors, cands))
                for i, e in enumerate(("title", "contents")))
            ls = s / tau - np.log(np.exp(s / tau).sum(-1, keepdims=True))
            tl = data.teacher_log_probs(self.fx.distances()[rows], tau)
            kl = (np.exp(tl) * (tl - ls)).sum(-1)
            np.testing.assert_allclose(ev["kl"], kl, atol=1e-10)
            d = self.fx.distances()[rows]
            p = np.exp(ls)
            np.testing.assert_allclose(ev["expected_hops"], (p * d).sum(-1), atol=1e-10)
            np.testing.assert_array_equal(ev["top1"], (cands[np.arange(len(rows)), s.argmax(1)]
                                                       == np.array(self.fx.true_folder)[rows]))
        self.assertEqual(len(r.evaluate("heldout")["kl"]), len(self.fx.rows("heldout")))

    def test_evaluations_recorded_during_the_run_are_per_split(self):
        """r.evals[step][split] must be that split's queries (eval_at at the
        last step, so the parameters are the final ones)."""
        r, _ = self.runner(eval_at=(12,))
        r.run()
        tau, wn = r.cfg.tau, r.student.w.detach().numpy()
        for split in ("validation", "heldout"):
            rows = self.fx.rows(split)
            cands = teacher_table(self.fx)["cands"][rows]
            s = sum(wn[i] * reference.clip_log(reference.cosines(
                self.tables["query"].vectors[rows], self.tables[e].vectors, cands))
                for i, e in enumerate(("title", "contents")))
            ls = s / tau - np.log(np.exp(s / tau).sum(-1, keepdims=True))
            tl = data.teacher_log_probs(self.fx.distances()[rows], tau)
            np.testing.assert_allclose(r.evals[12][split]["kl"], (np.exp(tl) * (tl - ls)).sum(-1),
                                       atol=1e-10, err_msg=split)

    def test_training_uses_only_the_exported_training_rows(self):
        r, ex = self.runner()
        r.run()
        train = r.split_rows["train"]
        self.assertEqual(len(r.used_rows), ex.steps)
        for s, g in enumerate(r.used_rows):
            np.testing.assert_array_equal(g, train[ex.rows[s]])
        used = set(np.concatenate(r.used_rows).tolist())
        self.assertTrue(used <= set(self.fx.rows("train").tolist()))
        self.assertFalse(used & set(self.fx.rows("heldout").tolist()))
        self.assertFalse(used & set(self.fx.rows("validation").tolist()))

    def test_run_record_has_every_field(self):
        r, ex = self.runner()
        r.run()
        rec = harness.make_record(fx=self.fx, enc=self.enc, tables=self.tables, runner=r, export=ex,
                                  seed=7, cfg=run_cfg(), tune={"mode": "frozen"},
                                  comparison={"reference_run": None, "delta": 0.01},
                                  device=r.device, dtype="fp32", timer=record.Timer())
        for k in record.REQUIRED:
            self.assertIn(k, rec)
        self.assertEqual(rec["fixture"]["visibility"], "synthetic")
        self.assertIn("does not by itself make a checkpoint safe to publish", " ".join(rec["notes"]))
        for k in ("sha256", "tokenizer_sha256", "revision"):
            self.assertIn(k, rec["encoder"])
        self.assertIn("centering_sha256_per_role", rec["contract"])
        self.assertIn("teacher_distances", rec["tables"])
        with self.assertRaises(ValueError):
            record.build_record(encoder={})
        rec2 = harness.make_record(fx=self.fx, enc=self.enc, tables=self.tables, runner=r, export=ex,
                                   seed=7, cfg=run_cfg(), tune={"mode": "frozen"},
                                   comparison={"reference_run": None, "delta": 0.01},
                                   device=r.device, dtype="fp32", timer=record.Timer())
        self.assertEqual(rec["record_sha256"], rec2["record_sha256"], "stable across rebuilds")
        rec3 = harness.make_record(fx=self.fx, enc=self.enc, tables=self.tables, runner=r, export=ex,
                                   seed=7, cfg=run_cfg(), tune={"mode": "frozen"},
                                   comparison={"reference_run": None, "delta": 0.02},
                                   device=r.device, dtype="fp32", timer=record.Timer())
        self.assertNotEqual(rec["record_sha256"], rec3["record_sha256"])

    def test_release_drops_every_device_tensor(self):
        """dot (review 2): a finished runner keeps CPU results only. Its device
        tensors are moved to the meta device here to stand in for a GPU."""
        from qes.common import device_tensors
        r, _ = self.runner()
        r.run()
        losses, evals = list(r.losses), r.evals
        w = r.student.w.detach().clone()
        r.tables = {k: v.to("meta") for k, v in r.tables.items()}
        for name in ("cands", "dist", "teacher_logp", "true_col"):
            setattr(r, name, getattr(r, name).to("meta"))
        r.q.v = r.q.v.to("meta")
        self.assertTrue(device_tensors(r), "the stand-in device tensors are seen")
        r.release()
        self.assertEqual(device_tensors(r), [])
        for name in ("tables", "cands", "dist", "teacher_logp", "true_col", "q", "opt", "scaler"):
            self.assertIsNone(getattr(r, name), name)
        self.assertEqual(r.losses, losses)
        self.assertIs(r.evals, evals)
        self.assertTrue(torch.equal(r.student.w.detach(), w))
        self.assertEqual(r.student.w.device.type, "cpu")
        r.summary()
        with self.assertRaises(Exception):
            r.evaluate("heldout")

    def test_train_frozen_returns_released_runners(self):
        from qes.common import device_tensors
        cfg = run_cfg(steps=4, report_every=2, eval_at=(0, 4))
        runners = harness.train_frozen(self.fx, self.tables, cfg, "cpu", harness.exports(cfg, self.fx))
        for r in runners.values():
            self.assertTrue(getattr(r, "released", False))
            self.assertIsNone(r.tables)
            self.assertEqual(device_tensors(r), [])
            self.assertIn("heldout", r.evals[4])

    @unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(), "needs a CUDA device")
    def test_release_frees_cuda_memory(self):
        cfg = run_cfg(steps=4, report_every=2, eval_at=(0, 4))
        mem = harness.ArmMemory(torch.device("cuda", 0))
        mem.start("arm")
        enc = harness.build_encoder("qwen", QWEN, self.fx, "fp32", "cuda")
        tables = harness.build_tables(self.fx, enc)
        enc.release()
        runners = harness.train_frozen(self.fx, tables, cfg, torch.device("cuda", 0),
                                       harness.exports(cfg, self.fx))
        self.assertTrue(runners)
        del enc
        mem.end("arm")
        self.assertEqual(mem.arms["arm"]["status"], "passed", mem.arms)

    def test_fitted_tensors_are_saved_and_hashed(self):
        import tempfile
        from safetensors.torch import load_file
        from qes.common import sha256_file
        r, _ = self.runner()
        r.run()
        with tempfile.TemporaryDirectory() as tmp:
            f = harness.save_fitted(tmp, r)
            path = f"{tmp}/student.safetensors"
            self.assertEqual(f["files"]["student.safetensors"]["sha256"], sha256_file(path))
            self.assertTrue(torch.equal(load_file(path)["w"], r.student.w.detach()))


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class LoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        cls.cfg = run_cfg(steps=4, report_every=2, eval_at=(0, 4))
        cls.ex = make_export(cls.fx, 7, 8, 4)
        cls.opt = {"name": "adamw", "lr_adapter": 1e-2, "lr_student": 1e-2}

    def tuned(self, quant=None, enc_cfg=QWEN, dtype="fp32", opt=None, **kw):
        enc = harness.build_encoder("qwen", enc_cfg, self.fx, dtype, "cpu", quantization=quant)
        tables = harness.build_tables(self.fx, enc)
        run, pm, spec, tok, n = harness.tuned_run(self.fx, enc, tables, self.cfg, "cpu", self.ex, 7,
                                                  {"rank": 4}, opt or self.opt, **kw)
        return run, pm, tables, n

    def test_middle_layer_adapts_only_layers_up_to_k(self):
        import copy
        q = copy.deepcopy(QWEN)
        q["contract"].update(layer=2, final_norm=False)
        run, pm, _, n = self.tuned(enc_cfg=q)
        r = lora_checks.adapter_gradient_order(run, pm)
        self.assertTrue(r["passed"], r["failures"][:3])
        self.assertEqual(r["matrices"], {"A": 4, "B": 4})     # q and v in layers 1-2 only
        _, _, _, n_all = self.tuned()
        self.assertEqual(n * 3, n_all * 2)

    def test_gradient_order_with_adapter_weight_decay(self):
        opt = dict(self.opt, weight_decay_adapter=0.1)
        run, pm, _, _ = self.tuned(opt=opt)
        r = lora_checks.adapter_gradient_order(run, pm)
        self.assertTrue(r["passed"], r["failures"][:3])
        self.assertGreater(max(r["step1_moved"]["A"].values()), 0.0, "decay did move A")

    def test_qlora_step0_equals_frozen_nf4_in_fp16(self):
        ok, why = quantize.bnb_nf4_available("cpu")
        if not ok:
            self.skipTest(why)
        run, pm, tables, _ = self.tuned(quant={"type": "nf4", "compute_dtype": "fp16"}, dtype="fp16")
        g, q, _, _ = run.step_logits(0)
        self.assertLess(float(np.abs(q.detach().numpy() - tables["query"].vectors[g]).max()), 1e-5,
                        "the QLoRA step-0 query equals the frozen NF4 table (no fp32 upcast)")

    def test_b_moves_first_then_a(self):
        run, pm, _, n = self.tuned()
        r = lora_checks.adapter_gradient_order(run, pm)
        self.assertTrue(r["passed"], r["failures"])
        self.assertEqual(r["matrices"], {"A": 6, "B": 6})   # q and v in 3 layers

    def test_checkpointing_with_and_without_input_grad_hook(self):
        run, pm, _, _ = self.tuned(gradient_checkpointing=True, input_requires_grad=True)
        self.assertTrue(lora_checks.adapter_gradient_order(run, pm)["passed"])
        run, pm, _, _ = self.tuned(gradient_checkpointing=True, input_requires_grad=False,
                                   use_reentrant=True)
        r = lora_checks.adapter_gradient_order(run, pm)
        self.assertFalse(r["passed"], "a missing input-gradient hook must fail the check")
        self.assertTrue(any("B grad is zero" in f for f in r["failures"]))

    def test_step0_equals_frozen_and_table_parity(self):
        run, pm, tables, _ = self.tuned()
        g, q, lt, loss_t = run.step_logits(0)
        rc = harness.run_config(self.cfg)
        fr = Runner(self.fx, self.ex, {e: tables[e].vectors for e in rc.experts},
                    FrozenQueries(tables["query"].vectors, "cpu"), rc, "cpu")
        _, _, lf, loss_f = fr.step_logits(0)
        self.assertLess(float((lt - lf).detach().abs().max()), 1e-5)
        self.assertLess(float(np.abs(q.detach().numpy() - tables["query"].vectors[g]).max()), 1e-5)

    def test_roles_other_than_query_are_gated(self):
        from qes.adapters import lora_spec_from_config
        with self.assertRaises(NotImplementedError):
            lora_spec_from_config({"roles": ["query", "document"]})
        with self.assertRaises(ValueError):
            lora_spec_from_config({"dropout": 0.1})
        self.assertEqual(len(lora_spec_from_config({"targets": ["all7"]})["targets"]), 7)

    def test_qlora_standin_runs(self):
        run, pm, tables, _ = self.tuned(quant={"type": "standin_nf4"})
        self.assertEqual(tables["title"].manifest["quantization"]["type"], "standin_nf4")
        self.assertTrue(lora_checks.adapter_gradient_order(run, pm)["passed"])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class PeakMemoryTests(unittest.TestCase):
    def test_reset_peak_initialises_cuda_first(self):
        """torch 2.15 rejects reset_peak_memory_stats(cuda:0) before CUDA init."""
        from unittest import mock
        calls = []
        dev = torch.device("cuda", 0)
        with mock.patch.object(torch.cuda, "init", lambda: calls.append("init")), \
                mock.patch.object(torch.cuda, "reset_peak_memory_stats",
                                  lambda d=None: calls.append(("reset", d))):
            record.reset_peak(dev)
        self.assertEqual(calls, ["init", ("reset", dev)])

    @unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(), "needs a CUDA device")
    def test_reset_peak_in_fresh_process(self):
        import subprocess
        import sys
        from pathlib import Path
        code = ("import torch; from qes import record; d = torch.device('cuda', 0); "
                "record.reset_peak(d); print(record.peak_memory(d)['kind'])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1], timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("cuda_max_memory_allocated", out.stdout)

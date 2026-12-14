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

    def test_mean_pooling_ignores_padding(self):
        ct = self.enc.contract.replace(pooling="mean")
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

    def test_bert_has_no_final_norm(self):
        b = harness.build_encoder("minilm", BERT, self.fx, "fp32", "cpu")
        with self.assertRaises(ValueError):
            tok = b.tokens(["ka lo"], "query")
            b.contract = b.contract.replace(final_norm=True)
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

    def test_bnb_nf4_cpu_status_is_reported(self):
        ok, why = quantize.bnb_nf4_available("cpu")
        self.assertIsInstance(why, str)


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        enc = harness.build_encoder("qwen", QWEN, cls.fx, "fp32", "cpu")
        cls.enc, cls.tables = enc, harness.build_tables(cls.fx, enc)

    def runner(self, steps=12, report_every=4, eval_at=(0, 12), tables=None):
        cfg = run_cfg(steps, report_every, eval_at)
        ex = make_export(self.fx, 7, 8, steps)
        t = tables or self.tables
        rc = harness.run_config(cfg)
        return Runner(self.fx, ex, {e: t[e].vectors for e in rc.experts},
                      FrozenQueries(t["query"].vectors, "cpu"), rc, "cpu"), ex

    def test_parity_with_minimal_reference(self):
        r, ex = self.runner()
        r.run()
        tt = teacher_table(self.fx)
        tr = self.fx.rows("train")
        feats = np.stack([reference.clip_log(reference.cosines(self.tables["query"].vectors[tr],
                                                               self.tables[e].vectors, tt["cands"][tr]))
                          for e in ("title", "contents")], -1)
        L, P = reference.sgd_reference(feats, data.teacher_log_probs(tt["dist"][tr], 1.0),
                                       ex.rows, [1.0, 1.0], 1.0, 0.01, 0.1)
        np.testing.assert_allclose(r.losses, L, atol=1e-12)
        np.testing.assert_allclose(r.student.w.detach().numpy(), P[-1], atol=1e-12)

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

    def test_evaluation_changes_nothing_and_reports_secondary(self):
        r, _ = self.runner()
        r.run()
        w = r.student.w.detach().clone()
        ev = r.evaluate("heldout")
        self.assertTrue(torch.equal(w, r.student.w))
        for k in ("kl", "top1", "expected_hops", "argmax_hops"):
            self.assertEqual(len(ev[k]), len(self.fx.rows("heldout")))

    def test_sampled_rows_are_training_rows(self):
        r, ex = self.runner()
        drawn = set(r.split_rows["train"][ex.rows].ravel().tolist())
        self.assertTrue(drawn <= set(self.fx.rows("train").tolist()))
        self.assertFalse(drawn & set(self.fx.rows("heldout").tolist()))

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


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class LoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = data.synthetic_fixture()
        cls.cfg = run_cfg(steps=4, report_every=2, eval_at=(0, 4))
        cls.ex = make_export(cls.fx, 7, 8, 4)
        cls.opt = {"name": "adamw", "lr_adapter": 1e-2, "lr_student": 1e-2}

    def tuned(self, quant=None, **kw):
        enc = harness.build_encoder("qwen", QWEN, self.fx, "fp32", "cpu", quantization=quant)
        tables = harness.build_tables(self.fx, enc)
        run, pm, spec, tok, n = harness.tuned_run(self.fx, enc, tables, self.cfg, "cpu", self.ex, 7,
                                                  {"rank": 4}, self.opt, **kw)
        return run, pm, tables, n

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

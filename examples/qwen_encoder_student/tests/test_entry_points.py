# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run every phase entry point with its CPU config, check what each writes,
and check the Colab guard, the delta lock and the NF4-unavailable paths."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tests.conftest_helpers import HAVE_TORCH, HERE, TORCH_SKIP

SCRIPTS = {1: "phase1_frozen_compare.py", 2: "phase2_quant_grid.py", 3: "phase3_slot_layer.py",
           4: "phase4_runner_checks.py", 5: "phase5_tuning.py"}


def run(n, out, extra=(), env=None, config=None):
    config = config or HERE / f"configs/phase{n}_cpu_tiny.yaml"
    e = dict(os.environ, **(env or {}))
    for k in ("QES_ASSUME_COLAB", "QES_ALLOW_PRIVATE_LOCAL", "QES_FORCE_NO_BNB"):
        if k not in (env or {}):
            e.pop(k, None)
    return subprocess.run([sys.executable, str(HERE / SCRIPTS[n]), "--config", str(config),
                           "--output-dir", str(out), *extra],
                          capture_output=True, text=True, cwd=HERE, env=e)


def load(path):
    return json.loads(Path(path).read_text())


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class EntryPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.procs = {}
        for n in SCRIPTS:
            cls.procs[n] = run(n, cls.out)
        cls.root = cls.out / "synthetic"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_phases_exit_zero(self):
        for n, p in self.procs.items():
            self.assertEqual(p.returncode, 0, f"phase {n}:\n{p.stdout}\n{p.stderr[-3000:]}")
            self.assertEqual(load(self.root / f"phase{n}/result.json")["phase"], n)

    def test_phase1_selects_on_validation_and_derives_delta_from_it(self):
        res = load(self.root / "phase1/result.json")
        cfg = yaml.safe_load((HERE / "configs/phase1_cpu_tiny.yaml").read_text())
        step = str(cfg["run"]["evaluated_step"])
        for enc, variants in res["variants"].items():
            for var, v in variants.items():
                recs = [load(p) for p in sorted((self.root / "phase1/runs").glob(f"{enc}_{var}_s*.json"))]
                self.assertEqual(len(recs), len(cfg["seeds"]))
                val = np.mean([r["result"]["evals"][step]["validation"]["kl"] for r in recs])
                held = np.mean([r["result"]["evals"][step]["heldout"]["kl"] for r in recs])
                self.assertAlmostEqual(v["validation_kl"], val, places=12)
                self.assertAlmostEqual(v["heldout_kl_reported_not_used_for_selection"], held, places=12)
            best = min(variants, key=lambda k: variants[k]["validation_kl"])
            self.assertEqual(res["chosen"][enc], best)
        subj = cfg["subject_encoder"]
        chosen_val = res["variants"][subj][res["chosen"][subj]]["validation_kl"]
        self.assertAlmostEqual(res["delta"], 0.02 * chosen_val, places=12)
        self.assertEqual(load(self.root / "phase1/delta.json")["delta"], res["delta"])
        self.assertEqual(res["trial_budget"]["variants_per_encoder"],
                         {e: cfg["trial_budget"] for e in res["variants"]})

    def test_later_phases_inherit_from_earlier_ones(self):
        from qes.common import sha256_file
        dsha = sha256_file(self.root / "phase1/delta.json")
        res1 = load(self.root / "phase1/result.json")
        res2 = load(self.root / "phase2/result.json")
        self.assertEqual(res2["delta_sha256"], dsha)
        self.assertEqual(res2["base_dtype"], res1["dtype"])
        self.assertEqual(len(res2["cells"]), 4)
        self.assertIn(res2["nf4_backend"], ("nf4", "standin_nf4"))
        res5 = load(self.root / "phase5/result.json")
        self.assertEqual(res5["inherited"]["delta_sha256"], dsha)
        self.assertEqual(res5["inherited"]["qlora_table"], res2["qlora_table"])
        rec = load(next((self.root / "phase5/runs").glob("lora_*_s7.json")))
        self.assertEqual(rec["comparison"]["delta_sha256"], dsha)
        self.assertEqual(rec["contract"]["layer"], res1["selected_contract"]["qwen"]["layer"])
        for f, meta in rec["fitted"]["files"].items():
            self.assertEqual(sha256_file(Path(rec["fitted"]["dir"]) / f), meta["sha256"])
        self.assertIn("adapter/adapter_model.safetensors", rec["fitted"]["files"])
        self.assertEqual(rec["tune"]["held_fixed"], "alpha_over_rank")

    def test_phase4_reports_statuses(self):
        res = load(self.root / "phase4/result.json")
        self.assertTrue(res["passed"])
        self.assertEqual(res["checks"]["cpu_baseline"]["status"], "skipped")
        for k in ("slot_layer", "swi_replay", "jax_loop_parity"):
            self.assertEqual(res["checks"][k]["status"], "pending")
        self.assertIn("table_parity[fp16]", res["checks"])
        self.assertIn("PASSED", self.procs[4].stdout)

    def test_delta_is_locked(self):
        p = run(1, self.out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("locked", p.stderr)

    def test_missing_earlier_phase_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = run(2, tmp)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("run phase 1 first", p.stderr)

    def test_handoff_from_another_dataset_is_refused(self):
        cfg = yaml.safe_load((HERE / "configs/phase2_cpu_tiny.yaml").read_text())
        cfg["data"] = dict(cfg["data"], seed=99)          # another synthetic dataset
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            shutil.copytree(self.root / "phase1", Path(tmp) / "synthetic/phase1")
            (Path(tmp) / "synthetic/.visibility").write_text("synthetic\n")
            other = Path(tmp) / "other.yaml"
            other.write_text(yaml.safe_dump(cfg))
            p = run(2, tmp, config=other)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("refusing phase1/result.json", p.stderr)
            self.assertFalse((Path(tmp) / "synthetic/phase2/result.json").exists())

    def test_results_carry_dataset_and_split_hashes(self):
        ref = load(self.root / "phase1/result.json")["dataset"]
        self.assertEqual(set(ref["split_sha256"]), {"train", "validation", "heldout"})
        self.assertEqual(load(self.root / "phase1/delta.json")["dataset"], ref)
        for n in (2, 5):
            self.assertEqual(load(self.root / f"phase{n}/result.json")["dataset"], ref)
        res2 = load(self.root / "phase2/result.json")
        for cell in res2["cells"].values():
            if "non_inferiority_validation_DECIDES" in cell:
                self.assertIn("non_inferiority_heldout_report_only", cell)
        res5 = load(self.root / "phase5/result.json")
        self.assertIn("large_vs_small_validation_DECIDES", res5["5.3"])
        self.assertTrue(all(a["status"].startswith("skipped") for a in res5["memory_between_arms"].values()))

    def test_nf4_unavailable(self):
        cfg = yaml.safe_load((HERE / "configs/phase2_cpu_tiny.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            shutil.copytree(self.root / "phase1", Path(tmp) / "synthetic/phase1")
            (Path(tmp) / "synthetic/.visibility").write_text("synthetic\n")
            strict = Path(tmp) / "strict.yaml"
            strict.write_text(yaml.safe_dump(dict(cfg, allow_standin=False)))
            p = run(2, tmp, env={"QES_FORCE_NO_BNB": "1"}, config=strict)
            self.assertNotEqual(p.returncode, 0, "no NF4 and no stand-in must fail")
            p = run(2, tmp, env={"QES_FORCE_NO_BNB": "1"})
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            res = load(Path(tmp) / "synthetic/phase2/result.json")
            self.assertEqual(res["nf4_backend"], "standin_nf4")
            self.assertEqual(len(res["cells"]), 4)


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class GuardTests(unittest.TestCase):
    def test_cli_dataset_guard(self):
        sys.path.insert(0, str(HERE))
        from qes import data
        with tempfile.TemporaryDirectory() as tmp:
            obj = data.synthetic_fixture().to_json()
            ds = Path(tmp) / "ds.json"
            obj["visibility"] = "private"
            ds.write_text(json.dumps(obj))
            p = run(3, tmp, ["--data", str(ds)], env={"QES_ASSUME_COLAB": "1"})
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("PrivateDataRefused", p.stderr)
            p = run(3, tmp, ["--data", str(ds), "--allow-private-local"], env={"QES_ASSUME_COLAB": "1"})
            self.assertNotEqual(p.returncode, 0, "the opt-in does not apply on Colab")
            p = run(3, tmp, ["--data", str(ds)])
            self.assertNotEqual(p.returncode, 0, "private data needs the local opt-in")
            p = run(3, tmp, ["--data", str(ds), "--allow-private-local"])
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertTrue((Path(tmp) / "private/phase3/result.json").exists())
            obj["visibility"] = "public"
            ds.write_text(json.dumps(obj))
            p = run(3, tmp, ["--data", str(ds)], env={"QES_ASSUME_COLAB": "1"})
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertTrue((Path(tmp) / "public/phase3/result.json").exists())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class LocalFp16CheckTests(unittest.TestCase):
    def run_check(self, *args):
        e = {k: v for k, v in os.environ.items() if k != "QES_ASSUME_COLAB"}
        return subprocess.run([sys.executable, str(HERE / "local_fp16_check.py"), *args],
                              capture_output=True, text=True, cwd=HERE, env=e)

    def test_tiny_run_writes_a_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.run_check("--config", str(HERE / "configs/local_fp16_check_cpu_tiny.yaml"),
                               "--device", "cpu", "--output-dir", tmp)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            rec = load(Path(tmp) / "synthetic/local_fp16_check/record.json")
            self.assertEqual(set(rec["reports"]), {"minilm", "qwen"})
            for r in rec["reports"].values():
                for k in ("absmax_per_layer_fp16", "cos_min", "nonfinite_layers", "passed"):
                    self.assertIn(k, r)
            self.assertIn(rec["verdict"]["dtype_phase1_would_pick"], ("fp16", "fp32"))
            self.assertEqual(rec["dataset"]["visibility"], "synthetic")
            for k in ("hardware", "library_versions", "wall_time_s"):
                self.assertIn(k, rec)
            self.assertIn("peak_memory", rec["encoders"]["qwen"]["per_dtype"]["fp16"])

    def test_refuses_data_and_unpinned_weights(self):
        p = self.run_check("--data", "anything.json")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("synthetic text only", p.stderr)
        p = self.run_check("--device", "cpu")       # the shipped pins are placeholders
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("pin_models.py", p.stderr)

    def test_is_pinned(self):
        from qes.models import is_pinned
        self.assertTrue(is_pinned({"kind": "tiny_random"}))
        good = {"kind": "checkpoint", "revision": "a" * 40, "sha256": "b" * 64, "tokenizer_sha256": "c" * 64}
        self.assertTrue(is_pinned(good))
        for k, v in (("revision", "main"), ("revision", "PIN_ME"), ("sha256", None), ("tokenizer_sha256", "PIN_ME")):
            self.assertFalse(is_pinned(dict(good, **{k: v})), (k, v))


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class PoolerCompareTests(unittest.TestCase):
    def test_tiny_pooler_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run([sys.executable, str(HERE / "pooler_compare.py"), "--config",
                                str(HERE / "configs/pooler_compare_cpu_tiny.yaml"),
                                "--output-dir", tmp], capture_output=True, text=True, cwd=HERE)
            self.assertEqual(p.returncode, 0, p.stderr[-3000:])
            out = Path(tmp) / "synthetic" / "phasepooling"
            res = load(out / "result.json")
            pools = res["poolers"]
            self.assertEqual(sorted(pools), ["last_token", "mean", "position_weighted"])
            # only pooling differs between the contracts
            for k, v in pools.items():
                self.assertEqual(v["contract"]["pooling"], k)
                rest = {a: b for a, b in v["contract"].items() if a != "pooling"}
                self.assertEqual(rest, {a: b for a, b in pools["last_token"]["contract"].items()
                                        if a != "pooling"})
            # centering refit per pooler: different contract hashes
            self.assertEqual(len({v["contract_hash"] for v in pools.values()}), 3)
            self.assertEqual(res["chosen_on_validation"],
                             min(pools, key=lambda k: pools[k]["validation_kl"]))
            self.assertNotIn("heldout_kl", json.dumps(res))
            self.assertEqual(sorted(k for k in load(out / "heldout_locked.json") if k != "note"),
                             sorted(pools))

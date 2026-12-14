# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run every phase entry point with its CPU config, and the Colab guard."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.conftest_helpers import HAVE_TORCH, HERE, TORCH_SKIP


def run(script, config, out, extra=(), env=None):
    return subprocess.run([sys.executable, str(HERE / script), "--config", str(HERE / config),
                           "--output-dir", str(out), *extra],
                          capture_output=True, text=True, cwd=HERE,
                          env=dict(os.environ, **(env or {})))


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class EntryPointTests(unittest.TestCase):
    def test_all_phases_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n, script in [(1, "phase1_frozen_compare.py"), (2, "phase2_quant_grid.py"),
                              (3, "phase3_slot_layer.py"), (4, "phase4_runner_checks.py"),
                              (5, "phase5_tuning.py")]:
                p = run(script, f"configs/phase{n}_cpu_tiny.yaml", tmp)
                self.assertEqual(p.returncode, 0, f"phase {n}:\n{p.stdout}\n{p.stderr[-3000:]}")
                res = json.loads((Path(tmp) / "synthetic" / f"phase{n}" / "result.json").read_text())
                self.assertEqual(res["phase"], n)
            self.assertTrue(json.loads((Path(tmp) / "synthetic/phase4/result.json").read_text())["passed"])
            runs = list((Path(tmp) / "synthetic/phase5/runs").glob("*.json"))
            self.assertTrue(runs)

    def test_cli_refuses_private_dataset_on_colab(self):
        sys.path.insert(0, str(HERE))
        from qes import data
        with tempfile.TemporaryDirectory() as tmp:
            obj = data.synthetic_fixture().to_json()
            obj["visibility"] = "private"
            ds = Path(tmp) / "ds.json"
            ds.write_text(json.dumps(obj))
            p = run("phase3_slot_layer.py", "configs/phase3_cpu_tiny.yaml", tmp,
                    ["--data", str(ds)], env={"QES_ASSUME_COLAB": "1"})
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("PrivateDataRefused", p.stderr)
            obj["visibility"] = "public"
            ds.write_text(json.dumps(obj))
            p = run("phase3_slot_layer.py", "configs/phase3_cpu_tiny.yaml", tmp,
                    ["--data", str(ds)], env={"QES_ASSUME_COLAB": "1"})
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertTrue((Path(tmp) / "public/phase3/result.json").exists())


if __name__ == "__main__":
    unittest.main()

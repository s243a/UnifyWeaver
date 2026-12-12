"""End-to-end check of the declarative trained model demo.

Runs examples/declarative_model_demo/run_demo.py: PyTorch code generated
from the declared Prolog spec, checked against the SWI-Prolog reference.
Skipped when swipl or torch is not installed (CI installs neither torch
nor runs this file; it is a local check).

    python3 -m unittest tests/test_declarative_model_torch_demo.py
"""

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "declarative_model_demo" / "run_demo.py"

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SWIPL = shutil.which("swipl") is not None


def load_demo():
    spec = importlib.util.spec_from_file_location("dm_run_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "needs torch and swipl")
class DeclarativeModelTorchDemo(unittest.TestCase):

    def run_seed(self, seed):
        demo = load_demo()
        with tempfile.TemporaryDirectory() as work:
            summary = demo.run(seed, work)
        failed = [c for c in summary["checks"] if not c["ok"]]
        self.assertEqual(failed, [], "failed checks: %r" % failed)
        self.assertEqual(len(summary["checks"]), 14)

    def test_seed_7(self):
        self.run_seed(7)

    def test_seed_42(self):
        self.run_seed(42)


if __name__ == "__main__":
    unittest.main()

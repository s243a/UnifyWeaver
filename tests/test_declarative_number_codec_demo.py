"""End-to-end check of the number codec demo.

Runs examples/declarative_number_codec_demo/run_codec_demo.py: the codec
generated from the declared Prolog spec, checked against SWI-Prolog.
Skipped when swipl or numpy is not installed.

    python3 -m unittest tests/test_declarative_number_codec_demo.py
"""

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "declarative_number_codec_demo" / "run_codec_demo.py"

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_SWIPL = shutil.which("swipl") is not None


def load_demo():
    spec = importlib.util.spec_from_file_location("dnc_run_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAVE_NUMPY and HAVE_SWIPL, "needs numpy and swipl")
class NumberCodecDemo(unittest.TestCase):

    def run_seed(self, seed):
        demo = load_demo()
        with tempfile.TemporaryDirectory() as work:
            summary = demo.run(seed, work)
        failed = [c for c in summary["checks"] if not c["ok"]]
        self.assertEqual(failed, [], "failed checks: %r" % failed)
        self.assertEqual(len(summary["checks"]), 10)

    def test_seed_7(self):
        self.run_seed(7)

    def test_seed_42(self):
        self.run_seed(42)

    def test_mutation_without_check_modulus_is_caught(self):
        """With the check modulus ignored, a substituted primary residue
        decodes to another value instead of being refused, so check 5
        depends on the check modulus."""
        demo = load_demo()
        with tempfile.TemporaryDirectory() as work:
            codec, _ = demo.generate(7, work)
            code = list(codec.encode(500))
            bad = [demo.level_pair(7, 501 % 7)] + code[1:]
            self.assertEqual(codec.decode(bad)[0], "refused")
            codec.CHECK_MODULI = ()
            self.assertEqual(codec.decode(bad), ("value", 214))


if __name__ == "__main__":
    unittest.main()

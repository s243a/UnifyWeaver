"""Parity of the generated Python codec with SWI's dnc_decode/4.

Each test writes a spec, generates the Python codec from it with
dnc_generate_python/3, and decodes the same codes in both. Covers
malformed pairs, rational decode-policy values and one-component layouts.
Skipped when swipl is not installed.

    python3 -m unittest tests/test_declarative_number_codec_parity.py
"""

import json
import math
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HELPER = ROOT / "tests" / "declarative_number_codec_parity.pl"
HAVE_SWIPL = shutil.which("swipl") is not None

BASE = """
number_class(dist, grid(0, 999)).
number_repr(dist, phase([layout(residue), moduli([7, 11, 13]),
                         check_moduli(1), overflow(trap)])).
pinned_layout(dist, residue([7, 11, 13], [17])).
decode_policy(dist, [snap_margin(MARGIN), min_radius(RADIUS)]).
"""


def spec_text(margin="0.125", radius="0.5"):
    return BASE.replace("MARGIN", margin).replace("RADIUS", radius)


ONE = """
number_class(one, grid(4, 4)).
number_repr(one, phase([layout(residue), moduli([M]), check_moduli(0), overflow(trap)])).
pinned_layout(one, residue([M], [])).
decode_policy(one, [snap_margin(0.125), min_radius(0.5)]).
"""


@unittest.skipUnless(HAVE_SWIPL, "swipl not installed")
class CodecParity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write_spec(self, text):
        path = Path(self.tmp.name) / f"spec_{abs(hash(text))}.pl"
        path.write_text(text, encoding="utf-8")
        return path

    def swi(self, command, spec, cls, data=None):
        return subprocess.run(["swipl", str(HELPER), command, str(spec), cls], check=True,
                              text=True, input=None if data is None else json.dumps(data),
                              stdout=subprocess.PIPE).stdout

    def generated(self, spec, cls):
        path = Path(self.tmp.name) / f"codec_{spec.stem}.py"
        path.write_text(self.swi("generate", spec, cls), encoding="utf-8")
        return runpy.run_path(str(path))  # must import

    def assert_parity(self, spec, cls, codec, codes):
        swi = json.loads(self.swi("decode", spec, cls, codes))
        for code, want in zip(codes, swi, strict=True):
            kind, value = codec["decode"](code)
            self.assertEqual(f"{kind}({value})", want, msg=f"code {code!r}")
        return swi

    def test_malformed_pairs_are_refused_like_swi(self):
        spec = self.write_spec(spec_text())
        codec = self.generated(spec, "dist")
        good = [list(p) for p in codec["encode"](5)]
        bad_pairs = [(1.0, 0.0, 123), ("1.0", "0.0"), ("1.0", 0.0), (1.0,), (True, 0.0), []]
        codes = [good] + [[bad] + good[1:] for bad in bad_pairs] + [good[:2] + [bad] + good[3:]
                                                                    for bad in bad_pairs]
        results = self.assert_parity(spec, "dist", codec, codes)
        self.assertEqual(results[0], "value(5)")
        self.assertTrue(all(r.startswith("refused(not_finite(") for r in results[1:]), results)
        # NumPy scalars are numbers: a float32 code still decodes.
        f32 = [(np.float32(c), np.float32(s)) for c, s in good]
        self.assertEqual(codec["decode"](f32), ("value", 5))

    def test_rational_policy_values(self):
        for margin, radius in (("1r8", "1r2"), ("1r3", "1r3")):
            with self.subTest(margin=margin, radius=radius):
                spec = self.write_spec(spec_text(margin, radius))
                codec = self.generated(spec, "dist")
                m = float(int(margin.split("r")[0])) / int(margin.split("r")[1])
                r0 = float(int(radius.split("r")[0])) / int(radius.split("r")[1])
                self.assertEqual(codec["SNAP_MARGIN"], m)
                self.assertEqual(codec["MIN_RADIUS"], r0)
                codes = []
                for x in (0, 5, 444, 999):
                    good = [list(p) for p in codec["encode"](x)]
                    p = codec["PERIODS"][0]
                    level = x % p
                    for sign in (1, -1):
                        theta = 2 * math.pi * (level + sign * (0.5 - m)) / p
                        for k in range(-6, 7):
                            t = theta + k * 2e-16 * max(1.0, abs(theta))
                            codes.append([[math.cos(t), math.sin(t)]] + good[1:])
                    for k in range(-6, 7):
                        scale = r0 * (1 + k * 1.1e-16)
                        codes.append([[scale * good[0][0], scale * good[0][1]]] + good[1:])
                results = self.assert_parity(spec, "dist", codec, codes)
                kinds = {r.split("(")[0] if r.startswith("value") else r.split("(")[1] for r in results}
                self.assertTrue({"value", "near_half_bin", "small_radius"} <= kinds, kinds)

    def test_one_component_layout_round_trips(self):
        for modulus in (2, 3, 5):
            with self.subTest(modulus=modulus):
                spec = self.write_spec(ONE.replace("[M]", f"[{modulus}]"))
                codec = self.generated(spec, "one")
                self.assertEqual(len(codec["TABLE"][0]), 1)
                code = [list(p) for p in codec["encode"](4)]
                self.assertEqual(codec["decode"](codec["encode"](4)), ("value", 4))
                results = self.assert_parity(spec, "one", codec, [code])
                self.assertEqual(results, ["value(4)"])


if __name__ == "__main__":
    unittest.main()

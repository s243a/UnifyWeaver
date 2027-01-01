# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The printed PTX itself, run on a CPU, against the simulator.

    python3 -m unittest tests/test_ptx_text.py -v

The simulators run the instruction list and look an output up by its wire. The
text has to store each output in its column, and a card found that it didn't:
of several outputs on one wire only the last was stored. It needs swipl, NumPy
and a C compiler.
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from wam_circuit_py import grammar_chart as G
    from wam_circuit_py.ptx_batch_sim import simulate_rows
    from wam_circuit_py.ptx_codegen import emit_row_ptx
    from wam_circuit_py.ptx_text import PtxText, to_c

HAVE_ALL = np is not None and shutil.which("swipl") and (shutil.which("gcc") or shutil.which("clang"))
JUNK, PAST = -7.5, 3
SAID = ["the cat ran", "the cat", "", "the saw cut wood", "the cat that the dog chased ran to the store",
        "the dog did not chase the cat that saw the light", "cat the dog", "the cat was chased by the dog"]


def run(text, rp, rows):
    """What is in the buffers after a launch into junk."""
    x = np.ascontiguousarray(rows, np.float32)
    n, tables = len(x), np.array(rp.host_tables or [0.0], np.float32)
    out = np.full((n + PAST, len(rp.kernel_outputs)), JUNK, np.float32)
    status, viol, bad = np.full(n + PAST, 77, np.uint32), np.full(n + PAST, 77, np.uint32), np.full(n + PAST, JUNK)
    text.launch(*(a.ctypes.data for a in (x, out, status, viol, bad, tables)), n)
    assert (out[n:] == JUNK).all() and (status[n:] == 77).all() and (viol[n:] == 77).all() and (bad[n:] == JUNK).all()
    return out[:n], status[:n], viol[:n]


@unittest.skipUnless(HAVE_ALL, "needs NumPy, swipl and a C compiler")
class PtxTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phrase = G.GrammarChart(options="[nested(true), one_level(phrase)]")
        cls.counts = G.GrammarChart(options="[parse(false)]")
        r = np.random.default_rng(4)
        codes = [c for c in G.encode([G.quoted(s) for s in SAID], "[nested(true)]") if not isinstance(c, str)]
        plain = np.concatenate([np.zeros((len(codes), 1)), np.array(codes)], 1)
        rows = np.concatenate([plain, plain, r.integers(-3, 140, size=(150, plain.shape[1]))]).astype(np.float32)
        for i, v in enumerate((2.0 ** 31, -2.0 ** 63, 1e30, np.inf, -np.inf, np.nan, 2.5, 129.0)):
            rows[len(codes) + i, i + 1] = v         # and words that are no words
        cls.rows = {"phrase": np.concatenate([rows, r.integers(1, 5, size=(len(rows), 1))], 1).astype(np.float32),
                    "counts": rows}

    def simulated(self, rp, rows):
        return simulate_rows(rp.prog, inputs=rp.kernel_inputs, rows=rows, outputs=rp.kernel_outputs,
                             init=rp.init, tables=rp.host_tables)

    def test_the_text_gives_the_simulators_numbers(self):
        for name in ("phrase", "counts"):
            rp, rows = getattr(self, name).rp, self.rows[name]
            want, status, viol = self.simulated(rp, rows)
            self.assertGreater(len(set(status.tolist())), 1)
            text = PtxText(rp.ptx)
            for n in (len(rows), 1, 127, 128, 129):
                got = run(text, rp, rows[:n])
                np.testing.assert_array_equal(got[0], want[:n], name)
                np.testing.assert_array_equal(got[1], status[:n], name)
                np.testing.assert_array_equal(got[2], viol[:n], name)

    def test_outputs_that_share_a_wire_are_all_stored(self):
        rp = self.phrase.rp
        names = rp.kernel_outputs
        shared = [j for j, n in enumerate(names) if names.index(n) != j]
        self.assertGreater(len(shared), 1)
        stores = [line for line in rp.ptx.splitlines() if "st.global.f32 [%pout+" in line]
        self.assertEqual(sorted(int(s.split("+")[1].split("]")[0]) for s in stores), [4 * j for j in range(len(names))])

        # Without one of the stores the junk stays, so the test above does see it.
        gone = f"    st.global.f32 [%pout+{4 * shared[0]}], "
        ptx = "\n".join(line for line in rp.ptx.splitlines() if not line.startswith(gone))
        got = run(PtxText(ptx), rp, self.rows["phrase"][:4])[0]
        want = self.simulated(rp, self.rows["phrase"][:4])[0]
        self.assertEqual(np.flatnonzero((got != want).any(axis=0)).tolist(), [shared[0]])
        self.assertTrue((got[:, shared[0]] == JUNK).all())

    def test_an_input_as_an_output_and_the_same_one_twice(self):
        rp = self.counts.rp
        outputs = [rp.kernel_inputs[1], rp.kernel_outputs[2], rp.kernel_inputs[1], rp.kernel_outputs[2]]
        ptx = emit_row_ptx(rp.prog, inputs=rp.kernel_inputs, outputs=outputs, init=rp.init)
        want = simulate_rows(rp.prog, inputs=rp.kernel_inputs, rows=self.rows["counts"][:8], outputs=outputs,
                             init=rp.init, tables=rp.host_tables)[0]
        x, n = np.ascontiguousarray(self.rows["counts"][:8]), 8
        out, tables = np.full((n, 4), JUNK, np.float32), np.array(rp.host_tables, np.float32)
        rest = np.zeros(n, np.uint32), np.zeros(n, np.uint32), np.zeros(n)
        PtxText(ptx).launch(*(a.ctypes.data for a in (x, out, *rest, tables)), n)
        np.testing.assert_array_equal(out, want)

    def test_refuses_what_it_does_not_know(self):
        ptx = self.counts.rp.ptx
        to_c(ptx)
        for old, new, says in (("    mov.u32 %st, 0;", "    popc.b32 %st, 0;", "not a line"),
                               ("    mov.u32 %st, 0;", "", "before it is written"),
                               ("$DONE:", "$LATER:", "one label")):
            self.assertIn(old, ptx)
            with self.assertRaisesRegex(ValueError, says):
                to_c(ptx.replace(old, new))

    def test_only_the_signature_that_the_caller_uses(self):
        ptx = self.counts.rp.ptx
        param = "    .param .u64 p_out,\n    .param .u64 p_status,\n"
        for old, new in ((param, "    .param .u64 p_status,\n    .param .u64 p_out,\n"),
                         (".param .u64 p_out,", ".param .u32 p_out,"), (".param .u32 p_batch", ".param .u64 p_batch"),
                         ("    .param .u64 p_bad,\n", ""), (".address_size 64", ".address_size 32"),
                         (".visible .entry", ".entry"), ("ptx_predicate_rows(", "other_rows(")):
            self.assertEqual(ptx.count(old), 1)
            with self.assertRaisesRegex(ValueError, "signature"):
                to_c(ptx.replace(old, new))
        to_c(ptx.replace("ptx_predicate_rows(", "other_rows("), "other_rows")
        with self.assertRaisesRegex(ValueError, "not a line"):
            to_c(ptx.replace("ld.param.u32 %batch, [p_batch]", "ld.param.u64 %batch, [p_batch]"))

    def test_only_the_instructions_it_names(self):
        ptx, line = self.counts.rp.ptx, "    mov.u32 %st, 0;"
        for other in ("mov.s32 %st, 0", "mov.u32 %st, 0, 0", "add.u32 %st, 0, 0", "add.f32 %st, 0, 0",
                      "selp.f64 %st, 0, 0, %q", "ld.global.f64 %st, [%pin+0]", "ld.shared.f32 %st, [%pin+0]",
                      "st.global.s64 [%pst], 0", "setp.ltu.f32 %st, 0, 0", "cvt.rni.s64.f32 %st, 0"):
            with self.subTest(other), self.assertRaisesRegex(ValueError, "not a line"):
                to_c(ptx.replace(line, f"    {other};"))
        for count in ("64", "-1", "%st"):
            with self.assertRaisesRegex(ValueError, "shift"):
                to_c(ptx.replace(line, f"{line}\n    shl.b64 %ix, 1, {count};"))

    def test_a_shift_is_of_bits(self):
        """Any index may be shifted before the load that a predicate leaves out."""
        numbers = [-1, -129, 3, 2.0 ** 61, 2.0 ** 62, -2.0 ** 63, 2.0 ** 70, np.nan]
        want = [-4, -516, 12, -2 ** 63, 0, 0, -4, 0]
        flags = [-516, -4, 0, 12]                   # -2 ** 63 is none of them
        params = ", ".join(f".param .{'u32' if p == 'p_batch' else 'u64'} {p}" for p in (
            "p_in", "p_out", "p_status", "p_viol", "p_bad", "p_tables", "p_batch"))
        looks = "\n".join(f"setp.eq.s64 %q, %l2, {w};\nselp.f32 %f3, 0f3F800000, 0f00000000, %q;\n"
                          f"st.global.f32 [%pout+{4 * k + 4}], %f3;" for k, w in enumerate(flags))
        text = PtxText(f""".version 7.0
.target sm_75
.address_size 64
.visible .entry shifts({params})
{{
.reg .u32 %rtid, %batch;
.reg .u64 %pin, %pout, %pt, %off, %ax;
.reg .s64 %l<3>;
.reg .f32 %f<4>;
.reg .pred %pexit, %q, %low, %high;
mov.u32 %rtid, %tid.x;
ld.param.u32 %batch, [p_batch];
setp.ge.u32 %pexit, %rtid, %batch;
@%pexit bra $DONE;
ld.param.u64 %pin, [p_in];
ld.param.u64 %pout, [p_out];
ld.param.u64 %pt, [p_tables];
mul.wide.u32 %off, %rtid, 4;
add.u64 %pin, %pin, %off;
mul.wide.u32 %off, %rtid, {4 * len(flags) + 4};
add.u64 %pout, %pout, %off;
ld.global.f32 %f1, [%pin+0];
cvt.rzi.s64.f32 %l1, %f1;
shl.b64 %l2, %l1, 2;
add.u64 %ax, %pt, %l2;
setp.ge.s64 %low, %l1, 0;
setp.lt.s64 %high, %l1, 4;
and.pred %q, %low, %high;
mov.f32 %f2, 0fBF800000;
@%q ld.global.f32 %f2, [%ax+0];
st.global.f32 [%pout+0], %f2;
{looks}
$DONE:
ret;
}}
""", name="shifts")
        x, tables = np.array(numbers, np.float32), np.array([10, 11, 12, 13], np.float32)
        out, none = np.full((len(x), 1 + len(flags)), JUNK, np.float32), np.zeros(1)
        text.launch(*(a.ctypes.data for a in (x, out, none, none, none, tables)), len(x))
        self.assertEqual(out[:, 0].tolist(), [-1, -1, 13, -1, -1, -1, -1, 10])
        self.assertEqual(out[:, 1:].tolist(), [[float(w == f) for f in flags] for w in want])


if __name__ == "__main__":
    unittest.main()

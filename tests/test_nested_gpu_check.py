# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What the GPU check for nested sentences does when something goes wrong.

    python3 -m unittest tests/test_nested_gpu_check.py -v

The check itself runs with ``--cpu`` in CI. Here: the watched process, the
receipt's two verdicts, and that check 6 notices a kernel that loses, repeats
or adds a row at one size only. It needs PyTorch, NumPy and swipl.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "examples" / "ptx_rows"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gpu_check_nested_grammar as N  # noqa: E402

C, G = N.C, N.G


def alive(pid) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class WatchedTests(unittest.TestCase):
    def test_ends_by_itself(self):
        self.assertEqual(N.watched([sys.executable, "-c", "pass"], 60), "")
        self.assertEqual(N.watched([sys.executable, "-c", f"raise SystemExit({N.KNOWN})"], 60), "")

    def test_a_crash_is_noted(self):
        self.assertEqual(N.watched([sys.executable, "-c", "raise SystemExit(1)"], 60),
                         "ended with code 1, cause not known")

    def test_time_limit_stops_what_it_started_too(self):
        with tempfile.TemporaryDirectory() as d:
            note = Path(d) / "pid"
            code = ("import subprocess, sys, time\n"
                    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                    f"open({str(note)!r}, 'w').write(str(p.pid))\n"
                    "time.sleep(600)")
            self.assertEqual(N.watched([sys.executable, "-c", code], 3), "stopped after 3 s")
            pid = int(note.read_text())
            for _ in range(50):
                if not alive(pid):
                    break
                time.sleep(0.1)
            self.assertFalse(alive(pid))

    def test_a_signal_is_not_called_a_lack_of_memory(self):
        end = N.watched([sys.executable, "-c", "import os; os.kill(os.getpid(), 9)"], 60)
        self.assertEqual(end, "ended by signal 9, cause not known")


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "receipt.json"

    def run_with(self, in_answers=None, in_times=None, end=""):
        """The exit code and the receipt, when a step of either part raises."""
        with contextlib.redirect_stdout(io.StringIO()):
            receipt = N.Receipt(self.path)
            try:
                with receipt.outcome("answers_verdict", "PASS"):
                    with receipt.step("one"):
                        pass
                    with receipt.step("two"):
                        if in_answers:
                            raise in_answers
                with receipt.outcome("times_verdict", "COMPLETE"):
                    with receipt.step("three"):
                        if in_times:
                            raise in_times
            except Exception:
                pass
            code = N.verdict(self.path, end)
        kept = json.loads(self.path.read_text())
        return code, kept["answers_verdict"], kept["times_verdict"], kept["stage"], [n for n, _ in kept["passed"]]

    def test_all_well(self):
        self.assertEqual(self.run_with(), (0, "PASS", "COMPLETE", None, ["one", "two", "three"]))

    def test_a_wrong_answer(self):
        for e in (C.Wrong("x"), ValueError("x"), G.Refused("x")):
            self.assertEqual(self.run_with(e), (1, "FAIL", "INCOMPLETE", "two", ["one"]))

    def test_a_driver_or_memory_error_is_not_a_wrong_answer(self):
        for e in (RuntimeError("CUDA driver error"), torch.cuda.OutOfMemoryError("x"), OSError("x")):
            self.assertEqual(self.run_with(e), (3, "INCOMPLETE", "INCOMPLETE", "two", ["one"]))

    def test_errors_while_timing(self):
        self.assertEqual(self.run_with(None, RuntimeError("x")),
                         (3, "PASS", "INCOMPLETE", "three", ["one", "two"]))
        self.assertEqual(self.run_with(None, C.Wrong("x")),
                         (1, "FAIL", "FAIL", "three", ["one", "two"]))

    def test_stopped_from_outside(self):
        with contextlib.redirect_stdout(io.StringIO()):
            receipt = N.Receipt(self.path)
            with receipt.step("one"):
                pass
            with contextlib.suppress(KeyboardInterrupt), receipt.step("two"):
                raise KeyboardInterrupt             # nothing is written after this
            self.assertEqual(N.verdict(self.path, "stopped after 5 s"), 3)
        kept = json.loads(self.path.read_text())
        self.assertEqual((kept["answers_verdict"], kept["stage"], kept["ended"], len(kept["passed"])),
                         ("INCOMPLETE", "two", "stopped after 5 s", 1))

    def test_a_crash_after_everything_passed(self):
        code, *verdicts, _, passed = self.run_with(end="ended by signal 11, cause not known")
        self.assertEqual((code, verdicts, len(passed)), (3, ["PASS", "COMPLETE"], 3))

    def last_step(self, report):
        """The kernel of all depths, when its own process reports this."""
        class Reading:
            rows = answers = torch.zeros((1, 1))

        args = N.arguments(["--cpu", "--full", "--out", str(self.path.parent)])
        with contextlib.redirect_stdout(io.StringIO()):
            receipt = N.Receipt(self.path)
            receipt.update(answers_verdict="PASS", times_verdict="COMPLETE")
            done = mock.Mock(returncode=0, stdout=json.dumps(report), stderr="")
            with mock.patch.object(N.subprocess, "run", return_value=done), \
                    mock.patch.object(N.G, "lower", return_value={}), contextlib.suppress(C.Wrong, RuntimeError):
                with receipt.outcome("all_depths_verdict", "PASS"), receipt.step("all depths"):
                    N.last(args, False, torch.device("cpu"), receipt, Reading)
            code = N.verdict(self.path, "")
        kept = json.loads(self.path.read_text())
        return (code, kept["answers_verdict"], kept["times_verdict"], kept["all_depths_verdict"],
                [n for n, _ in kept["passed"]])

    def test_all_depths_has_its_own_verdict(self):
        self.assertEqual(self.last_step({}), (0, "PASS", "COMPLETE", "PASS", ["all depths"]))
        self.assertEqual(self.last_step({"stopped": "x"}), (3, "PASS", "COMPLETE", "INCOMPLETE", []))
        self.assertEqual(self.last_step({"wrong": "x"}), (1, "FAIL", "COMPLETE", "FAIL", []))

    def test_no_card(self):
        args = N.arguments(["--out", str(self.path.parent)])
        with mock.patch.object(N.torch.cuda, "is_available", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(N.worker(args), N.KNOWN)
            self.assertEqual(N.verdict(self.path, ""), 3)
        kept = json.loads(self.path.read_text())
        self.assertEqual((kept["stage"], kept["stopped"]), ("the machine", "RuntimeError: no CUDA device"))

    def test_no_receipt_at_all(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(N.verdict(self.path, "ended by signal 11, cause not known"), 3)
        self.assertEqual(json.loads(self.path.read_text())["answers_verdict"], "INCOMPLETE")


class ArgumentTests(unittest.TestCase):
    def test_small_unless_asked(self):
        small, full = N.arguments([]), N.arguments(["--full", "--every", "3"])
        self.assertEqual((small.every, small.batches, small.all_depths), (20, [1, 1024], False))
        self.assertEqual((full.every, full.batches, full.all_depths), (3, list(C.BATCHES), True))

    def test_only_positive_numbers(self):
        for wrong in (["--every", "0"], ["--threads", "-1"], ["--batches", "1", "0"], ["--limit-s", "0"],
                      ["--every", "x"], ["--spoil", "counts only"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                N.arguments(wrong)


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = G.GrammarChart(options="[parse(false)]")
        said = ["the cat ran", "the cat", "", "the saw cut wood", "the giant saw cut wood", "the cat was chased",
                "the dog chased the sheep", "the dog chased the cat and ran", "the dog did not run", "cat the dog",
                "the cat ran to the store to buy milk", "the dog ran to buy milk"]
        codes = [c for c in G.encode([G.quoted(s) for s in said], "[]") if not isinstance(c, str)]
        rows = np.concatenate([np.zeros((len(codes), 1), np.int64), np.array(codes)], 1)
        cls.rows, cls.want = N.telling(rows, cls.chart.run_cpu(rows)[0])

    def check(self, spoil=None):
        class Kernel(N.StandIn):
            def launch(self, x, out, status, viol, bad, tables, n, stream):
                super().launch(x, out, status, viol, bad, tables, n, stream)
                if spoil:
                    spoil(n, out, status)

        return N.boundaries(C.Raw(self.chart, torch.device("cpu"), Kernel(self.chart), most=300),
                            self.rows, self.want, "test")

    def test_neighbours_differ(self):
        self.assertEqual(len(np.unique(self.want, axis=0)), len(self.want))
        self.assertEqual(len(self.want) % 2, 1)

    def test_a_good_kernel(self):
        self.assertEqual(self.check(), 2 * (1 + 127 + 128 + 129 + 299 + 300 + 301))

    def test_one_row_wrong_at_one_size(self):
        def moved(n, out, status):                  # the first row of the second block has its neighbour's answer
            if n == N.BLOCK + 1:
                out[N.BLOCK] = out[N.BLOCK - 1]

        def left(n, out, status):                   # the last row of a full launch keeps what was there
            if n == 300:
                out[n - 1] = left.before
            left.before = out[299].clone()

        def past(n, out, status):
            if n == N.BLOCK - 1:
                status[n] = 0

        left.before = torch.zeros(len(self.chart.rp.kernel_outputs))
        for spoil, says in ((moved, "129 rows"), (left, ""), (past, "past the last row")):
            with self.subTest(spoil.__name__), self.assertRaisesRegex(C.Wrong, says):
                self.check(spoil)


if __name__ == "__main__":
    unittest.main()

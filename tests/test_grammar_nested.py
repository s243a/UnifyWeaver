# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sentences inside sentences on the kernel, against ``parse_sentence/3``.

    python3 -m unittest tests/test_grammar_nested.py -v

``nested(true)`` lets a noun phrase have a clause, such as "the cat that chased
the dog", and that clause a noun phrase with a clause of its own. One launch
counts every depth. Whole results are compared: status, both counts, every tree
and its facts. The sentences come from ``tests/nested_grammar_cases.pl``, and
``tests/test_nested_grammar.pl`` holds the Prolog parser itself against
hand-written answers and a second parser.
"""

import collections
import concurrent.futures as cf
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "unifyweaver" / "targets"), str(ROOT / "tests")]

import test_grammar_chart as T  # noqa: E402
from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.ptx_rows import Refused  # noqa: E402

NESTED = "[nested(true)]"


def check_part(job):
    export, inputs, options = job
    chart = G.GrammarChart(export)
    answers = chart.parse_all(G.encode(inputs, options))
    out = chart.compare(inputs, answers, options)
    out["parses"] = sum(a[0][2] for a in answers if a)
    out["most"] = [max(a[0][c] for a in answers if a) for c in (2, 3)]
    return out


@unittest.skipIf(shutil.which("swipl") is None, "needs swipl")
class NestedGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["swipl", "tests/nested_grammar_cases.pl"], capture_output=True,
                              text=True, cwd=str(ROOT), check=True)
        cls.cases = {k: [G.quoted(s) for s in v] for k, v in json.loads(done.stdout).items()}
        cls.export = G.lower(NESTED)
        cls.chart = G.GrammarChart(cls.export)

    def whole_results(self, export, inputs, options=NESTED):
        """Every input gets SWI's result. Returns how often each status came
        up, the number of parses, and the most trees and derivations."""
        n = min(4, os.cpu_count() or 1)
        with T.fresh_processes() as pool:
            parts = list(pool.map(check_part, [(export, inputs[i::n], options) for i in range(n)]))
        self.assertEqual([w for p in parts for w in p["wrong"]][:3], [])
        self.assertEqual(sum(p["same"] for p in parts), len(inputs))
        statuses = collections.Counter()
        for p in parts:
            statuses.update(p["statuses"])
        return statuses, sum(p["parses"] for p in parts), np.max([p["most"] for p in parts], 0).tolist()

    def test_random_sentences(self):
        statuses, parses, most = self.whole_results(
            self.export, self.cases["answers"] + self.cases["random"])
        self.assertGreater(statuses["complete"], 2500)
        self.assertGreater(statuses["no_parse"], 1500)
        self.assertGreater(statuses["unsupported(purpose_without_motion)"], 50)
        self.assertGreater(parses, statuses["complete"])
        self.assertGreater(most[1], 8)

    def test_every_short_sentence(self):
        statuses, _, _ = self.whole_results(self.export, self.cases["short"][::3])
        self.assertGreater(statuses["complete"], 50)

    def test_flat_sentences_keep_their_answers(self):
        flat = T.load_cases()
        inputs = random.Random(3).sample([s for s in flat["sentences"] + flat["shapes"] if " that " not in s], 6000)
        self.whole_results(self.export, inputs)
        codes = G.encode(inputs)
        nested, before = self.chart.rows(codes)[1], G.GrammarChart().rows(codes)[1]
        np.testing.assert_array_equal(self.chart.run_cpu(nested)[0][:, :5],
                                      self.renamed(G.GrammarChart().run_cpu(before)[0][:, :5]))

    def renamed(self, answers):
        """The refusals of the flat grammar by their numbers in this one."""
        _, flat = G.rule_names()
        _, nested = G.rule_names(NESTED)
        self.assertEqual(nested, [r for r in flat if r != "relative_clause"])
        number = np.array([0] + [0 if r == "relative_clause" else 1 + i - flat[:i].count("relative_clause")
                                 for i, r in enumerate(flat)])
        return np.concatenate([answers[:, :4], number[answers[:, 4:5]]], axis=1)

    def test_words_with_several_readings(self):
        """Nouns that are singular, plural and mass at once, and words of
        several classes: more trees and derivations than the word table gives."""
        texts = [json.loads(s) for s in self.cases["random"][::3]]
        inputs = [G.quoted(s.replace("quad", "big")) for s in T.enrich(texts)]
        # An adjective with two readings on top could pass 2^24, and is refused.
        with self.assertRaisesRegex(Refused, "count_above"):
            G.lower(T.rich_words()[:-1] + ", nested(true)]")
        options = re.sub(r", lex\(quad, adjective\(\w+\)\)", "", T.rich_words())[:-1] + ", nested(true)]"
        statuses, _, most = self.whole_results(G.lower(options), inputs, options)
        self.assertGreater(statuses["complete"], 500)
        self.assertGreater(most[1], 16)

    def test_the_counting_kernel_agrees(self):
        counts = G.GrammarChart(options="[nested(true), parse(false)]")
        rows = self.chart.rows(G.encode(self.cases["random"][::4], NESTED))[1]
        np.testing.assert_array_equal(counts.run_cpu(rows)[0], self.chart.run_cpu(rows)[0][:, :5])
        self.assertLess(len(counts.export["case"]["ops"]), 0.4 * len(self.export["case"]["ops"]))

    def test_with_other_rules_left_out(self):
        options = "[nested(true), without([passive, coordination, second_sentence])]"
        self.whole_results(G.lower(options), self.cases["random"][::6], options)

    @unittest.skipIf(T.torch is None, "needs torch")
    def test_compiled_as_c(self):
        from wam_circuit_py.c_rows import CRows

        rp = self.chart.rp
        kernel = CRows(rp.prog, inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init,
                       tables=rp.host_tables)
        rows = self.chart.rows(G.encode(self.cases["random"][::10], NESTED))[1]
        rows[1::2, 0] = 1
        got, status = kernel.run(rows)
        self.assertFalse(status.any())
        np.testing.assert_array_equal(got[:, :-1], self.chart.run_cpu(rows)[0])

    def test_the_grammar_is_named(self):
        grammar = self.chart.grammar
        self.assertTrue(grammar["nested"])
        self.assertEqual(grammar["without"], [])
        text = self.cases["answers"][:1]
        answers = self.chart.parse_all(G.encode(text))
        self.assertTrue(self.chart.show(text, answers)[0].startswith("result(complete,"))
        with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
            self.chart.show(text, answers, "[]")
        self.assertEqual(G.lower("[nested(false)]"), G.lower())

    @unittest.skipIf(T.torch is None, "needs torch")
    def test_columns_of_facts_are_refused(self):
        """Their tables have one row per place in the tree, and a nested tree
        has no end of places. A reader for them comes later."""
        from wam_circuit_py.grammar_facts import FactReader

        with self.assertRaisesRegex(Refused, "no_tables_for_nested_phrases"):
            FactReader(self.export)


if __name__ == "__main__":
    unittest.main()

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


@unittest.skipIf(T.torch is None or shutil.which("swipl") is None, "needs torch and swipl")
class LevelReaderTests(unittest.TestCase):
    """Parses read one level at a time are the parses of the one-launch kernel,
    and one that is stopped early says so and can go on."""

    @classmethod
    def setUpClass(cls):
        from wam_circuit_py.grammar_levels import LevelReader

        done = subprocess.run(["swipl", "tests/nested_grammar_cases.pl"], capture_output=True,
                              text=True, cwd=str(ROOT), check=True)
        cls.cases = {k: [G.quoted(s) for s in v] for k, v in json.loads(done.stdout).items()}
        cls.chart = G.GrammarChart(options=NESTED)
        cls.reader = LevelReader()
        cls.inputs = cls.cases["answers"] + cls.cases["random"][:2000] + cls.cases["short"][::40]
        cls.rows = cls.every_k(cls.chart, G.encode(cls.inputs, NESTED))
        cls.want = cls.chart.run_cpu(cls.rows)[0]

    @staticmethod
    def every_k(chart, codes):
        """A row for each parse of each sentence, and one for each without."""
        _, rows = chart.rows(codes)
        many = np.maximum(chart.run_cpu(rows)[0][:, 2], 1)
        out = rows[np.repeat(np.arange(len(rows)), many)]
        out[:, 0] = np.concatenate([np.arange(n) for n in many])
        return out

    def test_every_parse_at_every_depth(self):
        reading = self.reader.start(self.rows)
        self.assertTrue(reading.finished)
        self.assertEqual(reading.names, self.chart.names)
        np.testing.assert_array_equal(reading.answers.numpy(), self.want)
        self.assertEqual(reading.passes, 6)             # the sentence, its phrases, and 4 clauses down

    def test_against_swi(self):
        got = self.reader.compare(self.inputs, self.reader.start(self.rows))
        self.assertEqual((got["wrong"], got["same"]), ([], len(self.inputs)))

    def test_stopping_and_going_on(self):
        tag = self.chart.names.index("tag_0")
        left = []
        for passes in range(1, 7):
            reading = self.reader.start(self.rows, passes)
            got, waiting = reading.answers.numpy().copy(), reading.unfinished().numpy()
            left.append(int(waiting.sum()))
            # The counts and the pattern are right from the first pass on.
            np.testing.assert_array_equal(got[:, :tag], self.want[:, :tag])
            np.testing.assert_array_equal(got[~waiting], self.want[~waiting])
            # Only words of waiting phrases are missing, and all others are right.
            hidden = np.zeros((len(got), 16), bool)
            p = reading.phrases
            for row, start, length in zip(p.row.tolist(), p.start.tolist(), p.length.tolist()):
                self.assertFalse(hidden[row, start:start + length].any())
                hidden[row, start:start + length] = True
            np.testing.assert_array_equal(got[:, tag:], np.where(hidden, 0, self.want[:, tag:]))
            self.assertTrue((got[waiting][:, 2] > 0).all())
            # From here on it ends as if it had never stopped.
            self.reader.go_on(reading, 1)
            self.reader.go_on(reading)
            np.testing.assert_array_equal(reading.answers.numpy(), self.want)
        self.assertEqual(left, sorted(left, reverse=True))
        self.assertGreater(left[3], 50)
        self.assertGreater(left[4], 0)
        self.assertEqual(left[5], 0)

    def test_an_unfinished_parse_is_never_shown_as_one(self):
        text = self.cases["answers"][:1]
        _, rows = self.chart.rows(G.encode(text, NESTED))
        reading = self.reader.start(rows, 2)
        self.assertTrue(reading.unfinished().all())
        for ask in (self.reader.show, self.reader.compare):
            with self.assertRaisesRegex(ValueError, "not read to the end"):
                ask(text, reading)
        with self.assertRaises(Exception):              # nor by those that know no readings
            self.chart.show(text, [reading.answers.tolist()])
        self.reader.go_on(reading)
        self.assertTrue(self.reader.show(text, reading)[0].startswith("result(complete,"))
        for wrong in (text * 2, []):
            with self.assertRaises(ValueError):
                self.reader.show(wrong, reading)

    def test_closed_phrases_in_another_order(self):
        order = np.random.default_rng(5)
        reading = self.reader.start(self.rows, 1)
        while not reading.finished:
            p = reading.phrases
            shuffled = T.torch.as_tensor(order.permutation(len(p)))
            for name in ("row", "start", "length", "kind", "k", "place"):
                setattr(p, name, getattr(p, name)[shuffled])
            self.reader.go_on(reading, 1)
        np.testing.assert_array_equal(reading.answers.numpy(), self.want)
        got = self.reader.compare(self.inputs, reading)         # trees and facts
        self.assertEqual((got["wrong"], got["same"]), ([], len(self.inputs)))

    def test_a_reading_belongs_to_its_grammar_and_words(self):
        from wam_circuit_py.grammar_levels import LevelReader

        # The same words with the same numbers, but cats are now also a verb.
        other = LevelReader("[nested(true), extra_words([lex(cats, verb(base, transitive, cat))])]")
        self.assertEqual(other.sentence.export["words"], self.reader.sentence.export["words"])
        self.assertEqual(other.grammar, self.reader.grammar)
        with self.assertRaisesRegex(Refused, "two_kernels_of_one_grammar"):
            LevelReader(exports=(self.reader.sentence.export, other.phrase.export))
        reading = self.reader.start(self.rows, 1)
        before = reading.answers.clone()
        with self.assertRaisesRegex(Refused, "reading_of_this_grammar"):
            other.go_on(reading)
        self.assertTrue((reading.answers == before).all() and reading.passes == 1)
        # Another reader made from the same things may go on.
        twin = LevelReader(exports=(self.reader.sentence.export, self.reader.phrase.export))
        np.testing.assert_array_equal(twin.go_on(reading).answers.numpy(), self.want)

    def test_the_callers_rows_may_change(self):
        rows = T.torch.as_tensor(self.rows.copy())
        reading = self.reader.start(rows, 1)
        rows[:] = 1
        np.testing.assert_array_equal(self.reader.go_on(reading).answers.numpy(), self.want)

    def test_phrases_that_do_not_fit(self):
        for name, change in {
            "row": lambda p, t: t + 10 ** 6, "start": lambda p, t: t - 16, "length": lambda p, t: t * 0,
            "kind": lambda p, t: t + 4, "k": lambda p, t: t + 64, "place": lambda p, t: t - 100,
        }.items():
            with self.subTest(name):
                reading = self.reader.start(self.rows, 1)
                before = reading.answers.clone()
                setattr(reading.phrases, name, change(reading.phrases, getattr(reading.phrases, name)))
                with self.assertRaises(ValueError):
                    self.reader.go_on(reading)
                self.assertTrue((reading.answers == before).all())
        reading = self.reader.start(self.rows, 1)               # the same phrase twice
        p = reading.phrases
        for name in ("row", "start", "length", "kind", "k", "place"):
            setattr(p, name, T.torch.cat([getattr(p, name), getattr(p, name)[:1]]))
        with self.assertRaises(ValueError):
            self.reader.go_on(reading)
        reading = self.reader.start(self.rows, 1)               # a parse that the phrase doesn't have
        reading.phrases.k += 50
        with self.assertRaisesRegex(ValueError, "level above"):
            self.reader.go_on(reading)
        with self.assertRaises(ValueError):
            self.reader.go_on(self.reader.start(self.rows, 1), -1)
        with self.assertRaises(TypeError):
            self.reader.start(self.rows.astype(np.float32))

    def test_words_with_several_readings(self):
        """A noun that is singular and plural is counted differently before
        "was" and in any other place: the kinds of phrases."""
        from wam_circuit_py.grammar_levels import LevelReader

        options = re.sub(r", lex\(quad, adjective\(\w+\)\)", "", T.rich_words())[:-1] + ", nested(true)]"
        reader, chart = LevelReader(options), G.GrammarChart(options=options)
        texts = [json.loads(s) for s in self.cases["random"][:2500]]
        rows = self.every_k(chart, G.encode([G.quoted(s.replace("quad", "big")) for s in T.enrich(texts)], options))
        reading = reader.start(rows, 1)
        self.assertGreater(len(set(reading.phrases.kind.tolist())), 2)
        np.testing.assert_array_equal(reader.go_on(reading).answers.numpy(), chart.run_cpu(rows)[0])

    def test_parse_numbers_that_are_none(self):
        rows = np.repeat(self.rows[:40], 4, axis=0)
        rows[:, 0] = np.tile([-1, 1000, 63, 7], 40)
        reading = self.reader.start(rows)
        np.testing.assert_array_equal(reading.answers.numpy(), self.chart.run_cpu(rows)[0])

    def test_adjectives_without_a_limit(self):
        from wam_circuit_py.grammar_levels import LevelReader

        rules = [r for r in G.rules() if not re.match(r"adjectives\(\[\w|unsupported\(too_many", r)]
        text = "\n".join([*rules, "adjectives([A | As]) --> adjective(A), adjectives(As)."])
        chart = G.GrammarChart(rules=text)
        rows = self.every_k(chart, G.encode([G.quoted(s) for s in (
            "some big big big big big big cats went to the big big big light", "the cat chased the big dog")]))
        reading = LevelReader("[]", rules=text).start(rows)
        np.testing.assert_array_equal(reading.answers.numpy(), chart.run_cpu(rows)[0])
        self.assertGreater(reading.passes, 6)

    @unittest.skipUnless(shutil.which("gcc") or shutil.which("clang"), "needs a C compiler")
    def test_compiled_as_c(self):
        from wam_circuit_py.grammar_levels import LevelReader

        reader = LevelReader(exports=(self.reader.sentence.export, self.reader.phrase.export), run=c_kernel)
        np.testing.assert_array_equal(reader.start(self.rows).answers.numpy(), self.want)

    def test_what_is_refused(self):
        from wam_circuit_py.grammar_levels import LevelReader

        with self.assertRaisesRegex(Refused, "one_level_without_nested_phrases"):
            G.lower("[one_level(sentence)]")
        with self.assertRaisesRegex(Refused, "one_level_with_more_words_than"):
            G.lower("[nested(true), max_words(32), one_level(phrase)]")
        with self.assertRaisesRegex(Refused, "one_level_without_parse"):
            G.lower("[nested(true), parse(false), one_level(phrase)]")
        a, b = self.reader.sentence.export, self.reader.phrase.export
        other = G.lower("[nested(true), without([passive]), one_level(phrase)]")
        for pair in ((a, other), (b, a), (a, self.chart.export)):
            with self.assertRaisesRegex(Refused, "two_kernels_of_one_grammar"):
                LevelReader(exports=pair)
        with self.assertRaises(ValueError):
            self.reader.start(self.rows[:1], 0)

    def test_the_kernels_are_small(self):
        ops = [len(c.export["case"]["ops"]) for c in (self.chart, self.reader.sentence, self.reader.phrase)]
        self.assertLess(ops[1] + ops[2], 0.65 * ops[0])


def c_kernel(chart):
    from wam_circuit_py.c_rows import CRows

    rp = chart.rp
    kernel = CRows(rp.prog, inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init, tables=rp.host_tables)

    def run(rows):
        out, status = kernel.run(rows.numpy())
        return (T.torch.as_tensor(np.rint(out[:, :-1]).astype(np.int64)), T.torch.zeros(len(rows), dtype=T.torch.int64),
                T.torch.as_tensor(status))

    return run


if __name__ == "__main__":
    unittest.main()

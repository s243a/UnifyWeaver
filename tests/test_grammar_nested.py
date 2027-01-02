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
    def test_the_flat_reader_of_facts_refuses(self):
        """Its tables have one row per place in the tree, and a nested tree
        has no end of places. ``NestedFactReader`` is the one for it."""
        from wam_circuit_py.grammar_facts import FactReader

        with self.assertRaisesRegex(Refused, "grammar_without_nested_phrases"):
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


def facts_part(job):
    exports, tables, inputs, options = job
    return read_facts(exports, tables, inputs, options)


def read_facts(exports, tables, inputs, options=NESTED, rules=None):
    """The facts of every parse of the inputs as columns, held against G1's
    for each K. Returns what differs, the number of parses, and the most
    entities and events that one has."""
    from wam_circuit_py.grammar_facts import NestedFactReader, facts_of
    from wam_circuit_py.grammar_levels import LevelReader

    levels = LevelReader(options, rules=rules, exports=exports)
    reader = NestedFactReader(levels, tables)
    first, reading, sentence = levels.every_parse(levels.sentence.rows(G.encode(inputs, options))[1])
    facts = reader(reading, sentence)
    answers = [[] for _ in inputs]
    for s, a in zip(sentence.tolist(), reading.answers.tolist()):
        answers[s].append(a)
    some = [i for i, a in enumerate(answers) if a]
    want = [f for fs in facts_of([inputs[i] for i in some], [answers[i] for i in some], options, rules,
                                 levels.sentence.export) for f in fs]
    got = reader.terms(facts)
    wrong = [f"{inputs[s]}: got {g}, want {w}" for s, g, w in zip(sentence.tolist(), got, want)
             if sorted(g, key=repr) != sorted(w, key=repr)]
    if not len(got) == len(want) == int(first[:, 2].sum()):
        wrong.append("a parse is missing")
    return wrong, len(got), int((facts.entity > 0).sum(1).max()), int((facts.event > 0).sum(1).max())


@unittest.skipIf(T.torch is None or shutil.which("swipl") is None, "needs torch and swipl")
class NestedFactTests(unittest.TestCase):
    """Who did what in sentences inside sentences, without a tree: the facts
    that ``bounded_grammar.pl`` writes down, for every parse."""

    @classmethod
    def setUpClass(cls):
        from wam_circuit_py.grammar_facts import NestedFactReader
        from wam_circuit_py.grammar_levels import LevelReader

        done = subprocess.run(["swipl", "tests/nested_grammar_cases.pl"], capture_output=True,
                              text=True, cwd=str(ROOT), check=True)
        cls.cases = {k: [G.quoted(s) for s in v] for k, v in json.loads(done.stdout).items()}
        cls.levels = LevelReader()
        cls.exports = (cls.levels.sentence.export, cls.levels.phrase.export)
        cls.tables = G._swipl("facts_tables", {"options": NESTED})
        cls.reader = NestedFactReader(cls.levels, cls.tables)

    def all_facts(self, inputs, options=NESTED, exports=None, tables=None):
        n = min(4, os.cpu_count() or 1)
        with T.fresh_processes() as pool:
            parts = list(pool.map(facts_part, [(exports or self.exports, tables or self.tables, inputs[i::n], options)
                                               for i in range(n)]))
        self.assertEqual([w for p in parts for w in p[0]][:2], [])
        return sum(p[1] for p in parts), max(p[2] for p in parts), max(p[3] for p in parts)

    def test_every_fact_of_nested_sentences(self):
        parses, _, _ = self.all_facts(self.cases["answers"] + self.cases["random"] + self.cases["short"][::3])
        self.assertGreater(parses, 4000)

    def test_every_fact_of_flat_sentences(self):
        flat = T.load_cases()
        some = random.Random(4).sample([s for s in flat["sentences"] + flat["shapes"] if " that " not in s], 20000)
        counts = G.GrammarChart(options="[parse(false)]")       # few of them have a parse
        has = counts.run_cpu(counts.rows(G.encode(some))[1])[0][:, 2] > 0
        self.assertGreater(self.all_facts([s for s, yes in zip(some, has) if yes])[0], 800)

    def test_words_with_several_readings(self):
        from wam_circuit_py.grammar_levels import LevelReader

        options = re.sub(r", lex\(quad, adjective\(\w+\)\)", "", T.rich_words())[:-1] + ", nested(true)]"
        levels = LevelReader(options)
        texts = [json.loads(s) for s in self.cases["random"][::3]]
        parses, _, _ = self.all_facts([G.quoted(s.replace("quad", "big")) for s in T.enrich(texts)], options,
                                      (levels.sentence.export, levels.phrase.export),
                                      G._swipl("facts_tables", {"options": options}))
        self.assertGreater(parses, 700)

    def test_with_other_rules_left_out(self):
        options = "[nested(true), without([passive, coordination, second_sentence])]"
        wrong, parses, _, _ = read_facts(None, None, self.cases["random"][::6], options)
        self.assertEqual(wrong[:2], [])
        self.assertGreater(parses, 300)

    def test_the_fullest_sentences(self):
        """The columns are as wide as 16 words can need, and no wider."""
        wrong, _, entities, events = read_facts(self.exports, self.tables, [G.quoted(s) for s in (
            "cats cats that dogs that cats that dogs that cats chased chased chased chased went to dogs",
            "cats that chased cats that chased cats that chased cats that chased cats chased dogs",
            "cats that chased cats that chased cats that chased cats went to dogs to buy cats")])
        self.assertEqual(wrong, [])
        self.assertEqual((entities, events), (self.reader.entities, self.reader.events))
        self.assertEqual((entities, events), (6, 5))

    def rows(self, texts):
        return T.torch.as_tensor(self.levels.sentence.rows(G.encode([G.quoted(s) for s in texts], NESTED))[1])

    def test_a_described_event_is_not_asserted(self):
        _, facts = self.reader.every_parse(self.rows(
            ["the cat that chased the dog went to the store", "the cat chased the dog"]))
        chase = facts.event == self.reader.lemma("chase")
        asserted = self.reader.asserted(facts)
        self.assertEqual((chase & asserted).any(1).tolist(), [False, True])
        cat = facts.role_entity(self.reader.roles.index("agent")) == self.reader.lemma("cat")
        self.assertEqual((chase & cat).any(1).tolist(), [True, True])
        self.assertEqual(facts.describes[0].tolist()[:2], [0, 1])
        # Going is asserted; what the clause tells and what it is for are not.
        _, facts = self.reader.every_parse(self.rows(
            ["the cat that went to the store to buy the milk chased the dog"]))
        for name, mode, yes in ("chase", "asserted", True), ("go", "described", False), ("buy", "intended", False):
            here = facts.event == self.reader.lemma(name)
            self.assertEqual(here.sum().item(), 1)
            self.assertEqual(self.reader.modes[facts.event_mode[here].item()], mode)
            self.assertEqual(self.reader.asserted(facts)[here].item(), yes)
        self.assertEqual(self.reader.asserted(facts).sum().item(), 1)       # and no empty column

    def test_all_at_once_is_one_by_one(self):
        some = self.levels.sentence.rows(G.encode(self.cases["random"][:1500], NESTED))[1]
        first, facts = self.reader.every_parse(T.torch.as_tensor(some))
        rows = T.torch.as_tensor(some)[facts.sentence]
        rows[:, 0] = facts.k
        reading = self.levels.start(rows, 1)
        order = np.random.default_rng(3)
        while not reading.finished:                     # the closed phrases in any order
            p = reading.phrases
            shuffled = T.torch.as_tensor(order.permutation(len(p)))
            for name in ("row", "start", "length", "kind", "k", "place"):
                setattr(p, name, getattr(p, name)[shuffled])
            self.levels.go_on(reading, 1)
        again = self.reader(reading, facts.sentence)
        for name, column in vars(facts).items():
            self.assertTrue(T.torch.equal(column, getattr(again, name)), name)
        self.assertEqual(first[:, 2].tolist(), T.torch.bincount(facts.sentence, minlength=len(some)).tolist())

    def test_rows_without_a_parse(self):
        rows = self.rows(["the cat that chased the dog", "the cat chased the dog that saw the light"])
        facts = self.reader(self.levels.start(rows))
        self.assertEqual(self.reader.terms(facts)[0], [])
        self.assertEqual(facts.trees.tolist(), [0, 1])
        self.assertEqual(self.reader.terms(self.reader(self.levels.start(rows[:0]))), [])
        first, facts = self.reader.every_parse(rows[:1])
        self.assertEqual((len(first), len(facts)), (1, 0))

    def test_rows_and_counts_are_checked_before_use(self):
        good = self.rows(["the cat chased the dog"])
        for bad in (good.float(), good[:, :-1], good[0], good > 0):
            for ask in (self.levels.start, self.levels.every_parse, self.reader.every_parse):
                with self.assertRaises(TypeError):
                    ask(bad)
        from wam_circuit_py.grammar_levels import LevelReader

        for wrong in (1.5, float("nan"), float("inf")):
            def run(chart, wrong=wrong):
                def op(rows):
                    out, bad, status = (T.torch.as_tensor(t) for t in chart.run_cpu(rows.numpy()))
                    out = out.double()
                    out[:, 2] = wrong
                    return out, bad, status
                return op
            with self.assertRaisesRegex(ValueError, "isn't whole"):
                LevelReader(exports=self.exports, run=run).every_parse(good)

    def test_the_first_verb_names_the_form(self):
        """Also where the place of a later verb is the first one's in another
        form. The repository's rules don't do that."""
        from wam_circuit_py.grammar_facts import NestedFactReader

        changed = json.loads(json.dumps(self.tables))
        forms = changed["phrases"]["forms"]
        two = next(f for f in forms if len(f["events"]) == 2)
        later = max(i for i, (kind, who) in enumerate(changed["phrases"]["places"], 1) if who == "e2")
        forms.append(dict(forms[1], anchor=later, events=["asserted"]))
        self.assertGreater(later, two["anchor"])
        rows = self.rows(["the cat that went to the store to buy the milk chased the dog"])
        want = self.reader.terms(self.reader.every_parse(rows)[1])
        reader = NestedFactReader(self.levels, changed)
        self.assertEqual(reader.terms(reader.every_parse(rows)[1]), want)

    def test_readings_that_were_changed(self):
        texts = ["the cat that chased the dog went to the store", "the dog that the cat chased went to the store",
                 "the cat chased the dog that saw the light"]
        rows = self.rows(texts)
        length = rows[:, 1].tolist()

        def refused(change):
            reading = self.levels.start(rows)
            change(reading)
            with self.assertRaises(ValueError):
                self.reader(reading)

        def moved(name, i, value):
            def change(reading):
                column = getattr(reading.opened, name)
                column[i] = value(column[i]) if callable(value) else value
            return change

        opened = self.levels.start(rows).opened
        self.assertEqual(opened.row.tolist(), [0, 0, 1, 1, 2, 2, 0, 1, 2])
        for i in range(len(opened)):
            r = int(opened.row[i])
            for change in (moved("row", i, (r + 1) % 3), moved("row", i, -1), moved("row", i, 3),
                           moved("start", i, -1), moved("start", i, length[r]), moved("length", i, 0),
                           moved("length", i, 16), moved("place", i, lambda t: t + 50)):
                refused(change)

        def swap(reading):              # inner phrases of two sentences, so that each still has one
            reading.opened.row[[6, 7]] = reading.opened.row[[7, 6]]
        refused(swap)

        def turned(reading):            # an inner phrase before the one around it
            for f in vars(reading.opened):
                setattr(reading.opened, f, getattr(reading.opened, f).flip(0))
        refused(turned)

        def shorter(reading):
            reading.opened.k = reading.opened.k[:-1]
        refused(shorter)

        def headless(reading):          # the noun of the first phrase
            reading.answers[0, self.levels.names.index("tag_1")] = 0
        refused(headless)

        def two_heads(reading):
            at = self.levels.names.index("tag_0")
            reading.answers[0, at] = reading.answers[0, at + 1]
        refused(two_heads)

    def test_what_is_refused(self):
        from wam_circuit_py.grammar_facts import NestedFactReader
        from wam_circuit_py.grammar_levels import LevelReader

        rows = self.rows(["the cat that chased the dog that saw the light went to the store"])
        reading = self.levels.start(rows, 2)
        with self.assertRaisesRegex(ValueError, "not read to the end"):
            self.reader(reading)
        self.levels.go_on(reading)
        self.assertEqual(len(self.reader(reading)), 1)
        # Other words with the same rules, in the tables and in the reading.
        words = "[nested(true), extra_words([lex(cats, verb(base, transitive, cat))])]"
        with self.assertRaisesRegex(Refused, "grammar_and_words_of_the_kernels"):
            NestedFactReader(self.levels, G._swipl("facts_tables", {"options": words}))
        other = NestedFactReader(LevelReader(words))
        with self.assertRaisesRegex(Refused, "reading_of_this_grammar"):
            other(reading)
        # A phrase that holds itself and isn't about one entity.
        rules = [r for r in G.rules() if not re.match(r"adjectives\(\[\w|unsupported\(too_many", r)]
        text = "\n".join([*rules, "adjectives([A | As]) --> adjective(A), adjectives(As)."])
        with self.assertRaisesRegex(Refused, "chart_grammar"):
            NestedFactReader(LevelReader("[]", rules=text))

    def test_every_entry_of_the_tables_matters(self):
        """Change any one entry, and some parse has the wrong facts."""
        from wam_circuit_py.grammar_facts import NestedFactReader

        inputs = self.cases["answers"] + self.cases["random"][:1500]
        first, reading, sentence = self.levels.every_parse(
            self.levels.sentence.rows(G.encode(inputs, NESTED))[1])
        want = self.reader.terms(self.reader(reading, sentence))        # held against G1 above
        patterns, forms = self.tables["patterns"], self.tables["phrases"]["forms"]

        def changes():
            for at, some in [(("patterns", c, "places"), p["places"]) for c, p in enumerate(patterns)] \
                    + [(("phrases", "places"), self.tables["phrases"]["places"])]:
                for i, (kind, who) in enumerate(some):
                    if kind:
                        yield (*at, i, 0), "noun"
                        yield (*at, i, 0), "adjective"
                        yield (*at, i, 1), "x"
                        yield (*at, i, 1), "e1"
                        yield (*at, i, 1), "e2"
            for at, f in [(("patterns", c), p) for c, p in enumerate(patterns)] \
                    + [(("phrases", "forms", c), f) for c, f in enumerate(forms)]:
                yield (*at, "slots"), f["slots"] + 1
                for i in range(len(f["events"])):
                    for mode in ("asserted", "described", "intended"):
                        yield (*at, "events", i), mode
                for i in range(len(f["roles"])):
                    for who in ("x", "s1", "s2"):
                        yield (*at, "roles", i, 2), who
                    yield (*at, "roles", i, 1), "agent"
                if f["purposes"]:
                    yield (*at, "purposes"), []
                if f["describes"]:
                    yield (*at, "describes"), None

        tried = 0
        for path, value in changes():
            changed = json.loads(json.dumps(self.tables))
            at = changed
            for step in path[:-1]:
                at = at[step]
            if at[path[-1]] == value:
                continue
            at[path[-1]] = value
            tried += 1
            try:
                reader = NestedFactReader(self.levels, changed)
                same = reader.terms(reader(reading, sentence)) == want
            except (ValueError, IndexError, RuntimeError):
                same = False
            self.assertFalse(same, f"{path} = {value} goes unnoticed")
        self.assertGreater(tried, 150)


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

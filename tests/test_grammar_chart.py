# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The bounded grammar's GPU kernel against SWI-Prolog (step G3).

The kernel's instruction list runs on the CPU, with PTX's rules
(``ptx_batch_sim``). Its answers are decoded to the terms that G1's
``parse_sentence/3`` gives, every parse included, and compared whole. What is
held here:

* G1's 102 fixtures and the 42,214 sentences of its brute-force test;
* every pattern and refused construction with every noun phrase shape,
  sentences spliced from two others, and words that stop a sentence;
* a word table where one word can be singular, plural and mass at once, so
  that counting trees and counting derivations really differ;
* parse numbers outside the range, words after the end, numbers that are no
  word, and lengths outside 0 to 16;
* a changed rule, which must change the kernel and SWI's answers alike;
* grammars that the chart would get wrong, which must be refused;
* planted mistakes, which must be caught.

No GPU here: ``examples/ptx_rows/gpu_check_grammar.py`` repeats the
comparison on one.
"""

import concurrent.futures as cf
import copy
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.ptx_codegen import simulate_row  # noqa: E402
from wam_circuit_py.ptx_rows import Refused, RowPredicate  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

HAVE_SWIPL = shutil.which("swipl") is not None
SHAPES = ["singular, count", "plural, count", "singular, mass"]
NOUNS = ("cat cats dog dogs sheep giant giants store stores smoke smokes light lights "
         "saw saws axe axes axis wood milk").split()


def rich_words():
    """A noun for every set of number and mass readings, a *be* that is
    singular and plural, and an adjective with two dictionary forms."""
    rows = [f"lex(n{m}, noun(n{m}, {SHAPES[i]}))"
            for m in range(1, 8) for i in range(3) if m >> i & 1]
    rows += ["lex(wuz, function(be_past(singular)))", "lex(wuz, function(be_past(plural)))"]
    rows += [f"lex(quad, adjective(quad{i}))" for i in range(2)]
    return f"[max_rank(128), extra_words([{', '.join(rows)}])]"


def enrich(sentences, seed=3):
    r = random.Random(seed)
    adjectives = ("cool", "old", "big", "gray", "grey")

    def swap(w):
        if w in NOUNS and r.random() < 0.6:
            return f"n{r.randint(1, 7)}"
        if w in ("was", "were") and r.random() < 0.5:
            return "wuz"
        if w in adjectives and r.random() < 0.6:
            return "quad"
        return w

    return [" ".join(swap(w) for w in s.split()) for s in sentences]


def splice(sentences, count, seed=7):
    """The start of one sentence and the end of another."""
    r = random.Random(seed)
    pool = [s.split() for s in sentences if s.split()]
    out = []
    while len(out) < count:
        a, b = r.choice(pool), r.choice(pool)
        words = a[:r.randint(0, len(a))] + b[r.randint(0, len(b)):]
        if 0 < len(words) <= 16:
            out.append(" ".join(words))
    return out


def load_cases():
    """What ``tests/grammar_chart_cases.pl`` writes."""
    done = subprocess.run(["swipl", "tests/grammar_chart_cases.pl"], capture_output=True,
                          text=True, cwd=str(ROOT), check=True)
    return json.loads(done.stdout)


def input_sets(cases):
    """``{name: [(options, inputs), ...]}``, inputs as Prolog text. The GPU
    check uses the same ones."""
    plain = [json.loads(s) for s in cases["sentences"][-3000:]]
    fixtures = {}
    for f in cases["fixtures"]:
        fixtures.setdefault(f["options"], []).append(f["input"])
    # Up to 64 trees and 1,728 derivations.
    nouns = [" ".join(f"{det} {adj} n{m}".split()) for m in (1, 2, 4, 7)
             for det in ("the", "some", "") for adj in ("", "quad", "quad quad")]
    r = random.Random(5)
    dense = [f"{r.choice(nouns)} went to {r.choice(nouns)} to buy {r.choice(nouns)}"
             for _ in range(300)]
    several = enrich(plain + [json.loads(s) for s in cases["shapes"][::2]] + splice(plain, 3000))
    return {
        "fixtures": list(fixtures.items()),
        "brute force": [("[]", cases["sentences"])],
        "shapes and splices": [("[]", cases["shapes"] + [G.quoted(s) for s in splice(plain, 12000)])],
        "words with several numbers": [(rich_words(), [G.quoted(s) for s in several + dense])],
        "words that stop a sentence": [(cases["new_words"], cases["with_new_words"])],
    }


def check_part(job):
    export, inputs, options = job
    chart = G.GrammarChart(export)
    answers = chart.parse_all(G.encode(inputs, options))
    return G.compare(inputs, answers, options)


def change(ops, rng):
    """One planted mistake: a wrong sign, term, comparison or table."""
    while True:
        op = rng.choice(ops)
        if op["op"] == "affine" and op["terms"]:
            if rng.random() < 0.5:
                op["terms"].pop(rng.randrange(len(op["terms"])))
            else:
                rng.choice(op["terms"])["w"] += 1
            return op
        if op["op"] == "boolean":
            expr = op["expr"]
            while isinstance(expr["args"][-1], dict):
                expr = expr["args"][-1]
            expr["op"] = {"lt": "le", "ge": "gt", "gt": "ge", "eq": "ge", "and": "or"}[expr["op"]]
            return op
        if op["op"] == "reglu":
            op["gate"] = op["val"]
            return op


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class GrammarChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()
        cls.sets = input_sets(cls.cases)
        cls.export = G.lower()
        cls.chart = G.GrammarChart(cls.export)
        cls.random = cls.cases["sentences"][-3000:]
        cls.plain = [json.loads(s) for s in cls.random]

    def hold(self, inputs, options="[]", export=None):
        """Every input's whole result, in a few processes. Returns how often
        each status came up."""
        export = export or (self.export if options == "[]" else G.lower(options))
        n = min(4, os.cpu_count() or 1)
        with cf.ProcessPoolExecutor(n) as pool:
            parts = list(pool.map(check_part, [(export, inputs[i::n], options) for i in range(n)]))
        wrong = [w for p in parts for w in p["wrong"]]
        self.assertEqual(wrong[:3], [])
        self.assertEqual(sum(p["same"] for p in parts), len(inputs))
        seen = {}
        for p in parts:
            for name, count in p["statuses"].items():
                seen[name] = seen.get(name, 0) + count
        return seen

    # -- the same answers ------------------------------------------------
    def test_fixtures(self):
        groups = self.sets["fixtures"]
        self.assertEqual(sum(len(inputs) for _, inputs in groups), 102)

        def run(group):
            options, inputs = group
            chart = G.GrammarChart(options=options)
            return G.compare(inputs, chart.parse_all(G.encode(inputs, options)), options)

        with cf.ThreadPoolExecutor(4) as pool:
            for (options, inputs), got in zip(groups, pool.map(run, groups)):
                self.assertEqual((options, got["wrong"], got["same"]), (options, [], len(inputs)))

    def hold_set(self, name):
        (options, inputs), = self.sets[name]
        return self.hold(inputs, options)

    def test_every_brute_force_sentence(self):
        seen = self.hold_set("brute force")
        self.assertEqual(sum(seen.values()), 42214)
        self.assertEqual(len([s for s in seen if s.startswith("unsupported")]), 11)

    def test_every_shape_and_spliced_sentences(self):
        self.hold_set("shapes and splices")

    def test_words_with_several_numbers(self):
        seen = self.hold_set("words with several numbers")
        self.assertGreater(seen.get("incomplete(cap)", 0), 10)       # more than 16 trees

    def test_words_that_stop_a_sentence(self):
        seen = self.hold_set("words that stop a sentence")
        for status in ("oov(zebra)", "invalid_candidate", "incomplete(cap)", "incomplete(length)"):
            self.assertGreater(seen.get(status, 0), 10, status)

    def test_one_tree_two_derivations(self):
        def counts(text):
            answer = self.chart.parse_all(G.encode([G.quoted(text)]))[0]
            return answer[0][2:4], len(answer)

        self.assertEqual(counts("the dog chased the sheep"), ([1, 2], 1))
        self.assertEqual(counts("the sheep was chased by the dog"), ([1, 1], 1))
        self.assertEqual(counts("the sheep were chased by the sheep"), ([1, 2], 1))
        self.assertEqual(counts("the giant saw cut wood"), ([2, 2], 2))
        self.assertEqual(counts("the axes cut the sheep"), ([2, 4], 2))

    # -- the edges of a row ----------------------------------------------
    def some_rows(self, count=400):
        codes = G.encode(self.random[:count] + [G.quoted("the axes cut the axes"), G.quoted("")])
        return self.chart.rows(codes)[1]

    def test_counts_only_agrees(self):
        small = G.GrammarChart(options="[parse(false)]")
        self.assertEqual(small.names, self.chart.names[:5])
        self.assertLess(len(small.export["case"]["ops"]), len(self.export["case"]["ops"]))
        _, rows = self.chart.rows(G.encode(self.random + self.cases["shapes"]))
        np.testing.assert_array_equal(small.run_cpu(rows)[0], self.chart.run_cpu(rows)[0][:, :5])

    def test_parse_number_out_of_range(self):
        rows = self.some_rows()
        base = self.chart.run_cpu(rows)[0]
        trees = base[:, 2]
        self.assertGreater(int(trees.max()), 3)
        for k in (trees, trees + 1, np.full_like(trees, -1), np.full_like(trees, 64),
                  np.full_like(trees, 2 ** 24)):
            asked = rows.copy()
            asked[:, 0] = k
            out, bad, status = self.chart.run_cpu(asked)
            self.assertFalse(bad.any() or status.any())
            # The sentence's own answer stands, and no parse is made up.
            np.testing.assert_array_equal(out[:, :5], base[:, :5])
            self.assertFalse(out[:, 5:].any())
        asked = rows[trees > 0].copy()
        asked[:, 0] = trees[trees > 0] - 1
        self.assertTrue((self.chart.run_cpu(asked)[0][:, 5] > 0).all())

    def test_words_after_the_end_change_nothing(self):
        rows = self.some_rows()
        junk = rows.copy()
        r = np.random.default_rng(1)
        past = np.arange(16)[None, :] >= rows[:, 1:2]
        junk[:, 2:][past] = r.integers(1, 129, size=int(past.sum()))
        np.testing.assert_array_equal(self.chart.run_cpu(junk)[0], self.chart.run_cpu(rows)[0])

    def test_lengths_and_word_numbers_outside_their_range(self):
        row = self.chart.rows(G.encode([G.quoted("the cat chased the dog")]))[1][0]

        def run(**changes):
            r = row.copy()
            for at, v in changes.items():
                r[int(at[1:])] = v
            out, bad, status = self.chart.run_cpu(r[None])
            return out[0, :5].tolist(), int(bad[0]), int(status[0])

        self.assertEqual(run(), ([0, 0, 1, 1, 0], 0, 0))
        codes = {name: code for name, code in self.export["statuses"]}
        self.assertEqual(run(_1=17)[0][:2], [codes["incomplete(length)"], 0])
        self.assertEqual(run(_1=2 ** 24)[0][:2], [codes["incomplete(length)"], 0])
        self.assertEqual(run(_1=-1)[0][:2], [codes["malformed"], 0])
        self.assertEqual(run(_1=0)[0], [codes["no_parse"], 0, 0, 0, 0])
        self.assertEqual(run(_1=6)[0][:2], [codes["malformed"], 5])   # no word there
        self.assertEqual(run(_4=2)[0][:2], [codes["oov"], 2])
        for wrong in (0, -3, 129, 2 ** 40):
            self.assertEqual(run(_5=wrong), ([0] * 5, 6, 0))          # input 6 is no word

    # -- words are tables, rules are code --------------------------------
    def test_a_new_word_keeps_the_kernel(self):
        options = "[extra_words([lex(bat, noun(bat, singular, count)), " \
                  "lex(duck, noun(duck, singular, count)), lex(duck, verb(duck, base, transitive))])]"
        grown = G.GrammarChart(options=options)
        self.assertEqual(grown.ptx, self.chart.ptx)
        self.assertNotEqual(grown.rp.host_tables, self.chart.rp.host_tables)
        texts = ["the bat saw a duck", "the bat went to the store to duck the bat"]
        self.assertEqual(self.hold([G.quoted(t) for t in texts], options, grown.export),
                         {"complete": 2})

    def test_the_rules_as_text_give_the_same_kernel(self):
        self.assertEqual(G.GrammarChart(rules="\n".join(G.rules())).ptx, self.chart.ptx)

    def test_a_changed_rule_changes_both(self):
        # The passive no longer looks at number.
        rules = G.rules()
        at = next(i for i, r in enumerate(rules) if r.startswith("sentence(passive"))
        rules[at] = re.sub(r"be_past\(\w+\)", "be_past(_)", rules[at])
        text = "\n".join(rules)
        self.assertNotEqual(rules, G.rules())
        inputs = [G.quoted(s) for s in
                  ["the dogs was chased by the cat", "the dog was chased by the cat",
                   "the sheep was chased by the axes"] + self.plain[::3]]
        chart = G.GrammarChart(rules=text)
        answers = chart.parse_all(G.encode(inputs))
        self.assertEqual(G.compare(inputs, answers, rules=text)["wrong"], [])
        self.assertEqual(answers[0][0][0], 0)                          # complete now
        self.assertEqual(self.chart.parse_all(G.encode(inputs[:1]))[0][0][2], 0)
        self.assertNotEqual(G.compare(inputs, answers)["wrong"], [])   # not G1's any more

    def test_refused_grammars(self):
        rules = G.rules()
        noun = next(r for r in rules if r.startswith("noun("))
        adjective = next(r for r in rules if r.startswith("adjective("))
        np_rule = next(r for r in rules if r.startswith("np("))
        whole = "\n".join(rules)
        for reason, text in {
            # One tree from two rules: the count of trees would be too high.
            "two_clauses_one_tree": whole + "\n" + np_rule,
            # Rules that look at the word itself, or tie two words together.
            "unknown_shape": whole + "\nsentence(transitive(V, np(none, [], noun(I, W, cat)), P)) -->"
                             " noun(noun(I, W, cat), _, _), verb(past, transitive, V), np(P, _).",
            "looks_inside_a_word": whole.replace(noun, noun.replace("word(A, B,", "word(A, cat,")
                                                 .replace("noun(A, B, C)", "noun(A, cat, C)")),
            # A tree that forgets where its word was.
            "word_without_position": whole.replace(
                adjective, "adjective(adj(0, W, L)) --> word(_, W, adjective(L))."),
            # Not a plain sequence of rules, words and known tests.
            "body": whole + "\nsentence(motion(a, b, c)) --> \\+ np(_, _).",
            "test": whole + "\nsentence(motion(a, b, c)) --> np(_, _), {foo}.",
            # A rule that never uses up a word.
            "endless_rule": whole + "\nunsupported(loop) --> loop.\nloop --> loop.\n"
                            "loop --> function(stop).",
            "recursive_tree": "\n".join(r for r in rules if not re.match(r"adjectives\(\[\w", r))
                              + "\nadjectives([A | As]) --> adjective(A), adjectives(As).",
        }.items():
            with self.subTest(reason):
                with self.assertRaises(Refused) as caught:
                    G.lower(rules=text)
                self.assertIn(reason, str(caught.exception))

    def test_a_count_that_may_not_be_exact_is_refused(self):
        rows = [f"lex(w, {c})" for c in
                [f"noun(w{i}, {s})" for i in range(2) for s in SHAPES[:2]]]
        rows += [f"lex(x, adjective(x{i}))" for i in range(4)]
        rows += [f"lex(y{f}, verb(y{i}, {f}, {t}))" for i in range(4)
                 for f, t in (("past", "motion"), ("base", "transitive"))]
        with self.assertRaises(Refused) as caught:
            G.lower(f"[extra_words([{', '.join(rows)}])]")
        self.assertIn("count_above(16777216)", str(caught.exception))

    # -- would a mistake be seen? ----------------------------------------
    def test_planted_mistakes_are_caught(self):
        inputs = self.random[::4] + self.cases["shapes"][::9] + \
            [G.quoted("the axes cut the axes"), G.quoted("the big axes went to the axes to cut the axes")]
        codes = G.encode(inputs)
        kept, first = self.chart.rows(codes)
        trees = self.chart.run_cpu(first)[0][:, 2]
        rows = np.concatenate([first] + [np.concatenate(
            [np.full((int((trees > k).sum()), 1), k), first[trees > k][:, 1:]], axis=1)
            for k in range(1, int(trees.max()))])
        want = self.chart.run_cpu(rows)[0]
        caught = 0
        rng = random.Random(4)
        for _ in range(24):
            export = copy.deepcopy(self.export)
            change(export["case"]["ops"][:-3], rng)
            out, _bad, status = G.GrammarChart(export).run_cpu(rows)
            caught += bool(status.any() or (out != want).any())
        # Some changes make no difference to any answer, such as 2 for 1 in a
        # number that is only compared with 0.
        self.assertGreaterEqual(caught, 12)

    def test_the_comparison_sees_wrong_answers(self):
        inputs = [G.quoted("the axes cut the axes")]
        right = self.chart.parse_all(G.encode(inputs))
        self.assertEqual(G.compare(inputs, right)["same"], 1)
        twice = [[right[0][0], right[0][1], right[0][1], right[0][3]]]     # a tree twice
        short = [right[0][:3]]                                             # one missing
        for answers in (twice, short):
            with self.assertRaises(RuntimeError):
                G.compare(inputs, answers)
        for column in (0, 3, 6):                          # status, derivations, first word
            wrong = copy.deepcopy(right)
            wrong[0][0][column] += 1
            try:
                self.assertEqual(G.compare(inputs, wrong)["same"], 0)
            except RuntimeError:
                pass

    # -- the kernel itself -----------------------------------------------
    def test_batch_simulator_agrees_with_the_row_simulator(self):
        rows = self.some_rows(12)
        rows[:, 0] = np.arange(len(rows)) % 3
        for paranoid in (False, True):
            rp = RowPredicate(self.export, paranoid=paranoid)
            chart = G.GrammarChart(self.export, paranoid=paranoid)
            out, _bad, status = chart.run_cpu(rows)
            for i, row in enumerate(rows.tolist()):
                vals, st, _v, _b = simulate_row(
                    rp.prog, inputs=dict(zip(rp.kernel_inputs, map(float, row))),
                    outputs=rp.kernel_outputs, init=rp.init, tables=rp.host_tables)
                self.assertEqual((vals[:-1], st), (out[i].tolist(), int(status[i])))

    @unittest.skipIf(torch is None, "needs torch")
    def test_torch_op_on_the_cpu(self):
        rows = self.some_rows(6)
        x = torch.tensor(rows)
        out, bad, status = self.chart.op(x)
        want = self.chart.run_cpu(rows)
        np.testing.assert_array_equal(out.numpy(), want[0])
        self.assertFalse(bad.any() or status.any())
        with self.assertRaises(TypeError):
            self.chart.op(x.to(torch.float32))              # K = 0.5 can't be asked

    @unittest.skipIf(torch is None, "needs torch")
    def test_every_parse_in_two_launches(self):
        codes = G.encode([G.quoted(s) for s in
                          ("the axes cut the sheep", "the cat ran", "the axes cut the axes",
                           "the cat chased the dog")])
        want = self.chart.parse_all(codes)
        first, sentence, k, more = self.chart.enumerate(torch.tensor(self.chart.rows(codes)[1]))
        got = [[row] for row in first.tolist()]
        for i, n, row in zip(sentence.tolist(), k.tolist(), more.tolist()):
            self.assertEqual(n, len(got[i]))
            got[i].append(row)
        self.assertEqual(got, want)

    @unittest.skipUnless(shutil.which("ptxas"), "needs ptxas")
    def test_ptx_assembles(self):
        for options in ("[]", "[parse(false)]"):
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "k.ptx"
                src.write_text(G.GrammarChart(options=options).ptx)
                subprocess.run(["ptxas", "-arch=sm_75", "-O1", str(src), "-o", str(Path(tmp) / "k")],
                               check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()

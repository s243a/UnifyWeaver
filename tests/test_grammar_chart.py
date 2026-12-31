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
* word tables with words of one class only, or of four, which use the default
  kernel, and every sentence shape with each word in turn made wrong;
* parse numbers outside the range, words after the end, numbers that are no
  word, and lengths outside 0 to 16;
* a changed rule, which must change the kernel and SWI's answers alike;
* smaller grammars, with any one rule left out on both sides;
* grammars that the chart would get wrong, which must be refused;
* planted mistakes in the kernel, its answers and its launch;
* the same instruction list as C (``c_rows``), and the text step as array
  steps (``grammar_text``) against Prolog's;
* who did what, read from the numbers as columns (``grammar_facts``), against
  G1's facts for every parse K of all the sentences above.

No GPU here: ``examples/ptx_rows/gpu_check_grammar.py`` repeats the
comparison on one.
"""

import argparse
import concurrent.futures as cf
import contextlib
import copy
import io
import json
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.ptx_batch_sim import simulate_rows  # noqa: E402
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


def word_table(classes, words):
    """Options text for ``{word: class numbers}``."""
    rows = [f"lex({w}, {classes[i].replace('LEMMA', w)})" for w, own in words.items()
            for i in sorted(own)]
    return f"[extra_words([{', '.join(rows)}])]"


# Pairs of classes that would raise the largest count, and so change the
# kernel: they let one noun phrase be read in more ways than real words do.
RAISES = ({0, 2}, {4, 6}, {5, 6})


def class_words(classes):
    """Words that belong to one class only, and words with two classes that
    seldom meet in English. They compile to the very same kernel. With real
    words alone, some of its conditions can't be told apart."""
    n = len(classes)
    pairs = [{i, (i * 7 + 5) % n} for i in range(n)] + [{3, 8}, {4, 11}, {6, 7}, {7, 8}]
    own = [{i} for i in range(n)] + [p for p in pairs if len(p) == 2 and p not in RAISES]
    return {"c" + "x".join(map(str, sorted(o))): o for o in own}


def crowded_words(count, seed):
    """Words with four classes each, again for the very same kernel."""
    r = random.Random(seed)
    common = [0, 1, 2, 3, 3, 4, 5, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 17]
    own = []
    while len(own) < count:
        o = set()
        while len(o) < 4:
            o.add(r.choice(common))
        if o not in own and not any(p <= o for p in RAISES):
            own.append(o)
    return {f"z{i}": o for i, o in enumerate(own)}


def swap_words(texts, cases, words, share, seed):
    """Some words changed for others that have one of their classes."""
    r = random.Random(seed)
    number = {c: i for i, c in enumerate(cases["classes"])}
    own, by_class = {}, {}
    for w, c in cases["word_classes"]:
        own.setdefault(w, []).append(number[c])
    for w, o in words.items():
        for i in o:
            by_class.setdefault(i, []).append(w)

    def swap(w):
        others = by_class.get(r.choice(own[w]), [])
        return r.choice(others) if others and r.random() < share else w

    return [" ".join(swap(w) for w in t.split()) for t in texts]


def one_word_away(texts, words, seed=9):
    """Each sentence with each of its words in turn changed for any other, or
    for one that is not in the table."""
    r = random.Random(seed)
    names = sorted(words) + ["nosuchword"]
    out = []
    for t in texts:
        ws = t.split()
        out += [" ".join(ws[:at] + [r.choice(names)] + ws[at + 1:]) for at in range(len(ws))]
    return out


def many_readings(count, seed=5):
    """Sentences of the four patterns, mostly from words with several uses."""
    r = random.Random(seed)
    nouns = "axes axes axes sheep cut saw light giant milk cats".split()

    def np_():
        return [r.choice(["", "the", "the", "some", "some", "a"]),
                *(r.choice(["light", "giant", "cut", "big"]) for _ in range(r.choice([0, 1, 2, 2]))),
                r.choice(nouns)]

    out = set()
    while len(out) < count:
        pattern = r.choice("tpmgggg")
        words = np_()
        if pattern == "t":
            words += [r.choice(["saw", "cut", "chased"]), *np_()]
        elif pattern == "p":
            words += [r.choice(["was", "were"]), r.choice(["cut", "chased", "seen"]), "by", *np_()]
        else:
            words += ["went", "to", *np_()]
            if pattern == "g":
                words += ["to", r.choice(["saw", "cut", "light", "buy"]), *np_()]
        out.add(" ".join(w for w in words if w))
    return sorted(out)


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
    shapes = [json.loads(s) for s in cases["shapes"]]
    single, readings = class_words(cases["classes"]), many_readings(20000)
    crowded = []
    for seed in (1, 2):
        words = crowded_words(60, seed)
        texts = swap_words(readings[seed - 1::2], cases, words, 0.7, seed)
        crowded.append((word_table(cases["classes"], words), [G.quoted(s) for s in texts]))
    several = enrich(plain + shapes[::2] + splice(plain, 3000))
    return {
        "fixtures": list(fixtures.items()),
        "brute force": [("[]", cases["sentences"])],
        "shapes and splices": [("[]", cases["shapes"] + [G.quoted(s) for s in splice(plain, 12000)])],
        "words with several numbers": [(rich_words(), [G.quoted(s) for s in several + dense])],
        "one word away": [(word_table(cases["classes"], single),
                           [G.quoted(s) for s in one_word_away(shapes[::4], single)])],
        "words with four classes": crowded,
        "words that stop a sentence": [(cases["new_words"], cases["with_new_words"])],
    }


def wrong_facts(chart, reader, inputs, codes, answers, options="[]", rules=None, want=None):
    """Read every parse as columns and hold its facts against G1's, for each K.
    Returns what differs and the number of parses."""
    from wam_circuit_py import grammar_facts as F

    kept = [(i, k, a) for i, some in enumerate(answers) for k, a in enumerate(some or [])]
    if not kept:
        return [], 0
    got = reader.terms(reader(torch.tensor([[k, *codes[i]] for i, k, _ in kept]),
                              torch.tensor([a for _, _, a in kept])))
    some = [i for i, a in enumerate(answers) if a and a[0][2]]
    if want is None:
        want = F.facts_of([inputs[i] for i in some], [answers[i] for i in some], options, rules)
    want = dict(zip(some, want))
    wrong = []
    for (i, k, _), facts in zip(kept, got):
        theirs = want[i][k] if i in want else []
        if sorted(facts, key=repr) != sorted(theirs, key=repr):
            wrong.append(f"{inputs[i]}, K = {k}: got {facts}, want {theirs}")
    if sum(map(len, want.values())) != sum(len(answers[i]) for i in some):
        wrong.append("a parse is missing")
    return wrong, sum(len(answers[i]) for i in some)


def compared(export, inputs, options):
    """Whole results against SWI's, and the facts read as columns."""
    chart = G.GrammarChart(export)
    codes = G.encode(inputs, options)
    answers = chart.parse_all(codes)
    out = chart.compare(inputs, answers, options)
    out["facts_read"] = 0
    if torch is not None:
        from wam_circuit_py.grammar_facts import FactReader

        wrong, out["facts_read"] = wrong_facts(chart, FactReader(export, options), inputs, codes,
                                               answers, options)
        out["wrong"] = out["wrong"] + wrong
    return out


def check_part(job):
    return compared(*job)


def fresh_processes():
    """A pool for ``check_part``, which uses PyTorch: a forked child would hang
    once an earlier test has started PyTorch's threads in this process."""
    return cf.ProcessPoolExecutor(min(4, os.cpu_count() or 1),
                                  mp_context=multiprocessing.get_context("spawn"))


def notices(job):
    """Whether any row's answer differs from the right kernel's."""
    export, parts = job
    chart = G.GrammarChart(export)
    for rows, want, tables in parts:
        chart.rp.host_tables = tables
        for at in range(0, len(rows), 8192):
            try:
                out, _bad, status = chart.run_cpu(rows[at:at + 8192])
            except ValueError:
                return True
            if status.any() or (out != want[at:at + 8192]).any():
                return True
    return False


CAUGHT = 21             # of the 24 below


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
        with fresh_processes() as pool:
            parts = list(pool.map(check_part, [(export, inputs[i::n], options) for i in range(n)]))
        wrong = [w for p in parts for w in p["wrong"]]
        self.assertEqual(wrong[:3], [])
        self.assertEqual(sum(p["same"] for p in parts), len(inputs))
        seen = {}
        for p in parts:
            for name, count in p["statuses"].items():
                seen[name] = seen.get(name, 0) + count
        self.facts_read = sum(p["facts_read"] for p in parts)
        return seen

    # -- the same answers ------------------------------------------------
    def test_fixtures(self):
        groups = self.sets["fixtures"]
        self.assertEqual(sum(len(inputs) for _, inputs in groups), 102)

        def run(group):
            options, inputs = group
            return compared(G.lower(options), inputs, options)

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
        self.assertEqual(self.facts_read, 0 if torch is None else 2266)

    def test_every_shape_and_spliced_sentences(self):
        self.hold_set("shapes and splices")

    def test_words_with_several_numbers(self):
        seen = self.hold_set("words with several numbers")
        self.assertGreater(seen.get("incomplete(cap)", 0), 10)       # more than 16 trees

    def test_one_word_away_from_a_sentence(self):
        self.assertGreater(self.hold_set("one word away").get("oov(nosuchword)", 0), 100)

    def test_words_with_four_classes(self):
        for options, inputs in self.sets["words with four classes"]:
            export = G.lower(options)
            # Only the tables differ, so this is the default kernel.
            self.assertEqual(export["case"]["ops"], self.export["case"]["ops"])
            self.hold(inputs, options, export)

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

    # -- the same kernel as C, and the text step as array steps -----------
    def odd_rows(self):
        """Every kind of parse number, length and tail that a row can have."""
        rows = self.some_rows()
        r = np.random.default_rng(4)
        parts = [rows]
        for column, values in ((0, (1, 2, 63, 64, -1, 2 ** 24)), (1, (-1, 0, 1, 16, 17, 2 ** 24))):
            for v in values:
                asked = rows.copy()
                asked[:, column] = v
                parts.append(asked)
        junk = rows.copy()
        junk[:, 2:] = r.integers(-3, 140, size=junk[:, 2:].shape)      # some are no word
        far = rows.astype(np.float32)               # numbers past 32 and 64 bits, and none
        for i, v in enumerate((2.0 ** 31, -2.0 ** 31, 2.0 ** 32 + 2 ** 9, 1e30, -1e30, np.inf, -np.inf,
                               np.nan, 2.5, 0.5, -0.5, 129.0)):
            for column in r.permutation(18)[:3]:
                far[i * 3 + column % 3::36, column] = v
        return np.concatenate([p.astype(np.float32) for p in parts + [junk, far]])

    @unittest.skipUnless(shutil.which("gcc") or shutil.which("clang"), "needs a C compiler")
    def test_the_kernel_as_c(self):
        from wam_circuit_py.c_rows import CRows, own_lanes

        rows = self.odd_rows()
        for options, lanes in [("[]", n) for n in (4, 8, 16) if n <= own_lanes()] + [("[parse(false)]", None)]:
            rp = G.GrammarChart(options=options).rp
            given = dict(inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init,
                         tables=rp.host_tables)
            want, status, _ = simulate_rows(rp.prog, rows=rows, **given)
            kernel = CRows(rp.prog, lanes=lanes, **given)
            self.assertGreater(len(set(status.tolist())), 1)
            for n in (len(rows), 1, 17):
                got, got_status = kernel.run(rows[:n])
                np.testing.assert_array_equal(got_status, status[:n])
                np.testing.assert_array_equal(got, want[:n])
            with cf.ThreadPoolExecutor(3) as pool:
                got, got_status = kernel.run(rows, pool, 3)
                x = kernel.pack(rows[:1])           # one block for three threads
                self.assertEqual(kernel.launch(x, *kernel.buffers(1), pool, 3), 1)
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(got_status, status)

    def test_c_refuses_what_it_cannot_do_exactly(self):
        from wam_circuit_py.c_rows import emit_c

        rp = self.chart.rp
        given = dict(inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init, lanes=4)
        emit_c(rp.prog, tables=rp.host_tables, **given)
        with self.assertRaisesRegex(ValueError, "not held inside"):
            emit_c(rp.prog, tables=rp.host_tables[:-1], **given)
        reads = [k for k, ins in enumerate(rp.prog.ir) if ins[0] == "ld_tab"]
        low, high, read = rp.prog.ir[reads[0] - 2:reads[0] + 1]
        self.assertEqual((low[0], high[0]), ("max_l", "min_l"))
        for at, ins, why in ((-1, (*high[:3], 10 ** 6), "not held inside"), (-1, (*high[:3], 2 ** 31), "32 bits"),
                             (-2, (*low[:3], -1), "not held inside"), (0, (*read[:3], low[2]), "not held inside"),
                             (-1, ("add_l", *high[1:]), "not an instruction"),
                             (0, ("ld_tab_if", *read[1:], "%p1"), "not an instruction")):
            prog = copy.copy(rp.prog)
            prog.ir = list(prog.ir)
            prog.ir[reads[0] + at] = ins
            with self.assertRaisesRegex(ValueError, why, msg=str(ins)):
                emit_c(prog, tables=rp.host_tables, **given)

    @unittest.skipIf(torch is None, "needs torch")
    def test_text_step(self):
        from wam_circuit_py.grammar_text import TextEncoder

        r = random.Random(1)
        characters = "aAzZ09'- .,\t\n!?\x00\x1c\x7f"
        pieces = ["the", "The", "CAT", "cats", " ", " ", " ", ".", "'", "-", "chased", "zebra"]
        odd = ["", ".", "..", "a.", "a .", ". ", "the.cat.", "cat" * 40, "the " * 40]
        odd += ["".join(r.choice(characters) for _ in range(r.randrange(12))) for _ in range(3000)]
        odd += ["".join(r.choice(pieces) for _ in range(r.randrange(40))) for _ in range(3000)]
        beyond = ["the caf\u00e9.", "\u0130 cat", "the dog\u2019s cat", "the\u00a0cat\u2003ran", "\u00e9"]
        beyond += ["".join(r.choice(pieces + ["\u00e9", "\u2003"]) for _ in range(9)) for _ in range(300)]
        extra = "[extra_words([lex(incomprehensibilities, noun(x, plural, count)), " \
                "lex(incomprehensibility, noun(x, singular, count)), lex('Cat', noun(y, singular, count)), lex(caf\u00e9, noun(z, singular, count))])]"
        # Every ASCII character alone, beside a word, inside one, and doubled.
        odd += [t for c in map(chr, range(128)) for t in (c, f"the{c}cat", f"{c}cats {c}", f"cat{c}{c}.", f". {c}")]
        beyond += ["cafe\u0301 cat", "\u0301the cat", "the c\u0327at", "\u200dcat", "the\u3000cat.", "ca\u00adt"]
        for options, texts in (("[]", odd + beyond + [json.loads(s) for s in self.cases["sentences"]]),
                               (extra, odd + beyond + ["caf\u00e9 cat", "CAF\u00c9 ran", "Incomprehensibility ran", "incomprehensibilities",
                                              "incomprehensibilitie", "Cat cat"])):
            want = np.array(G.encode([G.quoted(t) for t in texts], options))
            got = TextEncoder(G.lower(options), options)(texts).numpy()
            np.testing.assert_array_equal(got[:, 1:], want)
            self.assertFalse(got[:, 0].any())
        self.assertEqual(tuple(TextEncoder(self.export)([]).shape), (0, 18))

    @unittest.skipIf(torch is None, "needs torch")
    def test_text_step_when_words_share_a_number(self):
        """The lookup's mixed number only finds a candidate; the word decides."""
        from wam_circuit_py.grammar_text import TextEncoder

        encoder = TextEncoder(self.export)
        encoder.mix = torch.zeros_like(encoder.mix)
        encoder.mixed = torch.zeros_like(encoder.mixed)
        only = self.export["words"][int(encoder.order[0])]
        got = encoder(["zebra", only[0], "Zebra crossing"])[:, 2:4].tolist()
        self.assertEqual(got, [[2, 1], [only[1], 1], [2, 2]])

    # -- who did what, from the numbers ----------------------------------
    def read(self, texts, options="[]", **kw):
        from wam_circuit_py.grammar_facts import FactReader

        export = G.lower(options, **kw)
        chart, reader = G.GrammarChart(export), FactReader(export, options, **kw)
        codes = G.encode([G.quoted(t) for t in texts], options)
        return (reader, *reader.every_parse(chart, torch.tensor(chart.rows(codes)[1])))

    @unittest.skipIf(torch is None, "needs torch")
    def test_two_parses_are_never_mixed(self):
        """A giant saw something, or a saw cut something. "Giant" is an agent
        and "cut" an event, but no parse says that the giant cut."""
        reader, answers, f = self.read(["the giant saw cut wood", "the giant cut the wood",
                                        "wood the cut", "the dog was chased by the cat"])
        self.assertEqual((f.sentence.tolist(), f.k.tolist()), ([0, 0, 1, 3], [0, 1, 0, 0]))
        self.assertEqual((f.trees.tolist(), f.status.tolist()), ([2, 2, 1, 1], [0] * 4))
        self.assertEqual(answers[:, 2].tolist(), [2, 1, 0, 1])
        agent = f.role_entity(reader.roles.index("agent"))

        def said(who, what):
            both = (agent == reader.lemma(who)) & (f.event == reader.lemma(what))
            return torch.bincount(f.sentence[both.any(1)], minlength=4).tolist()

        self.assertEqual(said("giant", "see"), [1, 0, 0, 0])
        self.assertEqual(said("saw", "cut"), [1, 0, 0, 0])
        self.assertEqual(said("giant", "cut"), [0, 1, 0, 0])
        self.assertEqual(said("cat", "chase"), [0, 0, 0, 1])           # x2, in the passive
        self.assertEqual(said("dog", "chase"), [0] * 4)
        self.assertEqual(said("nobody", "chase"), [0] * 4)

    @unittest.skipIf(torch is None, "needs torch")
    def test_what_the_facts_cannot_say_stays_beside_them(self):
        reader, _, f = self.read(["the cat went to cut wood", "the cat went to the store to buy some smokes"])
        kinds = {code: name for name, code in self.export["statuses"]}
        self.assertEqual([kinds[s] for s in f.status.tolist()], ["unsupported", "complete"])
        self.assertEqual([[reader.modes[m] for m in e] for e in f.event_mode.tolist()],
                         [["asserted", ""], ["asserted", "intended"]])
        self.assertEqual(f.purpose.tolist(), [[0, 0], [0, 1]])

    @unittest.skipIf(torch is None, "needs torch")
    def test_facts_where_there_is_no_parse(self):
        from wam_circuit_py.grammar_facts import FactReader

        reader, answers, f = self.read(["cat the", "", "zebra"])
        self.assertEqual((len(answers), len(f), reader.terms(f)), (3, 0, []))
        rows = np.repeat(self.chart.rows(G.encode([G.quoted("the cat chased the dog")]))[1], 3, 0)
        rows[:, 0] = [1, -1, 63]                                       # it has parse 0 only
        out = self.chart.run_cpu(rows)[0]
        self.assertEqual(reader.terms(reader(torch.tensor(rows), torch.tensor(out))), [[]] * 3)
        with self.assertRaises(ValueError):
            FactReader(G.lower("[parse(false)]"))

    @unittest.skipIf(torch is None, "needs torch")
    def test_words_that_look_like_json(self):
        options = "[extra_words([lex(null, noun(null, plural, count)), " \
                  "lex(true, adjective('')), lex(none, determiner(definite))])]"
        texts = [G.quoted("none true null chased null")]
        got = compared(G.lower(options), texts, options)
        self.assertEqual((got["wrong"], got["facts_read"]), ([], 1))
        reader, _, f = self.read(["none true null chased null"], options)
        self.assertEqual(f.entity.tolist(), [[reader.lemma("null")] * 2 + [0]])
        self.assertIn(["np", "x1", 0, 3, 2, "none", "definite"], reader.terms(f)[0])

    @unittest.skipIf(torch is None, "needs torch")
    def test_facts_follow_the_rules(self):
        """The passive with its agent first: x1 and x2 change places, and no
        table is written by hand."""
        from wam_circuit_py.grammar_facts import FactReader

        rules = G.rules()
        at = next(i for i, r in enumerate(rules) if r.startswith("sentence(passive"))
        rules[at] = "sentence(passive(V, A, P)) --> function(by), np(A, _), np(P, N), " \
                    "function(be_past(N)), verb(participle, transitive, V)."
        text = "\n".join(rules)
        export = G.lower(rules=text)
        chart, reader = G.GrammarChart(export), FactReader(export, rules=text)
        inputs = [G.quoted(s) for s in ("by the cat the old dog was chased", "the cat ran to the dog",
                                        "the cat chased the dog")]
        codes = G.encode(inputs)
        answers = chart.parse_all(codes)
        self.assertEqual([a[0][2] for a in answers][0], 1)
        self.assertEqual(wrong_facts(chart, reader, inputs, codes, answers, rules=text)[0], [])
        # Yesterday's tables don't fit this grammar.
        self.assertTrue(wrong_facts(chart, FactReader(self.export), inputs, codes, answers, rules=text)[0])
        # A tree that bounded_grammar.pl has no facts for.
        rules[at] = "sentence(slept(V, A)) --> np(A, _), verb(past, motion, V)."
        text = "\n".join(rules)
        with self.assertRaisesRegex(Refused, "no_facts_for"):
            FactReader(G.lower(rules=text), rules=text)
        with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
            FactReader(export, rules=text)

    @unittest.skipIf(torch is None, "needs torch")
    def test_every_entry_of_the_fact_tables_matters(self):
        """Change any one entry, and some parse has the wrong facts."""
        from wam_circuit_py import grammar_facts as F

        shapes = [json.loads(s) for s in self.cases["shapes"]]
        r = random.Random(2)
        words = [w for w, _ in self.export["words"]]
        pool = [" ".join(r.choice(words) if r.random() < 0.3 else w for w in s.split())
                for s in shapes for _ in range(4)] + shapes[::7]
        inputs = [G.quoted(s) for s in pool]
        codes = G.encode(inputs)
        out = self.chart.run_cpu(self.chart.rows(codes)[1])[0]
        some = np.flatnonzero(out[:, 2])
        inputs, codes = [inputs[i] for i in some], [codes[i] for i in some]
        answers = self.chart.parse_all(codes)
        want = F.facts_of(inputs, answers)
        tables = G._swipl("facts_tables", {"options": "[]"})
        self.assertEqual(wrong_facts(self.chart, F.FactReader(self.export, tables=tables), inputs,
                                     codes, answers, want=want)[0], [])
        used = {t % 4096 for some in answers for a in some for t in a[6:]} - {0}

        def changes():
            for p in range(len(tables["patterns"])):
                for i in range(len(tables["patterns"][p]["places"])):
                    yield (p, "places", i, 0), "noun"
                    yield (p, "places", i, 0), "adjective"
                    yield (p, "places", i, 1), "x1"
                    yield (p, "places", i, 1), "x2"
                yield (p, "events", 0), "intended"
                for i in range(len(tables["patterns"][p]["roles"])):
                    yield (p, "roles", i, 2), "x1"
                    yield (p, "roles", i, 2), "x2"
                    yield (p, "roles", i, 1), "agent"
            for row in used:
                yield ("row", row - 1, 1), "cat"
                yield ("row", row - 1, 1), "dog"

        tried = 0
        for path, value in changes():
            changed = copy.deepcopy(tables)
            at = changed["rows"] if path[0] == "row" else changed["patterns"][path[0]]
            for step in path[1:-1]:
                at = at[step]
            if at[path[-1]] in (value, None):
                continue
            at[path[-1]] = value
            tried += 1
            try:
                wrong = wrong_facts(self.chart, F.FactReader(self.export, tables=changed), inputs,
                                    codes, answers, want=want)[0]
            except ValueError:
                wrong = True
            self.assertTrue(wrong, f"{path} = {value} goes unnoticed")
        self.assertGreater(tried, 200)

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

    # -- rules left out --------------------------------------------------
    def test_every_smaller_grammar_against_swi(self):
        """Each rule left out, on both sides: whole results and all facts."""
        patterns, refusals = G.rule_names()
        self.assertEqual((len(patterns), len(set(refusals))), (4, 11))
        left_out = [[n] for n in [*patterns, *dict.fromkeys(refusals), "refusals"]]
        left_out += [["passive", "motion", "refusals"], ["motion_purpose", "coordination"]]
        inputs = self.random[::3] + self.cases["shapes"][::9] + [
            G.quoted(s) for s in many_readings(20000)[::60]]
        options = [f"[without([{', '.join(names)}])]" for names in left_out]
        full = G.compare(inputs, self.chart.parse_all(G.encode(inputs)))["statuses"]
        with cf.ThreadPoolExecutor(4) as pool:
            exports = list(pool.map(G.lower, options))
        with fresh_processes() as pool:
            jobs = [(e, inputs, o) for e, o in zip(exports, options)]
            for names, export, got in zip(left_out, exports, pool.map(check_part, jobs)):
                self.assertEqual((names, got["wrong"][:2], got["same"]), (names, [], len(inputs)))
                self.assertNotEqual(got["statuses"], full, names)       # these inputs show it
                self.assertLess(len(export["case"]["ops"]), len(self.export["case"]["ops"]))

    def test_leaving_nothing_out_is_the_same_kernel(self):
        self.assertEqual(G.lower("[without([])]"), self.export)
        self.assertEqual(G.lower("[without([passive, refusals])]"),
                         G.lower("[without([refusals, passive, negation, passive])]"))

    def test_names_that_cannot_be_left_out(self):
        for options, said in (("[without([past])]", "grammar_rule_name"),
                              ("[without([transitive, passive, motion, motion_purpose])]",
                               "grammar_with_a_pattern")):
            with self.assertRaisesRegex(Refused, said):
                G.lower(options)
        with self.assertRaisesRegex(Refused, "rules_or_without"):
            G.lower("[without([passive])]", rules="\n".join(G.rules()))

    def test_numbers_are_read_with_their_own_grammar(self):
        """Patterns and refusals are numbered by clause, so without an early
        one the later ones change their numbers."""
        from wam_circuit_py import grammar_facts as F

        self.assertNotIn("grammar", self.export)
        self.assertIsNone(self.chart.grammar)
        small = G.GrammarChart(options="[without([transitive, second_sentence])]")
        patterns, refusals = G.rule_names()
        self.assertEqual(small.grammar["without"], ["second_sentence", "transitive"])
        self.assertEqual(small.grammar["patterns"], [p for p in patterns if p != "transitive"])
        self.assertEqual(small.grammar["refusals"], [r for r in refusals if r != "second_sentence"])
        self.assertEqual(G.lower("[without([refusals])]")["grammar"]["without"], sorted(set(refusals)))

        texts = [G.quoted(t) for t in ("the dog was chased by the cat", "the cat did not chase the dog")]
        codes = G.encode(texts)
        answers, theirs = small.parse_all(codes), self.chart.parse_all(codes)
        self.assertNotEqual(answers[1][0][4], theirs[1][0][4])      # negation has another number
        chart = G.GrammarChart(json.loads(json.dumps(small.export)))    # only the export is left
        self.assertEqual(chart.compare(texts, answers)["wrong"], [])
        passive, negated = chart.show(texts, answers)
        self.assertTrue(passive.startswith("result(complete,"))
        self.assertTrue(negated.startswith("result(unsupported(negation),"))
        self.assertEqual(self.chart.show(texts, theirs), [passive, negated])
        # Read with another grammar and with nothing to check it against, a refusal gets a wrong name.
        self.assertIn("unsupported(second_sentence)", G.show(texts[1:], answers[1:])[0])

        for wrong in ("[]", "[without([transitive])]", "[without([transitive, negation])]"):
            for read in (chart.show, chart.compare):
                with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
                    read(texts, answers, wrong)
            with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
                F.facts_of(texts, answers, wrong, export=chart.export)
            if torch is not None:
                with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
                    F.FactReader(chart.export, wrong)
        with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
            self.chart.show(texts, theirs, "[without([transitive])]")
        if torch is None:
            return
        reader, full = F.FactReader(chart.export), F.FactReader(self.export)
        self.assertEqual((reader.grammar, full.grammar), (chart.grammar, None))
        self.assertEqual(wrong_facts(chart, reader, texts, codes, answers, options=None,
                                     want=F.facts_of(texts[:1], answers[:1], export=chart.export)), ([], 1))
        tables = G._swipl("facts_tables", {"options": "[]"})
        with self.assertRaisesRegex(Refused, "grammar_of_the_kernel"):
            F.FactReader(chart.export, tables=tables)
        with self.assertRaisesRegex(Refused, "grammar_of_the_reader"):
            full.every_parse(chart, torch.tensor(chart.rows(codes)[1]))

    def test_the_rule_report_names_each_kind_of_change(self):
        sys.path.insert(0, str(ROOT / "examples" / "ptx_rows"))
        import grammar_rule_report as R

        code = dict(self.export["statuses"])
        ok, cap, refused, none = (code[n] for n in (R.COMPLETE, R.TOO_MANY, "unsupported", "no_parse"))
        #        status, position, trees, derivations, refusal
        rows = [((ok, 0, 1, 1, 0), (ok, 0, 1, 1, 0), None),
                ((none, 0, 0, 0, 0), (none, 0, 0, 0, 0), None),
                ((refused, 0, 0, 0, 2), (refused, 0, 0, 0, 1), None),       # b, in both
                ((ok, 0, 1, 1, 0), (none, 0, 0, 0, 0), "lost"),
                ((ok, 0, 2, 2, 0), (ok, 0, 1, 1, 0), "reading missing"),
                ((cap, 0, 17, 17, 0), (ok, 0, 9, 9, 0), "cut list hidden"),
                ((refused, 0, 1, 1, 2), (ok, 0, 1, 1, 0), "newly complete"),
                ((refused, 0, 1, 2, 2), (none, 0, 0, 0, 0), "other reason"),
                ((refused, 0, 0, 0, 1), (refused, 0, 0, 0, 1), "other reason"),
                ((none, 2, 0, 0, 0), (none, 3, 0, 0, 0), "other reason"),
                ((ok, 0, 1, 2, 0), (ok, 0, 1, 1, 0), "counts only"),
                ((cap, 0, 30, 30, 0), (cap, 0, 20, 20, 0), "counts only"),
                ((refused, 0, 2, 2, 2), (refused, 0, 1, 1, 1), "counts only")]
        full, some = (np.array([r[i] for r in rows]) for i in (0, 1))
        found = R.changes(code, (["a", "b"], ["b"]), full, some)
        for i, (_, _, kind) in enumerate(rows):
            self.assertEqual([k for k in R.KINDS if found[k][i]], [kind] if kind else [], rows[i])
        for more in ((ok, 0, 2, 2, 0), (ok, 0, 1, 2, 0)):           # a tree or a derivation too many
            with self.assertRaises(R.C.Wrong):
                R.changes(code, ([], []), full[:1], np.array([more]))

    def test_refused_grammars(self):
        rules = G.rules()
        noun = next(r for r in rules if r.startswith("noun("))
        adjective = next(r for r in rules if r.startswith("adjective("))
        np_rule = next(r for r in rules if r.startswith("np("))
        whole = "\n".join(rules)
        for reason, text in {
            # One tree from two rules: the count of trees would be too high.
            "two_clauses_one_tree": whole + "\n" + np_rule,
            # Two trees for the same (no) words: the numbers can't tell them apart.
            "two_clauses_one_layout": whole + "\ndeterminer(nothing) --> [].",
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
            # Two kinds of phrases that hold themselves: their places would be mixed up.
            "recursive_tree": "\n".join([*(r for r in rules if not re.match(r"adjectives\(\[\w", r)),
                                         "adjectives([A | As]) --> adjective(A), adjectives(As).",
                                         "np(that(V, NP), N) --> verb(base, motion, V), np(NP, N)."]),
        }.items():
            with self.subTest(reason):
                with self.assertRaises(Refused) as caught:
                    G.lower(rules=text)
                self.assertIn(reason, str(caught.exception))

    def test_nesting_that_the_places_cannot_tell_apart(self):
        """All nested phrases have the same places. A rule is refused if two of
        its trees could then have the same places in the same order."""
        whole = "\n".join(G.rules())
        nested = "\n".join(G.rules("[nested(true)]"))
        few = "\n".join(r for r in G.rules() if not re.match(r"adjectives\(\[\w", r))
        for reason, text in {
            # "a b c" as (a b) c and as a (b c).
            "clauses_start_alike(np/2": whole + "\nnp(pair(A, B), N) --> np(A, N), np(B, N).",
            # A word in front that the tree doesn't show doesn't help.
            "clauses_start_alike(np/2,1,2)": whole + "\nnp(pair(A, B), N) --> function(to_place), np(A, N), np(B, N).",
            # Two ways in: the noun phrase, and now its clause.
            "entered_as([clause/2,np/2])": nested + "\nsentence(late(V, C, D)) --> verb(past, motion, V),"
                                           " clause(C, singular), np(D, _).",
            # One adjective or two, and then more of the same. This one would do no
            # harm, but the check doesn't look far enough ahead to see it.
            "part_has_no_clear_end(adjectives/1": few + "\nadjectives(more(As, A)) --> some(As), adjectives(A)."
                                                  "\nsome(one(A)) --> adjective(A)."
                                                  "\nsome(two(A, B)) --> adjective(A), adjective(B).",
        }.items():
            with self.subTest(reason):
                with self.assertRaises(Refused) as caught:
                    G.lower(rules=text)
                self.assertIn(reason, str(caught.exception))

    def test_a_list_of_any_length(self):
        """Adjectives without the limit of 2: a tree that holds its own kind."""
        rules = [r for r in G.rules() if not re.match(r"adjectives\(\[\w|unsupported\(too_many", r)]
        text = "\n".join([*rules, "adjectives([A | As]) --> adjective(A), adjectives(As)."])
        inputs = [G.quoted(s) for s in (
            "the cat chased the dog", "the big old cool cat chased the giant cut light dog",
            "some big big big big big big cats went to the big big big light", "the big old chased the dog",
            "the giant giant giant giant saw the cut cut wood", "a big cat went to a big store to buy big big big milk")]
        chart = G.GrammarChart(rules=text)
        got = chart.compare(inputs, chart.parse_all(G.encode(inputs)), "[]", text)
        self.assertEqual((got["wrong"], got["same"]), ([], len(inputs)))
        self.assertEqual(got["statuses"], {"complete": 5, "no_parse": 1})

    def test_a_test_of_the_modules_own_is_refused(self):
        goal = ("use_module('src/unifyweaver/grammar/grammar_chart'),"
                "forall(bounded_grammar_rules:grammar_rule(R), assertz(own:grammar_rule(R))),"
                "assertz((own:agrees(det(_, W, _), _, _) :- W \\== a)),"
                "catch(grammar_chart_lower([rules(own)], _), error(E, _), (print(E), nl))")
        done = subprocess.run(["swipl", "-q", "-g", goal, "-t", "halt"], capture_output=True,
                              text=True, cwd=str(ROOT))
        self.assertIn("test(agrees(", done.stdout + done.stderr)

    def test_parts_with_no_words_side_by_side(self):
        # Both parts can be empty at the same place in one tree.
        rules = "\n".join([
            "word(I, W, C) --> [token(I, W, Cs)], {member(C, Cs)}.",
            "sentence(two(X, Y, verb(I, L))) --> part(X), part(Y), word(I, _, verb(L, past, motion)).",
            "part(none) --> [].", "part(one(I, L)) --> word(I, _, adjective(L)).",
            "unsupported(stop) --> word(_, _, function(stop))."])
        chart = G.GrammarChart(rules=rules, paranoid=True)        # checks every wire's range
        codes = G.encode([G.quoted(t) for t in ("went", "big went", "big old went", "big old big went")])
        answers = chart.parse_all(codes)
        self.assertEqual([a[0][2:4] for a in answers], [[1, 1], [2, 2], [1, 1], [0, 0]])
        places = [[[t // 4096 for t in row[6:9]] for row in a] for a in answers]
        self.assertEqual(places[:3], [[[3, 0, 0]], [[2, 3, 0], [1, 3, 0]], [[1, 2, 3]]])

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
        parts = []
        for name, step in (("words with four classes", 1), ("one word away", 2)):
            options, inputs = self.sets[name][0]
            chart = G.GrammarChart(options=options)
            rows = chart.rows(G.encode(inputs[::step], options))[1]
            trees = chart.run_cpu(rows)[0][:, 2]
            rows = np.concatenate([rows] + [np.concatenate(
                [np.full((int((trees > k).sum()), 1), k), rows[trees > k][:, 1:]], axis=1)
                for k in range(1, int(trees.max()))])
            parts.append((rows, chart.run_cpu(rows)[0], chart.rp.host_tables))
        rng = random.Random(4)
        jobs = []
        for _ in range(24):
            export = copy.deepcopy(self.export)
            change(export["case"]["ops"][:-3], rng)
            jobs.append((export, parts))
        with cf.ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            caught = sum(pool.map(notices, jobs))
        # The others make no difference to an answer, such as 2 for 1 in a sum
        # that is only compared with 0, or need words this kernel has no room
        # for, or are still missed: README.md says how many.
        self.assertGreaterEqual(caught, CAUGHT)

    def test_the_comparison_sees_wrong_answers(self):
        inputs = [G.quoted("the axes cut the axes")]
        right = self.chart.parse_all(G.encode(inputs))[0]
        self.assertEqual(G.compare(inputs, [right])["same"], 1)
        # The number of a parse is its own: the order of the answers is free.
        self.assertEqual(G.compare(inputs, [right[::-1]])["same"], 1)

        def seen(answers, texts=inputs):
            try:
                return G.compare(texts, [answers])["same"] == 0
            except RuntimeError as e:
                self.assertIn("grammar_chart_answer", str(e))
                return True

        self.assertTrue(seen([right[0], right[1], right[1], right[3]]))   # a tree twice
        self.assertTrue(seen(right[:3]))                                  # one missing
        # One more in any number of any answer, or of the one answer of a
        # sentence without a parse.
        none = self.chart.parse_all(G.encode([G.quoted("cat the")]))[0]

        def one_more(job):
            answers, texts, k, column = job
            wrong = copy.deepcopy(answers)
            wrong[k][column] += 1
            return seen(wrong, texts)

        jobs = [(right, inputs, k, column) for k in (0, 3) for column in range(22)]
        jobs += [(none, [G.quoted("cat the")], 0, column) for column in range(22)]
        with cf.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            missed = [job[2:] for job, ok in zip(jobs, pool.map(one_more, jobs)) if not ok]
        self.assertEqual(missed, [])

    def test_numbers_that_are_not_whole_are_refused(self):
        for v in (1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                G.whole_numbers(np.array([[0.0, v]], np.float32))

    @unittest.skipIf(torch is None, "needs torch")
    def test_the_gpu_check_sees_wrong_launches(self):
        """Its launcher, on a stand-in for the card that writes one mistake."""
        sys.path.insert(0, str(ROOT / "examples" / "ptx_rows"))
        import gpu_check_grammar as C

        rows = self.some_rows(20)
        mistake = {}

        class Card:
            def launch(this, x, out, status, viol, bad, tables, n, stream):
                o, s, v = simulate_rows(self.chart.rp.prog, inputs=self.chart.rp.kernel_inputs,
                                        rows=x.numpy(), outputs=self.chart.rp.kernel_outputs,
                                        init=self.chart.rp.init, tables=self.chart.rp.host_tables)
                new = {"out": o.copy(), "status": s, "viol": v.view(np.int32), "bad": np.zeros(n)}
                for name, buffer in (("out", out), ("status", status), ("viol", viol), ("bad", bad)):
                    new[name] = new[name].copy()
                    if mistake.get("in") == name:
                        new[name][(3, 7) if name == "out" else 3] += mistake["by"]
                    buffer[:n] = torch.from_numpy(new[name])
                if mistake.get("in") == "past the end":
                    out[n] = 0

        raw = C.Raw(self.chart, torch.device("cpu"), kernel=Card(), most=16)
        want = self.chart.run_cpu(rows)[0]
        np.testing.assert_array_equal(raw(rows)[0], want)
        for where, by in (("out", 0.5), ("out", float("nan")), ("status", 1), ("viol", 1),
                          ("bad", 1.0), ("past the end", 0)):
            mistake.update({"in": where, "by": by})
            with self.assertRaises((C.Wrong, ValueError), msg=where):
                raw(rows)
        mistake.update({"in": "out", "by": 1})
        with self.assertRaises(C.Wrong):
            C.same(raw(rows)[0], want, "one more")

    @unittest.skipIf(torch is None, "needs torch")
    def test_the_gpu_check_tells_no_memory_from_a_wrong_answer(self):
        """Out of memory before or after a process's own checks, and other errors."""
        sys.path.insert(0, str(ROOT / "examples" / "ptx_rows"))
        import gpu_check_grammar as C

        charts = {"counts and parse K": self.chart}
        memory = torch.cuda.OutOfMemoryError("CUDA out of memory.\nTried to allocate 2 GiB")

        def costs(**broken):
            """C.costs, with its process run here and one of its steps failing."""
            def run(cmd, **_):
                args = argparse.Namespace(**{k: cmd[cmd.index("--" + k) + 1] for k in
                                             ("which", "level", "device", "work", "export")},
                                          batches=[2, 3])
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    try:
                        code, err = C.child(args), ""
                    except RuntimeError as e:
                        code, err = 1, str(e)
                return subprocess.CompletedProcess(cmd, code, printed.getvalue(), err)

            with tempfile.TemporaryDirectory() as tmp:
                np.savez(Path(tmp) / "work.npz", mix=self.some_rows(3), ambiguous=self.some_rows(3))
                with mock.patch.object(C.subprocess, "run", run), \
                        mock.patch.multiple(C, **broken), \
                        contextlib.redirect_stdout(io.StringIO()):
                    return C.costs(charts, Path(tmp) / "work.npz", Path(tmp),
                                   torch.device("cpu"), (2, 3))[0]

        before = costs(card_checks=mock.Mock(side_effect=memory))
        self.assertFalse(before["answers_checked"])
        self.assertIn("out of GPU memory", before["stopped"])
        after = costs(time_batch=mock.Mock(side_effect=memory))
        self.assertTrue(after["answers_checked"])
        self.assertNotIn("stopped", after)
        self.assertTrue(after["batches"])
        for cell in after["batches"].values():
            self.assertIn("out of GPU memory", cell["stopped"])
        for step in ("card_checks", "time_batch"):
            with self.assertRaisesRegex(C.Wrong, "something else"):
                costs(**{step: mock.Mock(side_effect=RuntimeError("something else"))})

    @unittest.skipIf(torch is None, "needs torch")
    def test_every_parse_or_an_error(self):
        small = G.GrammarChart(options="[max_rank(3)]")
        rows = small.rows(G.encode([G.quoted("the axes cut the axes"), G.quoted("the cat ran")]))[1]
        with self.assertRaisesRegex(ValueError, "4 parses"):
            small.enumerate(torch.tensor(rows))
        with self.assertRaisesRegex(ValueError, "4 parses"):
            small.parse_all([list(r[1:]) for r in rows.tolist()])
        rows[1, 5] = 0                                            # no word
        with self.assertRaisesRegex(ValueError, "row 1: bad 6"):
            self.chart.enumerate(torch.tensor(rows))

    def test_it_works_in_a_program_that_uses_lambdas(self):
        """With library(yall) loaded first, SWI compiles lambdas in place, and
        one that uses a variable from around it would lose its value."""
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.pl"
            first.write_text(":- use_module(library(yall)).\n")

            def script(command, **request):
                done = subprocess.run(["swipl", "-f", str(first), str(G.SCRIPT), command],
                                      input=json.dumps(request), capture_output=True, text=True)
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                return json.loads(done.stdout)

            self.assertEqual(script("lower"), self.export)
            texts = [G.quoted("The giant saw cut wood."), G.quoted("the cat sat")]
            rows = [a or [] for a in self.chart.parse_all(G.encode(texts))]
            self.assertEqual(script("compare", inputs=texts, rows=rows)["same"], 2)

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

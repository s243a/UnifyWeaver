# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Rule gates on the bounded grammar: is the arithmetic right?

Every gate value here is made up. Nothing below says that gates help anyone.

The weighted chart (``wam_circuit_py/grammar_gates.py``) never lists a reading.
These tests do: SWI-Prolog finds the trees, their rule uses are read off the
trees, and each gate is worked out with plain Python numbers.

    python3 -m unittest tests/test_grammar_gates.py
"""

from __future__ import annotations

import math
import random
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "unifyweaver" / "targets"))

try:
    import torch
except ImportError:
    torch = None

NESTED = "[nested(true),max_parses(4000)]"
AMBIGUOUS = "the dog went to the cat that went to the store to buy milk"


def sentences(seed: int, count: int, longest: int = 16) -> list:
    """Random sentences of the grammar, with and without clauses in them."""
    r = random.Random(seed)

    def np(depth: int) -> str:
        words = r.choice(["the cat", "the sheep", "milk", "the old axes", "a dog", "the big light saw", "the store",
                          "some smokes", "cats", "the giant"])
        if depth == 0 or r.random() < 0.4:
            return words
        return f"{words} that {clause(depth - 1)}"

    def clause(depth: int) -> str:
        n = lambda: np(depth)                                       # noqa: E731
        return r.choice([lambda: f"{r.choice(['saw', 'cut', 'chased'])} {n()}", lambda: f"went to {n()}",
                         lambda: f"went to {n()} to buy {n()}", lambda: f"was seen by {n()}",
                         lambda: f"{n()} saw"])()

    def whole() -> str:
        n = lambda: np(2)                                           # noqa: E731
        return r.choice([lambda: f"{n()} saw {n()}", lambda: f"{n()} was cut by {n()}", lambda: f"{n()} walked to {n()}",
                         lambda: f"{n()} went to {n()} to light {n()}"])()

    out = []
    while len(out) < count:
        s = whole()
        if len(s.split()) <= longest and s not in out:
            out.append(s)
    return out


@unittest.skipUnless(torch is not None and shutil.which("swipl"), "needs torch and swipl")
class GrammarGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from wam_circuit_py import grammar_gates as gg

        cls.gg = gg
        cls.nested = gg.GateGrammar(NESTED)
        cls.flat = gg.GateGrammar()
        cls.chart = gg.WeightedChart(cls.nested)
        cls.some = [AMBIGUOUS, "the sheep saw the axes"] + sentences(1, 150)
        cls.found = cls.nested.readings(cls.some)
        cls.words = cls.nested.encode(cls.some)

    def made_up(self, grammar=None, seed: int = 0, link: int = 0, **more):
        """Gates with a made-up number in every place."""
        gg, grammar = self.gg, grammar or self.nested
        make = torch.Generator().manual_seed(seed)
        draw = lambda *shape: torch.randn(*shape, generator=make, dtype=torch.float64)      # noqa: E731
        if link:
            basis, _ = torch.linalg.qr(draw(len(grammar.rules), link))
            more["basis"] = basis
        gates = gg.RuleGates(grammar, learn_implications=True, **more)
        with torch.no_grad():
            for p in gates.parameters():
                p.copy_(draw(*p.shape))
        if link:
            gates.link = gg.Link(draw(5, link), draw(5))
        return gates, draw

    def shares_by_hand(self, gates, r: int, inside) -> list:
        """Every chain of implications is walked, and the strongest one kept."""
        g, soft, arrows = gates.grammar, 0, []
        for a, b, start in g.implies:
            degree = 1.0
            if start is not None:
                x = math.log(start / (1 - start)) + gates.implication[soft, 0].item()
                x += sum(gates.implication[soft, 1 + g.clauses.index(kind)].item() for kind in inside)
                degree, soft = 1 / (1 + math.exp(-x)), soft + 1
            arrows.append((a, b, degree))
        best = [0.0] * len(g.groups)

        def walk(m: int, degree: float) -> None:
            best[m] = max(best[m], degree)
            for a, b, d in arrows:
                if a == m:
                    walk(b, degree * d)

        for m in range(len(g.groups)):
            if g.direct[r, m]:
                walk(m, 1.0)
        return [x / sum(best) for x in best]

    def by_hand(self, gates, use, embedding=None) -> float:
        """One gate, from the formula and nothing of the module's own."""
        g = gates.grammar
        r = g.rules.index(use.rule)
        x = gates.begin[r].item() + gates.own[r].item()
        shares = self.shares_by_hand(gates, r, use.inside)
        for m, share in enumerate(shares):
            x += share * (gates.group[m, 0].item()
                          + sum(gates.group[m, 1 + g.clauses.index(kind)].item() for kind in use.inside))
        for role, type_ in use.types:
            x += gates.types[r, g.roles.index(role), g.types.index(type_)].item()
        if embedding is not None:
            for k in range(gates.basis.shape[1]):
                h = sum((float(e) - float(m)) * float(a)
                        for e, m, a in zip(embedding, gates.link.mean, gates.link.matrix[:, k]))
                x += gates.basis[r, k].item() * gates.strength[k].item() * h
        return 1 / (1 + math.exp(-x)) if bool(gates.trained[r]) else 1.0

    def assertSameMass(self, grammar, words, found, gates, embeddings=None) -> None:
        got = self.gg.WeightedChart(grammar)(words, gates(embeddings)).exp()
        for n, sentence in enumerate(found):
            self.assertEqual(len(sentence.readings), sentence.trees)
            want = sum(math.prod(self.by_hand(gates, u, None if embeddings is None else embeddings[n])
                                 for u in r.uses) for r in sentence.readings)
            self.assertAlmostEqual(float(got[n].detach()), want, delta=1e-12 + 1e-10 * want)

    def test_the_sentences_exercise_it(self) -> None:
        self.assertGreaterEqual(sum(s.trees > 1 for s in self.found), 30)
        uses = {(u.rule, frozenset(u.inside)) for s in self.found for r in s.readings for u in r.uses}
        self.assertEqual({r for r, _ in uses}, set(self.nested.rules))
        self.assertIn(("rel_transitive", frozenset({"relative", "purpose"})), uses)

    def test_chart_adds_up_the_listed_readings(self) -> None:
        for seed in range(3):
            gates, draw = self.made_up(seed=seed, link=3)
            self.assertSameMass(self.nested, self.words, self.found, gates, draw(len(self.some), 5))

    def test_flat_grammar(self) -> None:
        text = ["the cat chased the dog", "the sheep saw the axes", "the axes were cut by the sheep",
                "the cat went to the store to buy milk", "the cat ran"]
        gates, _ = self.made_up(self.flat)
        self.assertSameMass(self.flat, self.flat.encode(text), self.flat.readings(text), gates)

    def test_open_gates_count_the_trees(self) -> None:
        """One tree is one reading, also where the grammar builds it twice."""
        gates = self.gg.RuleGates(self.nested, start={r: 1.0 for r in self.nested.rules})
        mass = self.chart(self.words, gates()).detach().exp()
        for got, s in zip(mass, self.found):
            self.assertAlmostEqual(float(got), s.trees, places=9)

    def test_same_words_in_two_contexts(self) -> None:
        """One phrase over the same words, inside a purpose in one reading and not
        in the other. Sharing its weight between them would be wrong. In the
        bounded grammar no such pair was found, so this chart is made by hand."""
        part = lambda symbol, *inside: {"symbol": symbol, "var": None, "inside": list(inside)}   # noqa: E731
        alt = lambda rule, *parts: {"rule": rule, "out": None, "roles": [], "vars": 0, "parts": list(parts)}  # noqa: E731
        grammar = self.gg.GateGrammar.from_tables({
            "rules": [{"name": n, "groups": [g]} for n, g in (("told", "a"), ("meant", "a"), ("which", "b"))],
            "groups": ["a", "b"], "implies": [], "needs": [["a"], ["b"]], "types": ["any"], "roles": [], "clauses": ["relative", "purpose"], "words": 3, "root": 1,
            "symbols": [{"id": 1, "min": 2, "max": 2, "alternatives": [alt("told", part(3), part(2)),
                                                                      alt("meant", part(3), part(2, "purpose"))]},
                        {"id": 2, "min": 1, "max": 1, "alternatives": [alt("which", part(3))]},
                        {"id": 3, "min": 1, "max": 1, "word": [[2, None, 1], [3, None, 2]]}]})
        gates, _ = self.made_up(grammar)
        g = lambda rule, *inside: self.by_hand(gates, self.gg.Use(rule, inside, ()))             # noqa: E731
        self.assertGreater(abs(g("which") - g("which", "purpose")), 0.01)
        mass = self.gg.WeightedChart(grammar)([[2, 2], [2, 3], [2]], gates()).detach().exp()
        once = g("told") * g("which") + g("meant") * g("which", "purpose")
        for got, want in zip(mass, (once, 2 * once, 0)):
            self.assertAlmostEqual(float(got), want, places=12)

    def test_gradients_against_small_steps(self) -> None:
        pick = [n for n, s in enumerate(self.found) if s.trees > 1][:4] + [5]
        gates, draw = self.made_up(link=2)
        gates.link.matrix.requires_grad = True
        embeddings = draw(len(pick), 5)
        names, values = zip(*[(n, p) for n, p in gates.named_parameters()])

        def mass(*new):
            out = torch.func.functional_call(gates, dict(zip(names, new)), (embeddings,))
            return self.chart([self.words[n] for n in pick], out)

        self.assertEqual(set(names), {"own", "group", "implication", "types", "strength", "link.matrix"})
        # Along random directions, both ways: every number takes part.
        for seed in range(3):
            torch.manual_seed(seed)
            self.assertTrue(torch.autograd.gradcheck(mass, values, eps=1e-6, atol=1e-7, rtol=1e-6, fast_mode=True))

    def test_gradient_counts_expected_uses(self) -> None:
        """d log mass / d log gate is how often the rule is used, on average over
        the readings by their shares. A second use counts again."""
        gates, _ = self.made_up()
        for n in [n for n, s in enumerate(self.found) if s.trees > 1][:10]:
            weights = [math.prod(self.by_hand(gates, u) for u in r.uses) for r in self.found[n].readings]
            own, = torch.autograd.grad(self.chart([self.words[n]], gates())[0], gates.own)
            for r, rule in enumerate(self.nested.rules):
                want = sum(w * sum(1 - self.by_hand(gates, u) for u in x.uses if u.rule == rule)
                           for w, x in zip(weights, self.found[n].readings)) / sum(weights)
                self.assertAlmostEqual(float(own[r]), want, places=10)

    def test_trust_sets_the_start(self) -> None:
        gates = self.gg.RuleGates(self.flat, start={"transitive": 0.95, "passive": 0.7}, fixed_from=0.9)
        gate = lambda rule: float(gates().log(rule, (), [], 0).exp())                       # noqa: E731
        self.assertEqual([round(gate(r), 12) for r in ("transitive", "passive", "motion")], [1, 0.7, 0.5])
        words = self.flat.encode(["the cat chased the dog", "the cat was chased by the dog"])
        self.gg.WeightedChart(self.flat)(words, gates()).sum().backward()
        r = self.flat.rules.index
        self.assertEqual(float(gates.own.grad[r("transitive")]), 0)
        self.assertNotEqual(float(gates.own.grad[r("passive")]), 0)
        for bad in ({"transitive": 0.0}, {"transitive": 1.5}, {"no_rule": 0.5}):
            with self.assertRaises(self.gg.Refused):
                self.gg.RuleGates(self.flat, start=bad)

    def test_scope_is_not_a_low_trust(self) -> None:
        """A rule out of scope is gone, whatever its importance, and so are the
        readings that need it. The others keep their weight."""
        gates, _ = self.made_up()
        n = self.some.index(AMBIGUOUS)
        rules = self.nested.rules
        scope = torch.ones(3, len(rules), dtype=torch.bool)
        scope[1, rules.index("rel_motion")] = False
        scope[2, [rules.index("motion"), rules.index("motion_purpose")]] = False
        with torch.no_grad():
            gates.own += 50
        mass = self.chart([self.words[n]] * 3, gates(scope=scope))
        left = [r for r in self.found[n].readings if all(u.rule != "rel_motion" for u in r.uses)]
        self.assertEqual(len(left), 1)
        self.assertAlmostEqual(float(mass[1].detach()), float(gates().reading(left[0].uses).detach()), places=12)
        self.assertEqual(float(mass[2].detach()), -math.inf)
        mass[0].backward(retain_graph=True)
        mass[2].backward()                                          # no reading, no pull, and no nan
        self.assertTrue(torch.isfinite(gates.own.grad).all())
        self.assertEqual(self.gg.verdict("complete", float(mass[2].detach())), "abstain")
        self.assertEqual(self.gg.verdict("complete", float(mass[1].detach())), "rank")

    def test_implications(self) -> None:
        """Two chains from `intention` to `acts_on`, made with options. The hard
        ones are 1 whatever is trained, and the stronger chain counts, once."""
        gg = self.gg
        grammar = gg.GateGrammar("""[nested(true), max_parses(4000), implies([
            implies(intention, travel, soft(0.8)), implies(travel, acts_on, soft(0.5)),
            implies(intention, wish, hard), implies(wish, acts_on, soft(0.3))])]""")
        self.assertIn("wish", grammar.groups)
        r, m = grammar.rules.index, grammar.groups.index
        gates = gg.RuleGates(grammar)
        row = gates.share()[r("motion_purpose")].detach()
        want = {"intention": 1, "wish": 1, "travel": 0.8, "acts_on": 0.4}
        for name in grammar.groups:
            self.assertAlmostEqual(float(row[m(name)]), want.get(name, 0) / 3.2, places=12)
        row = gates.share()[r("passive")].detach()
        self.assertEqual([float(row[m(g)]) for g in ("passive_voice", "acts_on")], [0.5, 0.5])
        gates, _ = self.made_up(grammar, seed=4)
        for inside in ((), ("relative",), ("relative", "purpose")):
            share = gates.share(inside).detach()
            for n in range(len(grammar.rules)):
                for got, by_hand in zip(share[n], self.shares_by_hand(gates, n, inside)):
                    self.assertAlmostEqual(float(got), by_hand, places=12)
        self.assertSameMass(grammar, self.words, self.found, gates)
        # A soft one that training pushes all the way is a hard one.
        soft, hard = (gg.RuleGates(gg.GateGrammar(f"[implies([implies(intention, travel, {how})])]"))
                      for how in ("soft(0.5)", "hard"))
        with torch.no_grad():
            soft.implication[:, 0] = 60
        torch.testing.assert_close(soft.share().detach(), hard.share().detach())
        self.assertEqual(hard.implication.numel(), 0)
        # Without asking for it, a soft one stays where Prolog put it.
        self.assertFalse(soft.implication.requires_grad)
        self.assertTrue(gg.RuleGates(grammar, learn_implications=True).implication.requires_grad)
        gone = gg.GateGrammar("[implies([implies(intention, travel, none)])]")
        self.assertNotIn("intention", [gone.groups[a] for a, *_ in gone.implies])

    def test_implications_backwards(self) -> None:
        """With a parent off, what implies it for certain is off as well. What
        implies it softly isn't."""
        g = self.nested
        names = lambda row: {r for r, there in zip(g.rules, row) if there}                  # noqa: E731
        scope = g.scope([[], ["acts_on"], ["travel"], ["passive_voice"], ["relative_clause", "acts_on"]])
        purpose = {"motion_purpose", "rel_motion_purpose"}
        self.assertEqual(names(scope[0]), set(g.rules))
        self.assertEqual(names(scope[1]), {"motion", "rel_motion"} | purpose)
        self.assertEqual(names(scope[2]), set(g.rules) - {"motion", "rel_motion"})
        self.assertEqual(names(scope[3]), set(g.rules) - {"passive", "rel_passive"})
        self.assertEqual(names(scope[4]), {"motion", "motion_purpose"})
        firm = self.gg.GateGrammar("[implies([implies(intention, travel, hard), implies(travel, event, hard)])]")
        self.assertEqual({r for r, there in zip(firm.rules, firm.scope([["event"]])[0]) if there}, {"transitive", "passive"})
        for bad in ("implies(a, a, hard)", "implies(a, b, soft(1))", "implies(a, b, maybe)", "implies(a, B, hard)",
                    "implies(acts_on, passive_voice, hard)", "implies(a, b, hard), implies(a, b, soft(0.5))"):
            with self.assertRaises(self.gg.Refused, msg=bad):
                self.gg.GateGrammar(f"[implies([{bad}])]")

    def test_status_stays_exact(self) -> None:
        """Trust says nothing about what the parser found or missed."""
        text = ["the cat went to cut wood", "the cat store", "the cat chased the dog"]
        found = self.flat.readings(text)
        gates = self.gg.RuleGates(self.flat, default=1e-6)
        mass = self.gg.WeightedChart(self.flat)(self.flat.encode(text), gates()).detach()
        self.assertGreater(float(mass[0]), -math.inf)
        self.assertEqual([self.gg.verdict(f.status, float(m)) for f, m in zip(found, mass)],
                         [found[0].status, "no_parse", "rank"])
        self.assertTrue(found[0].status.startswith("unsupported"))

    def test_tiny_gates_keep_their_shares(self) -> None:
        """Weights far below the smallest float still compare."""
        n = self.some.index(AMBIGUOUS)
        gates, _ = self.made_up()
        with torch.no_grad():
            gates.own -= 900
        now = gates()
        mass = self.chart([self.words[n]], now)[0]
        logs = [now.reading(r.uses) for r in self.found[n].readings]
        self.assertLess(float(mass.detach()), -1500)
        self.assertAlmostEqual(sum(float((x - mass).detach().exp()) for x in logs), 1, places=9)

    def test_a_group_alone_is_no_more_than_a_rule_number(self) -> None:
        """Without the clause around it, a group's number can move into its rules
        and nothing changes. So neither can be read off data by itself."""
        gates, _ = self.made_up()
        with torch.no_grad():
            gates.implication[:, 1:] = 0
        before = self.chart(self.words, gates()).detach()
        with torch.no_grad():
            gates.own += gates.share() @ gates.group[:, 0]
            gates.group[:, 0] = 0
        torch.testing.assert_close(self.chart(self.words, gates()).detach(), before)
        with torch.no_grad():
            gates.group[:, 1:] = 0
        self.assertGreater(float((self.chart(self.words, gates()).detach() - before).nan_to_num(0, 0, 0).abs().max()), 0.01)

    def test_what_gates_can_tell_apart(self) -> None:
        """The README's count, over made-up sentences. Few have two readings by
        structure, and there the rules differ. The clause kind never adds
        anything between two readings. The axe/axis sentences need the types."""
        def count(sentences):
            several = [s.readings for s in self.nested.readings(sentences) if s.status == "complete" and s.trees > 1]
            ways = [[len({tuple(sorted(map(look, r.uses))) for r in rs}) for look in
                     (lambda u: u.rule, lambda u: (u.rule, sorted(u.inside).__repr__()),
                      lambda u: (u.rule, sorted(u.inside).__repr__(), u.types), )] + [len(rs)] for rs in several]
            return [len(several), sum(a > 1 for a, *_ in ways), sum(b > a for a, b, *_ in ways),
                    sum(c > b for _, b, c, _ in ways), sum(d > c for *_, c, d in ways)]

        text = sentences(77, 1500)
        self.assertEqual(sum(s.status == "complete" for s in self.nested.readings(text)), 1256)
        self.assertEqual(count(text), [320, 9, 0, 314, 1])
        self.assertEqual(count([t.replace("axes", "giants") for t in text]), [10, 9, 0, 0, 1])

    def test_basis_and_link(self) -> None:
        gg = self.gg
        full = [n for n, s in enumerate(self.found) if s.status == "complete"]
        words = [self.words[n] for n in full]
        self.assertGreater(len(full), 100)
        valid = gg.valid_rules(self.nested, [self.found[n] for n in full])
        basis, sizes = gg.rule_basis(valid, 3)
        torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=torch.float64))
        self.assertTrue(bool((sizes[:-1] >= sizes[1:]).all()) and float(sizes.sum()) <= 1 + 1e-9)
        with self.assertRaises(gg.Refused):
            gg.rule_basis(valid, 10)
        # A made-up embedding that holds the answer: the link must find it there.
        mix = torch.randn(len(self.nested.rules), 12, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
        embeddings = valid @ mix + 4
        gates = gg.RuleGates(self.nested, basis=basis)
        with self.assertRaises(gg.Refused):
            gates(embeddings)
        link = gg.fit_link(gates, embeddings, valid, ridge=1e-9)
        place = (valid - valid.mean(0)) @ basis
        torch.testing.assert_close(link(embeddings), place, atol=1e-6, rtol=0)
        # It says nothing until training gives it strength.
        torch.testing.assert_close(gates(embeddings).here, gates().here.expand(len(valid), -1))
        self.chart(words[:20], gates(embeddings[:20])).logsumexp(0).backward()
        self.assertGreater(float(gates.strength.grad.abs().max()), 0)
        self.assertIsNone(link.matrix.grad)

    def test_valid_rules_needs_the_whole_list(self) -> None:
        """A list that was cut, or never made, must not read as "no rule fits"."""
        gg, text = self.gg, [AMBIGUOUS]
        for cap in (0, 1):
            cut = gg.GateGrammar(f"[nested(true), max_parses({cap})]").readings(text)
            self.assertEqual((cut[0].trees, len(cut[0].readings)), (2, cap))
            with self.assertRaises(gg.Refused):
                gg.valid_rules(self.nested, cut)
            # Also if the status were lost on the way.
            with self.assertRaises(gg.Refused):
                gg.valid_rules(self.nested, [gg.Sentence("complete", 2, cut[0].readings)])
        for other in ("the cat went to cut wood", "the cat saw the unicorn", "the cat " * 9):
            with self.assertRaises(gg.Refused, msg=other):
                gg.valid_rules(self.nested, self.nested.readings(text + [other]))
        none = gg.valid_rules(self.nested, self.nested.readings(text + ["the cat store"]))
        self.assertEqual(none.sum(1).tolist(), [4, 0])

    def test_bad_numbers_are_refused(self) -> None:
        gg, n = self.gg, self.some.index(AMBIGUOUS)
        words = [self.words[n]]
        for bad in (math.nan, math.inf, -math.inf):
            for name in ("own", "group", "implication", "types"):
                gates, _ = self.made_up()
                with torch.no_grad():
                    getattr(gates, name).view(-1)[0] = bad
                with self.assertRaises(gg.Refused, msg=f"{name} {bad}"):
                    gates()
            if bad != -math.inf:
                with self.assertRaises(gg.Refused):
                    gg.verdict("complete", bad)
        # Finite numbers whose sum isn't: within a gate, over the two rules of a
        # reading, and within a soft implication. None may look switched off.
        uses = self.found[n].readings[0].uses
        self.assertEqual(len(uses), 2)
        for name, bad in (("own", -1.7e308), ("own", -1e308), ("own", 1e308), ("own", -1e10), ("types", -1.7e308),
                          ("group", 1.7e308)):
            gates = gg.RuleGates(self.nested)
            with torch.no_grad():
                getattr(gates, name)[:] = bad
            for use in (lambda: self.chart(words, gates()), lambda: gates().reading(uses)):
                with self.assertRaises(gg.Refused, msg=f"{name} {bad}"):
                    use()
        for bad in (1.7e308, -1.7e308):
            gates = gg.RuleGates(self.nested)
            with torch.no_grad():
                gates.implication[:] = bad
            with self.assertRaises(gg.Refused):
                gates()
        # The largest that is allowed still adds up.
        gates = gg.RuleGates(self.nested)
        with torch.no_grad():
            gates.own[:] = -gg.LARGEST
        self.assertEqual(float(gates().reading(uses).detach()), -2 * gg.LARGEST)
        self.assertAlmostEqual(float(self.chart(words, gates())[0].detach()), -2 * gg.LARGEST, delta=1)
        # A nan that gets in some other way comes out as one, and is caught.
        self.assertTrue(gg._sum_over(torch.tensor([math.nan, math.nan]), 0).isnan())
        self.assertTrue(gg._sum_over(torch.tensor([math.nan, -math.inf]), 0).isnan())
        now = self.made_up()[0]()
        now.trained = torch.zeros_like(now.trained)
        chart = gg.WeightedChart(self.nested)
        for table in chart.fills.values():
            table[table > -math.inf] = math.nan
        with self.assertRaises(ArithmeticError):
            chart(words, now)

    def test_batches_must_match(self) -> None:
        gg, words, rules = self.gg, self.words[:3], len(self.nested.rules)
        gates, draw = self.made_up(link=2)
        yes = lambda rows: torch.ones(rows, rules, dtype=torch.bool)                        # noqa: E731
        want = self.chart(words, gates(draw(1, 5)))
        self.assertEqual(want.shape, (3,))              # one row stands for all sentences
        self.chart(words, gates(draw(3, 5), yes(1)))
        self.chart(words, gates(draw(1, 5), yes(3)))
        for rows in (2, 4):
            for now in (gates(draw(rows, 5)), gates(scope=yes(rows)), gates(draw(rows, 5), yes(1))):
                with self.assertRaises(gg.Refused):
                    self.chart(words, now)
        with self.assertRaises(gg.Refused):
            self.chart(words, self.made_up(self.flat)[0]())
        for bad in (lambda: gates(draw(3, 5), yes(2)), lambda: gates(draw(3, 4)), lambda: gates(draw(5)),
                    lambda: gates(scope=yes(3).double()), lambda: gates(scope=yes(3)[:, 1:]),
                    lambda: gates(draw(3, 5) / 0), lambda: self.chart([None], gates()),
                    lambda: self.chart([[-1, 2]], gates()), lambda: self.chart([[2, 900]], gates()),
                    lambda: self.chart([[2.5, 3]], gates()), lambda: self.chart([[2, 3.0]], gates()),
                    lambda: gates(draw(3, 5)).reading([], 3), lambda: gates().reading([], -1),
                    lambda: gg.RuleGates(self.nested, basis=torch.ones(rules)),
                    lambda: gg.RuleGates(self.nested, basis=torch.full((rules, 1), math.nan)),
                    lambda: gg.rule_basis(torch.full((4, rules), math.nan), 1),
                    lambda: gg.fit_link(gates, draw(4, 5), draw(3, rules)),
                    lambda: gg.fit_link(gates, draw(3, 5), draw(3, rules), ridge=0)):
            with self.assertRaises(gg.Refused):
                bad()

    def test_training_finds_the_shares(self) -> None:
        """Readings are weighed by made-up gates. Gates that start level and see
        only the shares must come to the same shares, by other numbers."""
        pick = [n for n, s in enumerate(self.found) if 1 < s.trees < 9][:16]
        words = [self.words[n] for n in pick]
        teacher, _ = self.made_up(seed=5)

        def logs(gates):
            now = gates()
            mass = self.chart(words, now)
            return [torch.stack([now.reading(r.uses) for r in self.found[n].readings]) - m for n, m in zip(pick, mass)]

        want = [x.detach() for x in logs(teacher)]
        gates = self.gg.RuleGates(self.nested)
        step = torch.optim.LBFGS(gates.parameters(), max_iter=60, line_search_fn="strong_wolfe")

        def apart() -> torch.Tensor:
            return sum(((w.exp() * (w - g)).sum() for w, g in zip(want, logs(gates))), torch.zeros(())) / len(want)

        def closure():
            step.zero_grad()
            loss = apart()
            loss.backward()
            return loss

        before = float(apart().detach())
        step.step(closure)
        after = float(apart().detach())
        self.assertGreater(before, 0.01)
        self.assertLess(after, before / 100)


if __name__ == "__main__":
    unittest.main()

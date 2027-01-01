# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python3 test_gates_test.py     Everything here runs on made-up answers."""
import collections
import json
import os
import shutil
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../../src/unifyweaver/targets']
import arms  # noqa: E402
import calibrate  # noqa: E402
import packets  # noqa: E402
import pairs  # noqa: E402
import score  # noqa: E402
import score_pairs  # noqa: E402

ITEMS = score.load()
PAIRS = json.load(open(f'{HERE}/pairs.json'))
PENALTY = score.SETTINGS['penalty']
SWI = shutil.which('swipl')


def said(x):
    return [v for u in x['uses'] for v, _ in u['verbs']]


class Drawn(unittest.TestCase):
    def test_groups(self):
        for x in ITEMS:
            self.assertEqual(x['group'] == 'one', len(x['uses']) == len(said(x)) == 1)
            self.assertTrue(all(u['rule'] in arms.RULES for u in x['uses']))

    def test_verbs_stay_in_one_place(self):
        """A verb is for practice or in one part, whatever the shape."""
        practice = {x['uses'][0]['verbs'][0][0] for x in ITEMS if x['part'] == 'practice' and x['group'] == 'one'}
        where = {}
        for x in ITEMS:
            if x['part'] == 'test':
                self.assertFalse(practice & set(said(x)))
                if x['group'] == 'one':
                    self.assertEqual(len(x['folds']), 1)
                    self.assertEqual(where.setdefault(said(x)[0], x['folds']), x['folds'])
        for x in ITEMS:
            if x['part'] == 'test' and x['group'] == 'two':
                for v in set(said(x)) & set(where):
                    self.assertIn(where[v][0], x['folds'])

    def test_no_text(self):
        self.assertEqual(set().union(*ITEMS), {'id', 'text', 'whole', 'group', 'stands_for', 'part', 'folds', 'uses'})
        self.assertEqual(len({x['id'].split(':')[0] for x in ITEMS}), len(ITEMS))

    def test_deals(self):
        own = {v: k for x in ITEMS for u in x['uses'] for v, k in u['verbs']}
        deals = [arms.deal(ITEMS, n) for n in range(score.SETTINGS['deals'])]
        for d in deals:
            self.assertEqual(collections.Counter(d.values()), collections.Counter(own.values()))
        self.assertEqual(len({tuple(sorted(d.items())) for d in deals}), len(deals))


class Numbers(unittest.TestCase):
    def setUp(self):
        self.answers = calibrate.plant(ITEMS, 1.0, np.random.default_rng(3))
        self.keep, self.y = score.usable(ITEMS, self.answers)

    def test_training_finds_the_lowest_point(self):
        for arm in ('sum', 'inherit', 'plain'):
            t, use = arms.Table(self.keep, arm, PENALTY), np.ones(len(self.y), bool)
            b = arms.train(t, use, self.y)

            def loss(b):
                return arms.losses(t, b, self.y).sum() + (t.cost * b * b).sum() / 2
            for n in range(0, len(b), 5):
                e = np.zeros(len(b))
                e[n] = 1e-4
                self.assertLess(abs(loss(b + e) - loss(b - e)) / 2e-4, 1e-2)

    def test_held_back_answers_change_nothing(self):
        """Turn every answer of a part round: what is said of that part stays."""
        other = self.y.copy()
        mine = np.array([0 in x['folds'] for x in self.keep])
        other[mine] = 1 - other[mine]
        e = np.random.default_rng(0).normal(size=(len(self.y), 6))
        for group in ('one', 'two'):
            ask = np.array([x['group'] == group and x['part'] == 'test' and x['folds'] == [0] for x in self.keep])
            self.assertTrue(ask.any())
            for arm in ('sum', 'types', 'link', 'embedding') if group == 'one' else ('sum',):
                a, b = (score.held_out(self.keep, y, arm, group, PENALTY, embeddings=e)[1] for y in (self.y, other))
                np.testing.assert_array_equal(a[ask], b[ask])
                self.assertTrue((a[~ask & ~np.isnan(a)] != b[~ask & ~np.isnan(b)]).any())

    def test_same_as_rule_gates(self):
        """A reading weighs the same as in the code that would use the numbers."""
        try:
            import torch
        except ImportError:
            self.skipTest('needs torch')
        if not SWI:
            self.skipTest('needs swipl')
        from wam_circuit_py.grammar_gates import GateGrammar, RuleGates, Use
        g, rng = GateGrammar('[nested(true)]'), np.random.default_rng(1)
        gates = RuleGates(g)
        made = [{**x, 'uses': [{**u, 'types': [[r, g.types[rng.integers(len(g.types))]] for r, _ in u['types']]} for u in x['uses']]}
                for x in ITEMS[::40]]
        with torch.no_grad():
            gates.own.copy_(torch.tensor(rng.normal(size=gates.own.shape)))
            gates.types.copy_(torch.tensor(rng.normal(size=gates.types.shape)))
        table = arms.Table(made, 'rule', PENALTY)
        rules = sorted({u['rule'] for x in made for u in x['uses']})
        kinds = sorted({(u['rule'], r, t) for x in made for u in x['uses'] for r, t in u['types']}, key=str)
        names = arms.features(made, 'type')
        types = np.array([[float(k in fs) for k in kinds] for fs in names])
        b = np.r_[[float(gates.own[g.rules.index(r)]) for r in rules],
                  [float(gates.types[g.rules.index(u), g.roles.index(r), g.types.index(t)]) for u, r, t in kinds]]
        mine = np.log(arms.chances(table.add(types, 1), b, len(made)))
        now = gates()
        for x, m in zip(made, mine):
            theirs = now.reading([Use(u['rule'], (), tuple(map(tuple, u['types']))) for u in x['uses']])
            self.assertAlmostEqual(m, float(theirs), places=9)

    def test_report(self):
        e = np.random.default_rng(0).normal(size=(len(ITEMS), 8))
        small = {**score.SETTINGS, 'deals': 2, 'draws': 300}
        before, score.SETTINGS = score.SETTINGS, small
        try:
            r = score.report(ITEMS, self.answers, e)
            p = score.settle(ITEMS, self.answers, e)
        finally:
            score.SETTINGS = before
        self.assertEqual(r['claim'], 'the microtheories help')
        self.assertEqual(r['scored'], sum(x['part'] == 'test' and x['group'] == 'one' for x in self.keep))
        self.assertEqual(set(p), set(PENALTY))
        json.dumps(r)

    def test_when_to_stop(self):
        same = self.answers
        self.assertIsNone(score.enough(ITEMS, same, same, same, 'practice'))
        self.assertIsNone(score.enough(ITEMS, same, same, same, 'test'))
        right = {k: 'right' for k in same}
        self.assertIn('wrong', score.enough(ITEMS, right, right, right, 'test'))
        rng = np.random.default_rng(0)
        other = {k: ('right', 'wrong')[rng.integers(2)] for k in same}
        self.assertEqual(set(score.enough(ITEMS, same, same, other, 'practice')), {'agreement', 'kappa'})

    def test_claim(self):
        up, flat, down = (.1, .05, .15), (0, -.1, .1), (-.1, -.2, -.05)
        self.assertEqual([score.claim(*x) for x in ((up, up), (up, flat), (flat, up), (down, up), (down, flat))],
                         ['the microtheories help', 'inconclusive', 'inconclusive', 'they hurt', 'they hurt'])


class Packets(unittest.TestCase):
    ROW = {'sentence': 'In May, the crew went to the bridge to repair the roof.', 'clause': 'the crew went to the bridge to repair the roof',
           'words': [{'text': w} for w in 'the crew went to the bridge to repair the roof'.split()],
           'uses': [{'rule': 'motion_purpose', 'verbs': [2, 7], 'roles': {'agent': [0, 1], 'destination': [4, 5], 'goal': [8, 9]}}]}

    def test_item(self):
        self.assertEqual(packets.block_a(self.ROW), [
            'sentence: In May, the crew went to the bridge to repair the roof.',
            'the part that was read: the crew went to the bridge to repair the roof', 'reading:',
            '- deed: went | who did it: the crew | where it went: the bridge | in order to: repair the roof'])

    def test_replies(self):
        self.assertEqual(packets.answers('A', '3 right\n4 broken\n', [3, 4]), {3: 'right', 4: 'broken'})
        self.assertEqual(packets.answers('B', '3 75 odd\n4 0 common', [3, 4]), {3: (75, 'odd'), 4: (0, 'common')})
        for which, bad in (('A', '3 right'), ('A', '4 right\n3 right'), ('A', '3 right\n4 maybe'), ('B', '3 101 odd\n4 5 odd'), ('B', '3 75\n4 5 odd')):
            self.assertIsNone(packets.answers(which, bad, [3, 4]))

    def test_pairs_say_nothing_of_the_design(self):
        rows = packets.chosen('B', 'test')
        text = ''.join(packets.split('B', [(n, lines) for n, _, lines in rows]).values())
        self.assertEqual(len(rows), sum(p['part'] == 'test' for p in PAIRS))
        for word in ('family', 'practice', 'fits', 'clear:', 'BERT', 'gate '):
            self.assertNotIn(word, text)


class Pairs(unittest.TestCase):
    def test_families(self):
        made = [next(p for p in PAIRS if p['set'] == n) for n in range(60)]
        sets = [{**s, 'motion': tuple(p['motion'])} for s, p in zip(pairs.sets(), made)]
        self.assertEqual(len(set(pairs.families(sets))), 60)
        for part in ('practice', 'test'):
            mine = {p['family'] for p in PAIRS if p['part'] == part}
            self.assertFalse(mine & {p['family'] for p in PAIRS if p['part'] != part})

    @unittest.skipUnless(SWI, 'needs swipl')
    def test_written_as_made(self):
        self.assertEqual(json.loads(json.dumps(pairs.make())), PAIRS)

    def test_scores(self):
        rng = np.random.default_rng(0)
        fit = {p['sentence']: (1 if p['fits'] == 'first' else -1) + rng.normal(0, .3) for p in PAIRS}
        votes = {p['sentence']: [100 * 1 / (1 + np.exp(-2 * fit[p['sentence']]))] * 2 for p in PAIRS}
        types = {w: 'person' for p in PAIRS for w in (p['first'], p['second'])}
        r = score_pairs.report(PAIRS, votes, types, fit)
        self.assertGreater(r['MAIN: fit over types'][1], 0)
        self.assertLess(r['distance']['fit'], .02)
        self.assertEqual(r['families'], 50)
        self.assertAlmostEqual(float(score_pairs.far(np.array(.75), np.array(.75))), 0)

    def test_third_reader(self):
        self.assertEqual(score_pairs.needs_third({'a': [10, 90], 'b': [10, 40], 'c': [10, 90, 80]}), ['a'])
        self.assertEqual(score_pairs.settled({'b': [10, 40], 'c': [10, 90, 80]}), {'b': .25, 'c': .8})
        self.assertIsNone(score_pairs.enough({'a': [10, 30], 'b': [50, 50]}))
        self.assertEqual(score_pairs.enough({'a': [10, 90], 'b': [50, 50]}), {'mean_apart': 40})
        with self.assertRaises(SystemExit):
            score_pairs.settled({'a': [10, 90]})


class Fit(unittest.TestCase):
    def test_blank(self):
        """A stand-in for BERT that likes one word in one place."""
        try:
            import torch
        except ImportError:
            self.skipTest('needs torch')
        import fit_bert
        names = ['[CLS]', '[SEP]', '[MASK]', *sorted({w for p in PAIRS for w in p['sentence'].split()} | {'was', 'there'})]

        class Tokenizer:
            cls_token_id, sep_token_id, mask_token_id = 0, 1, 2

            def encode(self, text, add_special_tokens):
                return [names.index(w) for w in text.split()]
        p = PAIRS[0]

        def model(rows):
            logits = torch.zeros(*rows.shape, len(names))
            if names.index(p['place']) in rows:
                logits[..., names.index(p['second'])] = 3
            return type('Out', (), {'logits': logits})
        self.assertLess(fit_bert.fit(model, Tokenizer(), p), -2.5)


if __name__ == '__main__':
    unittest.main()

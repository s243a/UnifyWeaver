# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python3 test_gates_test.py     Everything here runs on made-up answers."""
import collections
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../../src/unifyweaver/targets']
import arms  # noqa: E402
import calibrate  # noqa: E402
import draw  # noqa: E402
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
        practice = {v for x in ITEMS if x['part'] == 'practice' for v in said(x)}
        self.assertFalse(practice & {v for x in ITEMS if x['part'] == 'test' for v in said(x)})
        where = {}
        for x in ITEMS:
            if x['part'] == 'helper':
                self.assertTrue(x['group'] == 'two' and x['folds'])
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
        self.assertEqual(set().union(*ITEMS), {'id', 'record', 'whole', 'group', 'stands_for', 'part', 'folds', 'uses'})
        self.assertEqual(len({x['id'].split(':')[0] for x in ITEMS}), len(ITEMS))

    def test_deals(self):
        own = {v: k for x in ITEMS for u in x['uses'] for v, k in u['verbs']}
        deals = score.DEALS
        for d in deals:
            self.assertEqual(set(d), set(own))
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

    def votes(self, part):
        """Two readers who differ now and then, and a third who settles that."""
        ids = [x['id'] for x in ITEMS if x['part'] in score.PARTS[part]]
        a = {i: self.answers[i] for i in ids}
        b = {**a, **{i: 'wrong' if a[i] == 'right' else 'right' for i in ids[::15]}}
        return {'A': a, 'B': b, 'C': {i: a[i] for i in ids[::15]}}

    def test_report(self):
        rng = np.random.default_rng(0)
        e = {x['id']: rng.normal(size=8).tolist() for x in ITEMS}
        practice, test = self.votes('practice'), self.votes('test')
        before = score.SETTINGS, score.DEALS
        score.SETTINGS, score.DEALS = {**score.SETTINGS, 'draws': 300}, score.DEALS[:2]
        try:
            p = score.settle(practice, {x['id']: e[x['id']] for x in ITEMS if x['part'] == 'practice'})
            r = score.report(practice, test, e, p)
            for bad in ((test, practice, e, p), (practice, test, {**e, 'x': e[ITEMS[0]['id']]}, p), (practice, test, e, {**p, 'kind': 3.3}),
                        (practice, test, {**e, ITEMS[0]['id']: [float('nan')] * 8}, p)):
                with self.assertRaises(SystemExit):
                    score.report(*bad)
            with self.assertRaises(SystemExit):
                score.settle(test, e)
        finally:
            score.SETTINGS, score.DEALS = before
        self.assertEqual(r['claim'], 'the microtheories help')
        self.assertEqual(r['scored'], sum(x['part'] == 'test' and x['group'] == 'one' for x in self.keep))
        self.assertEqual(set(p), set(PENALTY))
        json.dumps(r)

    def test_votes(self):
        v = self.votes('test')
        answers = score.decided('test', v)
        self.assertEqual(answers, v['A'])
        some, settled = next(iter(v['C'])), next(i for i in v['A'] if i not in v['C'])
        v['C'][some] = 'broken'
        self.assertEqual(score.decided('test', v)[some], 'unsure')
        for r, change in (('A', {settled: 'maybe'}), ('B', {'x': 'right'}), ('C', {settled: 'right'}), ('D', {})):
            with self.assertRaises(SystemExit):
                score.decided('test', {**v, r: {**v.get(r, {}), **change}})
        for r in 'ABC':
            with self.assertRaises(SystemExit):
                score.decided('test', {**v, r: {i: a for i, a in v[r].items() if i != some}})

    def test_deals_owe_nothing_to_the_answers(self):
        """The kinds are dealt among all verbs, whichever readings are left out."""
        seen = []
        real, score.held_out = score.held_out, lambda items, y, arm, group, penalty, kinds=None, embeddings=None: (seen.append(kinds), (y,))[1]
        try:
            score.shuffled(self.keep, self.y, 'one', PENALTY)
            score.shuffled(self.keep[:50], self.y[:50], 'one', PENALTY)
        finally:
            score.held_out = real
        self.assertEqual(seen[:20], seen[20:])
        self.assertEqual(len({json.dumps(d, sort_keys=True) for d in seen}), 20)

    def test_when_to_stop(self):
        same = self.answers
        self.assertIsNone(score.enough(ITEMS, same, same, same, 'practice'))
        self.assertIsNone(score.enough(ITEMS, same, same, same, 'test'))
        right = {k: 'right' for k in same}
        self.assertIn('wrong', score.enough(ITEMS, right, right, right, 'test'))
        rng = np.random.default_rng(0)
        other = {k: ('right', 'wrong')[rng.integers(2)] for k in same}
        self.assertEqual(set(score.enough(ITEMS, same, same, other, 'practice')), {'agreement', 'kappa'})
        ids = [x['id'] for x in ITEMS if x['part'] == 'practice']
        a, b = ({i: r[i] for i in ids} for r in (same, other))
        with self.assertRaises(SystemExit):
            score.checked('practice', {'A': a, 'B': b, 'C': {i: a[i] for i in ids if a[i] != b[i]}})
        one = {i: 'right' for i in ids}
        with self.assertRaises(SystemExit):
            score.checked('practice', {'A': one, 'B': one})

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

    def test_any_change_to_a_record_is_seen(self):
        row = {'paragraph': 'p', 'sentence_at': 0, 'at': 8, 'whole': False, **copy.deepcopy(self.ROW)}
        for n, w in enumerate(row['words']):
            w.update(lemma=w['text'], kind='motion', type='artifact', **{'is': 'N'})
        x = {**json.loads(json.dumps(draw.public(row))), 'part': 'test', 'folds': [1], 'stands_for': 0}
        packets.same([x], [row])
        changes = [lambda r: r.update(sentence=r['sentence'] + ' Or not.'), lambda r: r['words'][1].update(text='crowd'), lambda r: r.update(at=9),
                   lambda r: r['uses'][0]['roles'].update(agent=[4, 5]), lambda r: r['uses'][0].update(rule='motion'), lambda r: r.update(paragraph='q'),
                   lambda r: r['words'][2].update(kind='change'), lambda r: r.update(whole=True), lambda r: r.pop('uses')]
        for change in changes:
            bad = copy.deepcopy(row)
            change(bad)
            with self.assertRaises(SystemExit):
                packets.same([x], [bad])
        with self.assertRaises(SystemExit):
            packets.same([x], [])

    def test_pinned_packets(self):
        pinned = json.load(open(f'{HERE}/packets.json'))
        self.assertEqual({n: hashlib.sha256(t).hexdigest() for n, t in packets.made('B', 'practice').items()},
                         {n: h for n, h in pinned.items() if '_b' in n})
        self.assertFalse([n for n in pinned if not n.startswith('practice_')])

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

    def votes(self, part, points):
        ids = [p['sentence'] for p in PAIRS if p['part'] == part]
        a = {i: points[i] for i in ids}
        return {'A': a, 'B': dict(a)}

    def test_scores(self):
        rng = np.random.default_rng(0)
        fit = {p['sentence']: (1 if p['fits'] == 'first' else -1) + rng.normal(0, .3) for p in PAIRS}
        points = {s: int(round(100 / (1 + np.exp(-2 * f)))) for s, f in fit.items()}
        types = {w: 'person' for p in PAIRS for w in (p['first'], p['second'])}
        practice, test = self.votes('practice', points), self.votes('test', points)
        r = score_pairs.report(practice, test, types, fit)
        self.assertGreater(r['MAIN: fit over types'][1], 0)
        self.assertLess(r['distance']['fit'], .02)
        self.assertEqual(r['families'], 50)
        self.assertAlmostEqual(float(score_pairs.far(np.array(.75), np.array(.75))), 0)
        some = PAIRS[0]['sentence']
        for bad in ((test, practice, types, fit), (practice, test, types, {**fit, some: float('inf')}), (practice, test, {**types, 'x': 'y'}, fit),
                    (practice, test, types, {k: v for k, v in fit.items() if k != some})):
            with self.assertRaises(SystemExit):
                score_pairs.report(*bad)

    def test_third_reader(self):
        v = self.votes('practice', {p['sentence']: 40 for p in PAIRS})
        one, two = list(v['A'])[:2]
        v['B'][one], v['B'][two] = 71, 70
        self.assertEqual(score_pairs.needs_third(v), {one})
        for third in ({}, {one: 50, two: 50}, {one: 101}, {one: 50.5}):
            with self.assertRaises(SystemExit):
                score_pairs.settled('practice', {**v, 'C': third})
        got = score_pairs.settled('practice', {**v, 'C': {one: 65}})
        self.assertEqual((got[one], got[two]), (.65, .55))
        with self.assertRaises(SystemExit):                     # too far apart everywhere
            score_pairs.settled('practice', {'A': dict.fromkeys(v['A'], 10), 'B': dict.fromkeys(v['A'], 39)})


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


class Vectors(unittest.TestCase):
    def test_mean_over_the_words(self):
        """A small model that was never trained: the filling of a batch changes nothing, and the length is 1."""
        try:
            import torch
            import transformers
        except ImportError:
            self.skipTest('needs torch and transformers')
        import vectors
        names = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'query', ':', 'the', 'cat', 'ran', 'home', '.']
        with tempfile.TemporaryDirectory() as d:
            with open(f'{d}/vocab.txt', 'w') as f:
                f.write('\n'.join(names))
            tokenizer = transformers.BertTokenizer(f'{d}/vocab.txt')
        torch.manual_seed(1)
        model = transformers.BertModel(transformers.BertConfig(vocab_size=len(names), hidden_size=8, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16, max_position_embeddings=20)).eval()
        texts = ['The cat ran.', 'The cat ran home. The cat ran.', 'Home.']
        together = np.array(vectors.embed(texts, model, tokenizer))
        np.testing.assert_allclose(together, [vectors.embed([t], model, tokenizer)[0] for t in texts], atol=3e-6)
        np.testing.assert_allclose((together ** 2).sum(1), 1, atol=1e-4)
        rows = tokenizer('query: The cat ran.', return_tensors='pt')
        mean = model(**rows).last_hidden_state[0].mean(0)
        np.testing.assert_allclose(together[0], (mean / mean.norm()).detach().numpy(), atol=3e-6)
        with self.assertRaises(SystemExit):
            vectors.tokens(['The cat ran home. ' * 5], tokenizer, 20)

    def test_sound(self):
        import vectors
        good = [1.0] + [0.0] * (vectors.SIZE - 1)
        vectors.sound({'a': good, 'b': good}, ['a', 'b'])
        for bad, ids in (({'a': good}, 'ab'), ({'b': good, 'a': good}, 'ab'), ({'a': good[1:]}, 'a'), ({'a': [2.0] + good[1:]}, 'a'), ({'a': good[:-1] + [float('nan')]}, 'a'), ({'a': good[:-1] + [None]}, 'a')):
            with self.assertRaises(SystemExit):
                vectors.sound(bad, list(ids))


class Settled(unittest.TestCase):
    def test_shares_come_out(self):
        import calibrate_settled as c
        rng = np.random.default_rng(0)
        for spread in c.SPREADS:
            for a, b in c.RIGHT.values():
                odds = c.start(a / b, spread) + rng.normal(0, spread, 400000) + rng.normal(0, c.VERB, 400000)
                self.assertAlmostEqual((1 / (1 + np.exp(-odds))).mean(), a / b, delta=.002)

    def test_practice_shares(self):
        """Counted again from the committed votes."""
        import calibrate_settled as c
        with open(f'{HERE}/run/practice_votes.json') as f:
            said = score.decided('practice', json.load(f)['A'])
        one = [x for x in score.ROSTER if x['part'] == 'practice' and x['group'] == 'one']
        for rule, share in c.RIGHT.items():
            here = [said[x['id']] for x in one if x['uses'][0]['rule'] == rule]
            self.assertEqual(share, (here.count('right'), here.count('right') + here.count('wrong')))
        every = [said[x['id']] for x in one]
        self.assertEqual((c.BROKEN, c.UNSURE), (every.count('broken') / 481, every.count('unsure') / 481))

    def test_same_procedure(self):
        """The settled numbers and every draw, and a run is the same again."""
        import calibrate_settled as c
        seen = []
        with mock.patch.object(score, 'main_question', lambda keep, y, penalty, draws=None: seen.append((len(keep), y.tolist(), penalty, draws)) or ((.1, .1, .1), (.1, .1, .1), 'the microtheories help')):
            a, b = c.one(3, 7), c.one(3, 7)
        self.assertEqual(a, b)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0][2:], (c.settled(), None))
        self.assertEqual(score.SETTINGS['draws'], 10000)
        self.assertEqual(len(score.DEALS), 20)

    def test_summary(self):
        import calibrate_settled as c

        def rows(none, clear, few=0):
            out = []
            for s in c.SPREADS:
                for n in range(c.RUNS):
                    helps = n < {0.0: none, 1.0: clear}.get(s, 50)
                    first = [.1, .05, .2] if helps else [0.0, -.1, .1]
                    out.append({'spread': s, 'run': n, 'claim': score.claim(first, first), 'first': first, 'second': first, 'usable': 1900, 'wrong': 179 if s == 1 and n < few else 180, 'verbs': 500, 'right': dict.fromkeys(c.RIGHT, .5)})
            return out
        for args, good in (((10, 160), True), ((11, 160), False), ((10, 159), False), ((0, 165, 5), True), ((0, 164, 5), False)):
            self.assertEqual(c.summed(rows(*args))['the test may be read as planned'], good, args)
        self.assertEqual(c.summed(rows(0, 165, 5))['table'][3]['stopped by a floor'], 5)
        for bad in (rows(0, 200)[1:], rows(0, 200) + rows(0, 200)[:1]):
            with self.assertRaises(SystemExit):
                c.summed(bad)
        for change in ({'claim': 'the microtheories help'}, {'first': [0.0, float('nan'), .1]}, {'first': [0.0, .2, .1]}, {'usable': 1900.0}, {'right': {}}, {'more': 1}):
            with self.assertRaises(SystemExit):
                c.summed([{**rows(0, 200)[0], **change}, *rows(0, 200)[1:]])
        self.assertEqual(c.between(0, 200), [0.0, .019])

    def test_once(self):
        """The whole way with two short rows, in a small repository of its own."""
        with tempfile.TemporaryDirectory() as top:
            mine, env = f'{top}/repo/test', {**os.environ, 'HOME': f'{top}/home', 'PYTHONDONTWRITEBYTECODE': '1'}
            shutil.copytree(HERE, mine, ignore=shutil.ignore_patterns('__pycache__', 'test_*', 'calibration_settled.json'))
            with open(f'{mine}/calibrate_settled.py') as f:
                code = f.read()
            code = code.replace('(0.0, 0.25, 0.5, 1.0), 200, 20270102', '(0.0, 1.0), 2, 5')
            git = lambda *a: subprocess.run(['git', '-C', f'{top}/repo', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *a], check=True, capture_output=True, text=True).stdout.strip()

            def go(*words, fails=None):
                r = subprocess.run([sys.executable, f'{mine}/calibrate_settled.py', *words], env=env, capture_output=True, text=True)
                self.assertEqual((r.returncode == 0, (fails or '') in r.stderr), (fails is None, True), r.stderr[-600:])
            with open(f'{mine}/calibrate_settled.py', 'w') as f:
                f.write(code)
            git('init', '-q')
            git('add', '-A')
            git('commit', '-qm', 'x')
            head, state = git('rev-parse', 'HEAD'), f'{top}/home/.local/state/unifyweaver/grammar_gates_test/calibration'
            go('0' * 40, fails='not the commit')
            self.assertFalse(os.path.exists(state))
            go(head)
            with open(f'{mine}/run/calibration_settled.json') as f:
                made = json.load(f)
            self.assertEqual((made['began']['commit'], [t['runs'] for t in made['table']], len(made['raw'])), (head, [2, 2], 4))
            os.unlink(f'{mine}/run/calibration_settled.json')               # as after a crash
            go(head, fails='began before')
            go('part', '0', 'x', fails='another mark')


if __name__ == '__main__':
    unittest.main()

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python3 test_real.py     A rehearsal of the test's reading and of its one scoring, in a copy, with made-up sentences, programs, replies and models."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import real  # noqa: E402
import test_reading  # noqa: E402
from packets import chosen  # noqa: E402

# Stands in for agy 1.6.7, in the shape that its sessions had on John's PC on Jan 1. HOME/mode says what each call does.
AGY = r'''#!/usr/bin/env python3
import json, os, re, sqlite3, sys, uuid
a, i = sys.argv, str(uuid.uuid4())
home = os.environ['HOME'] + '/.gemini/antigravity-cli'
text, log = a[a.index('-p') + 1], a[a.index('--log-file') + 1]
mode = open(home + '/mode').read().split()
now = mode.pop(0) if mode else 'ok'
open(home + '/mode', 'w').write(' '.join(mode))
if now == 'fail':
    sys.exit(1)
logs = f'{home}/brain/{i}/.system_generated/logs'
os.makedirs(logs), os.makedirs(home + '/conversations', exist_ok=True)
open(log, 'w').write('x] Language server version: 1\n')
points = 'points of the one named first' in text
reply = '\n'.join(f'{n} ' + (('90 common' if n == '1' else '50 odd') if points else 'broken' if n == '2' else 'wrong' if int(n) % 3 == 0 else 'right') for n in re.findall(r'^## (\d+)$', text, re.M)) + '\n'
if now == 'part':
    reply = '0 rig'
if now == 'bad':
    reply = '```\n' + reply + '```\n'
step = lambda **s: print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': i, **s}}))
print(json.dumps({'event': 'init', 'conversation_id': i, 'init': {'tools': ['t'] * 57}}))
step(step_index=0, step_type='user_input', state='DONE')
if now == 'tool':
    step(step_index=1, step_type='tool', tool_name='search_web', state='ACTIVE')
if now != 'cut':
    print(json.dumps({'event': 'result', 'result': {'conversation_id': i, 'status': 'SUCCESS', 'response': reply, 'num_turns': 1}}))
said = f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2027-01-01T10:10:10-06:00.\n</ADDITIONAL_METADATA>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini Neon (High). No need to comment on this change if the user doesn't ask about it. If reporting what model you are, please use a human readable name instead of the exact string.\n</USER_SETTINGS_CHANGE>" + ('more' if now == 'more' else '')
if now == 'gone':
    sys.exit()
rows = [{'source': 'USER_EXPLICIT', 'type': 'USER_INPUT', 'status': 'DONE', 'content': said}, {'source': 'MODEL', 'type': 'PLANNER_RESPONSE', 'status': 'DONE', 'model': 'another' if now == 'model' else 'g', 'content': reply.strip()}]
open(logs + '/transcript_full.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
with sqlite3.connect(f'{home}/conversations/{i}.db') as c:
    c.execute('create table gen_metadata (data blob)')
    c.execute('insert into gen_metadata values (?)', (b'\x08<identity>who' + (b' else' if now == 'other' else b'') + b'</cli_overrides>\x01',))
'''
RUN = ('practice_votes', 'practice_receipts', 'settled', 'practice_vectors', 'calibration_settled')
AGY_HOME = 'home/.gemini/antigravity-cli'
STATE = 'home/.local/state/unifyweaver/grammar_gates_test'


class Real(unittest.TestCase):
    def setUp(self):
        top = tempfile.TemporaryDirectory()
        self.addCleanup(top.cleanup)
        p = self.p = test_reading.Place(top.name)
        shutil.copytree(f'{HERE}/../attention_links', f'{p.top}/repo/attention_links', ignore=shutil.ignore_patterns('__pycache__'))
        p.write('bin/agy', AGY)
        os.makedirs(f'{p.top}/{AGY_HOME}')
        p.env.update(HOME=f'{p.top}/home')
        kept = hashlib.sha256(b'<identity>who').hexdigest()
        with p.changed('repo/test/drive.py', real_hash(), kept, keep=True):
            pass
        os.makedirs(f'{p.work}/agy')
        p.write('work/agy/system_text.sha256', kept)
        p.setups('kimi')                                                    # and run/ready.json, as practice had it
        self.old, self.new = p.work, f'{p.top}/real'
        for name in ('real_packets.json', 'real_places.json'):
            os.unlink(f'{p.mine}/{name}')

    def real(self, step, *words, fails=None, **what):
        self.p.write('what.json', what)
        return self.p.python('real.py', step, *words, fails=fails)

    def drive(self, mode='', fails=None, **what):
        self.p.write(f'{AGY_HOME}/mode', mode)
        self.p.write('what.json', what)
        r = subprocess.run([sys.executable, 'drive.py', self.new], cwd=self.p.mine, capture_output=True, text=True, env=self.p.env)
        self.assertEqual((r.returncode, r.stderr), ({None: 0, 'PAUSED': 4}.get(fails, 3), ''), r.stdout + r.stderr[-900:])
        self.assertIn(fails or 'all done', r.stdout.splitlines()[-1])
        self.assertNotRegex(r.stdout.replace('NOT in the right form', '').replace('a wrong form twice', ''), r'\b(right|wrong|broken|unsure|common|odd)\b')        # no answer is printed
        return r.stdout

    def begun(self):
        """Up to the first packet, with what practice left made up."""
        p = self.p
        items = json.loads(p.read('repo/test/items.json'))['items']
        pairs = json.loads(p.read('repo/test/pairs.json'))
        ids, sentences = [x['id'] for x in items if x['part'] == 'practice'], [x['sentence'] for x in pairs if x['part'] == 'practice']
        votes = {'A': dict.fromkeys('AB', {i: 'wrong' if n % 3 == 0 else 'right' for n, i in enumerate(sorted(ids))}), 'B': dict.fromkeys('AB', {s: n * 2 for n, s in enumerate(sentences)})}
        unit = lambda n: [float(n % 8 == k) for k in range(8)]
        p.write_state = lambda: (os.makedirs(f'{p.top}/{STATE}', exist_ok=True), p.write(f'{STATE}/vectors.json', {i: unit(n) for n, i in enumerate(sorted(ids))}))
        p.write_state()
        sha = lambda path: hashlib.sha256(p.read(path).encode()).hexdigest()
        p.write('repo/test/run/practice_votes.json', votes)
        p.write('repo/test/run/practice_receipts.json', {})
        p.write('repo/test/run/calibration_settled.json', {})
        p.write('repo/test/run/settled.json', {'penalty': json.loads(p.read('repo/test/settings.json'))['penalty'], 'from': {'vectors': sha(f'{STATE}/vectors.json'), 'practice_votes.json': sha('repo/test/run/practice_votes.json')}})
        p.write('repo/test/run/practice_vectors.json', {'made': {'vectors': sha(f'{STATE}/vectors.json')}, 'settled': sha('repo/test/run/settled.json')})
        self.real('pins', self.old)
        os.makedirs(f'{self.new}/packets')
        p.python('-c', f'import real; [open({self.new + "/packets/"!r} + n, "xb").write(t) for n, t in real.made({self.old!r}).items()]')
        with p.changed('work/logs/gemini_probe', 'hello', 'hallo'):
            self.real('prepare', self.old, self.new, fails='is not the log that the setup was shown with')
        with p.changed('work/setup/kimi.json', '{', '{ '):
            self.real('prepare', self.old, self.new, fails='not the setup of kimi')
        self.real('prepare', self.old, self.new)
        self.real('prepare', self.old, self.new, fails='something is there already')
        self.real('pin', self.new, 'kimi')
        self.assertEqual(json.loads(p.read('repo/test/run/real_ready.json'))['setups'], json.loads(p.read('repo/test/run/ready.json'))['setups'])
        self.real('send', self.new, 'test_a000', fails='no commit was looked at')
        p.commit()
        self.real('send', self.new, 'test_a000', fails='no commit was looked at')
        shutil.copytree(self.new, f'{p.top}/other')
        self.real('start', self.new, p.head())
        self.real('start', self.new, p.head(), fails='begun before')
        self.real('start', f'{p.top}/other', p.head(), fails='the reading began before on this machine')
        shutil.copy(f'{self.new}/start.json', f'{p.top}/other')
        self.real('send', f'{p.top}/other', 'test_a000', fails='not the reading that was begun on this machine')

    def test_all_of_it(self):
        p = self.p
        self.begun()
        for path in ('settled', 'practice_votes'):                          # what practice left stays as it is
            with p.changed(f'repo/test/run/{path}.json', '{', '{ '):
                self.real('send', self.new, 'test_a000', fails='something here was changed')
        self.real('send', self.new, 'practice_a000', fails='')
        p.write('real/PAUSE', '')
        self.assertIn('PAUSED before test_a000_B', self.drive(fails='PAUSED'))
        os.unlink(f'{self.new}/PAUSE')
        out = self.drive('ok bad ok')                                       # one wrong form, and one more try
        self.assertIn('B end', out)
        self.assertIn('filed 6, second tries 1', out)                       # one packet of Part A, five of Part B
        names = sorted(os.listdir(f'{self.new}/packets'))
        self.assertEqual(([n for n in names if 'test_t' in n], len(names)), (['test_ta000.txt', 'test_tb000.txt'], 8))
        self.assertIn('6 packets, 6 filed before', self.drive())                       # once more: nothing is sent
        os.rename(f'{self.old}/texts.json', f'{self.new}/texts.json')
        self.real('collect', self.new)
        votes, receipts = (json.loads(p.read(f'repo/test/run/test_{n}.json')) for n in ('votes', 'receipts'))
        items = json.loads(p.read('repo/test/items.json'))['items']
        self.assertEqual((set(votes['A']['A']), set(votes['A']['B'])), ({x['id'] for x in items if x['part'] == 'test'},) * 2)
        self.assertEqual((len(votes['B']['A']), set(votes['A']['C'].values()) <= {'right', 'wrong'}, len(votes['A']['C'])), (200, True, 1))
        self.assertNotIn(p.top, json.dumps(receipts) + p.read('repo/test/run/real_ready.json'))
        os.rename(f'{self.new}/texts.json', f'{self.old}/texts.json')       # the PC has none
        self.score()

    def score(self):
        try:
            import tokenizers
            import torch
            import transformers
        except ImportError:
            self.skipTest('the scoring needs torch and transformers')
        import vectors
        p, hub = self.p, f'{self.p.top}/hub/models--intfloat--e5-small-v2/snapshots/{vectors.REVISION}'
        os.makedirs(hub)
        pairs = json.loads(p.read('repo/test/pairs.json'))
        text = json.dumps([pairs, sorted(x['sentence'] for x in json.loads(p.read('work/texts.json')))]).lower()
        words = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', *sorted(set(__import__('re').findall(r'[a-z]+|[:.]', text)) | {'query', ':', '.', 'there', 'was', 'the', 'to'})]
        torch.manual_seed(1)
        small = {'vocab_size': len(words), 'hidden_size': 8, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'intermediate_size': 8, 'max_position_embeddings': 60}
        with open(f'{hub}/vocab.txt', 'w') as f:
            f.write('\n'.join(words))
        transformers.BertTokenizerFast(f'{hub}/vocab.txt').save_pretrained(hub)
        transformers.BertModel(transformers.BertConfig(**small)).save_pretrained(hub)
        os.makedirs(f'{p.top}/bert')
        shutil.copy(f'{hub}/vocab.txt', f'{p.top}/bert')
        torch.save({k: v.clone() for k, v in transformers.BertForMaskedLM(transformers.BertConfig(**small)).state_dict().items()}, f'{p.top}/bert/weights.bin')
        sha = lambda path: hashlib.sha256(open(path, 'rb').read()).hexdigest()
        have = {f: sha(f'{hub}/{f}') for f in os.listdir(hub)}
        here = {'python': '.'.join(map(str, sys.version_info[:3])), 'numpy': __import__('numpy').__version__, 'tokenizers': tokenizers.__version__, 'torch': torch.__version__.split('+')[0], 'transformers': transformers.__version__}
        code = p.read('repo/test/vectors.py')
        a, b = code.index('FILES = {'), code.index('HOW = {')
        # The small models take the place of the real ones, so the pins are made again. In earnest these files are pinned.
        p.write('repo/test/vectors.py', code[:a].replace(', 384', ', 8') + f'FILES = {have!r}\nVERSIONS = {here!r}\n' + code[b:])
        load = f"m = BertForMaskedLM(BertConfig(**{small!r})); m.load_state_dict(torch.load(os.environ['BERT_DIR'] + '/weights.bin')); return m.eval()\n    "
        bert = p.read('repo/attention_links/bert.py')
        a = bert.index('SHA256 = {')
        bert = bert[:a] + f"SHA256 = { {n: sha(f'{p.top}/bert/{n}') for n in ('weights.bin', 'vocab.txt')}!r}\n" + bert[bert.index('}', a) + 2:]
        old = "m = BertForMaskedLM(BertConfig(attn_implementation='eager'))"
        self.assertEqual(bert.count(old), 1)
        p.write('repo/attention_links/bert.py', bert.replace(old, load + old))
        ready = json.loads(p.read('repo/test/run/real_ready.json'))
        ready['files'].update({n: sha(f'{p.mine}/{n}') for n in ('vectors.py', '../attention_links/bert.py')})
        p.write('repo/test/run/real_ready.json', ready)
        p.env.update(HF_HUB_CACHE=f'{p.top}/hub', BERT_DIR=f'{p.top}/bert')
        step = lambda name, fails=None: p.python('score_once.py', name, self.new, p.head(), fails=fails)
        step('numbers', 'something here was changed')
        p.commit()
        step('score', 'numbers has not ended well')
        with p.changed('real/audit.json', '{', '{ '):
            step('numbers', 'the votes are from another reading')
        with p.changed(f'{STATE}/vectors.json', '1.0', '1.00'):
            step('numbers', "not practice's numbers")
        with p.changed('bert/vocab.txt', 'was', 'Was'):
            step('numbers', 'not the pinned file')
        self.assertFalse(os.path.exists(f'{p.top}/{STATE}/real_numbers.json'))
        step('numbers')
        step('numbers', 'began before')
        with p.changed(f'{STATE}/real_numbers_made.json', '0.', '0.0'):
            step('score', 'not the numbers that were made')
        self.assertFalse(os.path.exists(f'{p.top}/{STATE}/real_score.json'))
        step('score')
        result = json.loads(p.read('repo/test/run/real_result.json'))
        self.assertIn(result['A']['claim'], ('the microtheories help', 'they hurt', 'inconclusive'))
        self.assertEqual(len(result['B']['MAIN: fit over types']), 3)
        self.assertNotIn(p.top, json.dumps(result))
        step('score', 'scored before')
        os.unlink(f'{p.mine}/run/real_result.json')
        step('score', 'real_score began before')                            # as after a crash

    def test_what_stops_for_good(self):
        """Nobody gets a second session but after a whole reply in a wrong form. After a stop nothing goes out, and nothing can be collected."""
        self.begun()
        p, mark = self.p, f'{STATE}/real_reading.json'
        begun = p.read(mark)
        for n, (mode, why) in enumerate((('tool', 'the log is not clean'), ('more', 'the log is not clean'), ('other', 'the log is not clean'), ('part', 'wrong form twice'), ('cut', 'cut short'), ('gone', 'a log is missing'), ('model', 'it could not be filed'),
                                         ('fail', 'exit 1'), ('bad bad', 'wrong form twice'), ('limit', 'real.py stopped'))):
            keep = f'{p.top}/keep{n}'
            shutil.copytree(self.new, keep)
            p.write(mark, begun.replace(self.new, keep))                    # each as if it were the only one
            self.old, was = keep, self.old
            self.new, new = keep, self.new
            limit = {'says': "You've hit your limit", 'code': 1} if mode == 'limit' else {}
            self.assertIn('STOPPED', self.drive({'part': 'part part', 'limit': ''}.get(mode, mode), fails=why, **limit))
            there = sorted(os.listdir(f'{keep}/receipts')), sorted(os.listdir(f'{keep}/sessions'))
            self.assertEqual(len(there[1]), {'part': 2, 'bad bad': 2, 'limit': 6}.get(mode, 1))
            self.drive(fails='stopped before')
            self.real('send', keep, 'test_a000', fails='')
            self.real('third', keep, fails='the reading was stopped')
            self.assertEqual((sorted(os.listdir(f'{keep}/receipts')), sorted(os.listdir(f'{keep}/sessions'))), there)
            self.old, self.new = was, new

    def test_which_program_runs(self):
        self.begun()
        p = self.p
        with p.changed('bin/agy', 'import json', 'import  json'):
            self.assertNotIn('STOPPED', os.listdir(self.new))
            self.drive(fails='agy is not what it was when it was set up')
        os.makedirs(f'{p.top}/first')                                       # another one that is found first, with the same files
        shutil.copy(f'{p.top}/bin/agy', f'{p.top}/first/agy')
        path = p.env['PATH']
        p.env.update(PATH=f'{p.top}/first:{path}')
        self.drive(fails='agy is not what it was when it was set up')
        p.env.update(PATH=path, AGY_BIN=f'{p.top}/first/agy', AGY_HOME=f'{p.top}/first', TURN_DIR=f'{p.top}/first')
        self.assertFalse(os.path.exists(f'{self.new}/receipts') or os.path.exists(f'{self.new}/STOPPED'))
        self.drive()                                                        # none of these settings is looked at


def real_hash():
    with open(f'{HERE}/drive.py') as f:
        return f.read().split("SYSTEM_TEXT = '")[1][:64]


class Pins(unittest.TestCase):
    def test_what_is_pinned(self):
        """Practice's pins still hold, and the test's packets are other ones."""
        was = json.loads(real.reading.data(f'{HERE}/run/ready.json'))
        self.assertEqual({f: real.reading.sha(real.reading.data(f'{HERE}/{f}')) for f in was['files']}, was['files'])
        pins, old = (json.loads(real.reading.data(f'{HERE}/{n}.json')) for n in ('real_packets', 'packets'))
        self.assertEqual((len(pins), sum('_a' in n for n in pins), len(old)), (53, 48, 11))
        self.assertFalse(set(pins.values()) & set(old.values()))
        self.assertEqual([p for p in real.PINNED if not os.path.exists(f'{HERE}/{p}')], [])
        self.assertLessEqual(set(was['files']), set(real.PINNED))

    def test_no_name_of_practice_is_left(self):
        self.assertEqual((real.reading.READY, real.after.VOTES, real.after.RECEIPTS), tuple(f'{HERE}/run/{n}.json' for n in ('real_ready', 'test_votes', 'test_receipts')))
        self.assertIs(real.after.reading, real.reading)
        self.assertIsNot(real.reading, test_reading.reading)
        self.assertTrue(all(real.reading.kind(n[:-4]) in ('A', 'B') for n in json.loads(real.reading.data(f'{HERE}/real_packets.json'))))
        self.assertEqual(len([1 for _ in chosen('B', 'test')]), 200)

    def test_noun_kinds(self):
        """By the rule of Part A: WordNet's first meaning, without a look at the sentence."""
        kinds, pairs = (json.loads(real.reading.data(f'{HERE}/{n}.json')) for n in ('noun_kinds', 'pairs'))
        self.assertEqual(set(kinds), {p[k] for p in pairs for k in ('first', 'second')})
        if 'WORDNET_ZIP' not in os.environ:
            self.skipTest('WORDNET_ZIP')
        from wordnet import WordNet
        net = WordNet(os.environ['WORDNET_ZIP'])
        self.assertEqual(kinds, {n: net.kind('noun', net.lemma('noun', n)) for n in kinds})


if __name__ == '__main__':
    unittest.main()

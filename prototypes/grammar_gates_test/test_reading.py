# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python3 test_reading.py     A rehearsal of the practice reading in a copy, with made-up sentences, programs and replies."""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import draw  # noqa: E402
import packets  # noqa: E402
import reading  # noqa: E402

# Stands in for claude, pi and grok: answers by what.json, and prints the event log of the program it is called as,
# as the real claude 2.1.358 and pi 1.3.0 did in a throwaway session.
FAKE = r'''#!/usr/bin/env python3
import json, os, re, sys, time, uuid
me, top = os.path.basename(sys.argv[0]), os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0])))
what, i = json.load(open(top + '/what.json')), str(uuid.uuid4())
if '--version' in sys.argv:
    print(what.get('version', '1.5.2')); sys.exit()
sent = open(sys.argv[sys.argv.index('--prompt-file') + 1]).read() if me == 'grok' else sys.stdin.read()
json.dump({'argv': sys.argv[1:], 'env': dict(os.environ), 'here': os.listdir('.')}, open(top + '/seen.json', 'w'))
time.sleep(what.get('sleep', 0))
ns, form = re.findall(r'^## (\d+)$', sent, re.M), what.get('form', '{} {}')
word = lambda n: what.get('change', {}).get(n) or ('50 odd' if 'points of the one named first' in sent else 'wrong' if int(n) % 3 == 0 else 'right')
reply = what['says'] if 'says' in what else ''.join(form.format(n, word(n)) + '\n' for n in ns) or ('none' if 'List the files' in sent else 'ready')
calls = what.get('calls', 0)
if me == 'pi':
    say = lambda role, content, **more: [{'type': 'message_' + k, 'message': {'role': role, 'content': content, **more}} for k in ('start', 'end')]
    by, said = {'provider': 'kimi-coding', 'model': 'k', 'thinkingLevel': 'high'}, [{'type': 'thinking', 'thinking': 'x'}, {'type': 'text', 'text': reply}] + [{'type': 'toolCall'}] * calls
    events = [{'type': 'session', 'version': 3, 'id': i, 'cwd': os.getcwd()}, {'type': 'agent_start'}, {'type': 'turn_start'}]
    events += say('system', '', sections={'preamble': sys.argv[sys.argv.index('--system-prompt') + 1], 'cwd': '<cwd>\n' + os.getcwd() + '\n</cwd>', **what.get('sections', {})})
    events += say('user', [{'type': 'text', 'text': sent + what.get('more', '')}])
    events += [*say('assistant', [], stopReason='error', **by), {'type': 'auto_retry_start'}] * what.get('busy', 0) + say('assistant', said, stopReason=what.get('stop', 'stop'), **by)
    events.insert(-1, {'type': 'message_update'})
    events += [{'type': t} for t in what.get('also', [])] + [{'type': 'turn_end'}, {'type': 'agent_end'}, {'type': 'agent_settled', 'aborted': False}]
else:
    content = [{'type': 'text', 'text': reply}] + [{'type': 'tool_use'}] * calls
    start = {'type': 'system', 'subtype': 'init', 'tools': what.get('tools', []), 'mcp_servers': [], 'model': 'm', 'plugins': [], **({'claude_code_version': what.get('version', '1')} if me == 'claude' else {})}
    said = {'type': 'assistant', 'message': {'model': what.get('model', 'm'), 'id': 'one', 'content': content}}
    events = [{**e, 'session_id': i} for e in (start, {'type': 'system', 'subtype': 'thinking_tokens'}, said, {'type': 'rate_limit_event'}, *({'type': t} for t in what.get('also', [])), {'type': 'result', 'subtype': 'success', 'num_turns': what.get('turns', 1), 'is_error': False, 'result': reply})]
if what.get('cut'):
    events.pop()
for e in events:
    print(json.dumps(e))
sys.exit(what.get('code', 0))
'''
VERBS = 'mend carry paint visit guard build count clean fetch greet hide lift move open pack pull push read ride sell send ship stop wash'.split()
KINDS = 'contact change possession'.split()


def record(n, verb):
    words = f'the crew {verb} the roof'.split()
    row = {'paragraph': f'made-up-{n}', 'sentence_at': 0, 'at': 0, 'whole': True, 'sentence': ' '.join(words) + '.', 'clause': ' '.join(words),
           'words': [{'text': w, 'lemma': w, 'kind': KINDS[n % 3], 'type': 'group' if w == 'crew' else 'artifact'} for w in words],
           'uses': [{'rule': 'transitive', 'verbs': [2], 'roles': {'agent': [0, 1], 'theme': [3, 4]}}]}
    return row


def transcript(sent, reply, **more):
    """In the shape of Gemini's program, agy 1.6.7."""
    rows = [{'step_index': 0, 'source': 'USER_EXPLICIT', 'type': 'USER_INPUT', 'status': 'DONE', 'content': f'<USER_REQUEST>\n{sent}\n</USER_REQUEST>'}, {'step_index': 1, 'source': 'MODEL', 'type': 'PLANNER_RESPONSE', 'status': 'DONE', 'content': reply, 'thinking': 'x', **more}]
    return ''.join(json.dumps(x) + '\n' for x in rows)


class Place:
    def __init__(self, top):
        self.top, self.mine, self.work, self.count = top, f'{top}/repo/test', f'{top}/work', 0
        shutil.copytree(HERE, self.mine, ignore=shutil.ignore_patterns('__pycache__', 'run', 'test_*'))
        for d in ('bin', 'work/packets', 'work/logs', 'pi', 'grok', 'npm/node_modules/plugin', 'npm/node_modules/beside'):
            os.makedirs(f'{top}/{d}')
        for name in ('claude', 'pi', 'grok', 'agy', 'node'):
            self.write(f'bin/{name}', FAKE)
            os.chmod(f'{top}/bin/{name}', 0o755)
        self.write('npm/node_modules/plugin/package.json', {'name': 'plugin', 'version': '9'})
        self.write('npm/node_modules/beside/index.js', 'x')
        self.write('pi/settings.json', {})
        self.write('pi/auth.json', 'a')
        self.write('work/local.json', {'kimi': {'folder': f'{top}/pi', 'model': 'kimi-coding/k', 'extension': f'{top}/npm/node_modules/plugin', 'region': 'global'}, 'grok': {'folder': f'{top}/grok', 'model': 'm'}})
        self.env = {**os.environ, 'PATH': f"{top}/bin:{os.environ['PATH']}", 'PYTHONDONTWRITEBYTECODE': '1', 'CLAUDE_X': 'of a session around this one', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'A_SECRET': 'not for a judge'}
        rows = [record(n, v) for n, v in enumerate(VERBS)]
        where = {v: 'practice' if n < 18 else n % 8 for n, v in enumerate(VERBS)}
        self.write('work/texts.json', rows)
        self.write('repo/test/items.json', {'items': [draw.item(r, where, 1.0) for r in rows]})
        settings = json.load(open(f'{HERE}/settings.json'))
        settings['stop']['practice'] = {'usable': 9, 'wrong': 3, 'agreement': .5, 'kappa': .1}
        settings['stop']['test'] = {'usable': 4, 'wrong': 1, 'agreement': .5, 'kappa': .1}
        code = 'import arms, hashlib, json, sys; r = json.load(open("items.json"))["items"]; print(hashlib.sha256(json.dumps([arms.deal(r, n) for n in range(2)], sort_keys=True).encode()).hexdigest())'
        settings['deals'], settings['deals_sha256'] = 2, self.python('-c', code).strip()
        self.write('repo/test/settings.json', settings)
        with self.changed('repo/test/packets.py', "'A': 50", "'A': 7", keep=True), self.changed('repo/test/reading.py', 'TIMEOUT = 1800', 'TIMEOUT = 2', keep=True):
            pass
        self.python('packets.py', 'pin', self.work)
        self.python('packets.py', 'A', 'practice', self.work, f'{self.work}/packets')
        self.python('packets.py', 'B', 'practice', f'{self.work}/packets')
        subprocess.run(['git', 'init', '-q', f'{top}/repo'], check=True)
        self.commit()

    def write(self, path, what):
        with open(f'{self.top}/{path}', 'w') as f:
            f.write(what if isinstance(what, str) else json.dumps(what))

    def read(self, path):
        with open(f'{self.top}/{path}') as f:
            return f.read()

    @contextlib.contextmanager
    def changed(self, path, old, new, keep=False):
        """A file with one thing changed, and put back after."""
        text = self.read(path)
        assert old in text, path
        self.write(path, text.replace(old, new, 1))
        yield
        if not keep:
            self.write(path, text)

    def python(self, *words, fails=None):
        r = subprocess.run([sys.executable, *map(str, words)], cwd=self.mine, capture_output=True, text=True, env=self.env)
        assert (r.returncode == 0) == (fails is None) and (fails or '') in r.stderr, (words, fails, r.stdout[-300:], r.stderr[-900:])
        return r.stdout

    def run(self, step, *words, fails=None, **what):
        self.write('what.json', what)
        return self.python('reading.py', step, self.work, *words, fails=fails)

    def commit(self):
        for c in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'x']):
            subprocess.run(['git', '-C', f'{self.top}/repo', *c], check=True)

    def names(self, third=False):
        return sorted(f[:-4] for f in os.listdir(f'{self.work}/packets') if f.startswith('practice_t') == third)

    def setups(self, third):
        for program in sorted({'claude', third}):
            self.run('setup', program)
        for name, text in (('work/logs/gemini_probe', transcript('hello', 'ready')), ('sent', 'hello'), ('reply', 'ready')):
            self.write(name, text)
        at = {'log': f'{self.work}/logs/gemini_probe', 'sent': f'{self.top}/sent', 'reply': f'{self.top}/reply'}
        row = {'program': 'gemini', 'version': '1', 'model': 'g', 'sessions': ['probe'], 'command': 'x', 'given': 'a note', 'tools_offered': 57, 'evidence': {'logs/gemini_probe': reading.sha(reading.data(at['log']))},
               'attest': reading.BY_READER_OF_SETUP, **{f'probe_{k}': p for k, p in at.items()}}
        self.write('setup.json', {**row, 'evidence': {}})
        self.run('setup', 'gemini', f'{self.top}/setup.json', fails='not what shows the setup')
        self.write('setup.json', row)
        self.run('setup', 'gemini', f'{self.top}/setup.json')
        self.run('pin', third)
        self.run('send', 'practice_a000', fails='no commit was looked at')
        self.run('start', self.head(), fails='not the commit that was looked at')
        self.commit()
        self.run('start', self.head())

    def head(self):
        return subprocess.run(['git', '-C', f'{self.top}/repo', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

    def gemini(self, name, change=None, form='{} {}', fails=None, log=None, **said):
        self.run('send', name)
        self.count += 1
        sent = self.read(f'work/packets/{name}.txt')
        usual = lambda n: '50 odd' if '_b' in name else 'wrong' if n % 3 == 0 else 'right'
        reply = ''.join(form.format(n, (change or {}).get(n, usual(n))) + '\n' for n in reading.asked(name, sent))
        self.write('reply', reply)
        self.write('log', transcript(sent, reply, response_id=str(self.count)) if log is None else log)
        self.write('said.json', {'version': '1', 'model': 'g', 'session': f'g{self.count}', 'tools_offered': 57, 'tool_calls': 0, 'attest': reading.BY_READER_OF_LOG, 'reply_file': f'{self.top}/reply',
                                 'log_file': f'{self.top}/log', 'log_sha256': reading.sha(reading.data(f'{self.top}/log')), **said})
        return self.run('file', name, f'{self.top}/said.json', fails=fails)


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self.top = tempfile.TemporaryDirectory()
        self.addCleanup(self.top.cleanup)
        self.place = Place(self.top.name)

    def whole(self, third):
        p = self.place
        p.run('send', 'practice_a000', fails='no commit was looked at')
        p.setups(third)
        names = p.names()
        self.assertEqual(names, ['practice_a000', 'practice_a001', 'practice_a002', 'practice_b000'])
        p.run('ask', names[0], 'A', fails='Gemini comes first')
        p.run('pin', third, fails='File exists')
        with p.changed('repo/test/settings.json', '"third_reader_if_apart": 30', '"third_reader_if_apart": 31'):
            p.run('send', names[0], fails='something here was changed')
        with p.changed(f'work/packets/{names[0]}.txt', 'crew', 'Crew'):
            p.run('send', names[0], fails='is not a packet for B')
            p.run('check', fails='not the pinned ones')
        self.assertIn('once more', p.gemini(names[1], form='{}: {}'))
        for name in names:
            # A and B then differ on items 0 and 9, and on sentences 1 (31 points) but not 2 (30 points)
            p.gemini(name, {1: '81 odd', 2: '20 common', 3: '50 common'} if '_b' in name else {0: 'right', 9: 'broken'})
        p.run('send', names[0], fails='is done for B')
        p.run('ask', names[0], 'B', fails='by hand')
        p.run('third', fails='is missing')
        for name in names:
            if name == names[0]:
                self.assertIn('once more', p.run('ask', name, 'A', form='{}: {}'))
            p.run('ask', name, 'A')
        p.run('ask', 'practice_ta000', 'C', fails='No such file')
        p.python('practice.py', 'collect', p.work, fails='is missing')
        # a reply or receipt of A or B that was changed after, in a fine form: no packet is made from it, and none is sent
        faults = (('replies/practice_a000_A.txt', '1 right', '1 wrong', 'of another packet or reply'), ('replies/practice_b000_B.txt', '4 50 odd', '4 99 odd', 'of another packet or reply'),
                  ('receipts/practice_a002_A.json', '"tool_calls": 0', '"tool_calls": 1', 'not a clean session'))
        for path, old, new, why in faults:
            with p.changed(f'work/{path}', old, new):
                p.run('third', fails=why)
        self.assertTrue(p.run('third').startswith('2 '))
        for path, old, new, why in faults:
            with p.changed(f'work/{path}', old, new):
                p.run('ask', 'practice_ta000', 'C', fails=why)
        twice = json.loads(p.read('work/receipts/practice_a002_A.json'))['session']
        with p.changed('work/receipts/practice_a000_A.json', json.loads(p.read('work/receipts/practice_a000_A.json'))['session'], twice):
            p.run('ask', 'practice_ta000', 'C', fails='a session read more than one packet')
        p.write('work/STOPPED', '')
        p.run('ask', 'practice_ta000', 'C', fails='stopped before')
        os.unlink(f'{p.work}/STOPPED')
        if third == 'kimi':          # what it runs or loads was replaced, with the same version
            for path, old, new in (('npm/node_modules/plugin/package.json', '"9"', '"9" '), ('npm/node_modules/beside/index.js', 'x', 'y'), ('pi/settings.json', '{}', '{"a": 1}'), ('bin/pi', 'import json', 'import  json')):
                with p.changed(path, old, new):
                    p.run('ask', 'practice_ta000', 'C', fails='not what it was when it was set up')
            for old, new in (('"global"', '"mainland-cn"'), ('kimi-coding/k"', 'kimi-coding/k2"'), (f'{p.top}/pi"', f'{p.top}/pi/"')):
                with p.changed('work/local.json', old, new):
                    p.run('ask', 'practice_ta000', 'C', fails='not what it was when it was set up')
            os.symlink(f'{p.top}/what.json', f'{p.top}/npm/node_modules/beside/more.js')
            p.run('ask', 'practice_ta000', 'C', fails='leads out of')
            os.unlink(f'{p.top}/npm/node_modules/beside/more.js')
            p.write('pi/auth.json', 'b')          # the sign-in changes by itself
        self.assertEqual(p.names(third=True), ['practice_ta000', 'practice_tb000'])
        for name, items in (('practice_ta000', [0, 9]), ('practice_tb000', [1])):
            sent = p.read(f'work/packets/{name}.txt')
            self.assertEqual(reading.asked(name, sent), items)
            with p.changed(f'work/packets/{name}.txt', f'## {items[0]}', '## 4'):
                p.run('ask', name, 'C', fails='is not a packet for C')
            p.run('ask', name, 'C', change={'0': 'right', '9': 'unsure', '1': '90 common'})
        seen = json.loads(p.read('seen.json'))
        self.assertEqual(seen['here'], [])
        self.assertNotIn('CLAUDE_X', seen['env'])
        if third != 'claude':
            self.assertNotIn('A_SECRET', seen['env'])
            self.assertNotEqual(seen['env']['HOME'], os.environ.get('HOME'))
        p.python('practice.py', 'collect', p.work, fails='audit.json is missing')
        for path, old, new, why in (('logs/practice_a001_A.log', 'right', 'wrong', 'is not the log of its receipt'), ('logs/practice_a000_A.bad.log', 'right', 'wrong', 'is not the log of its receipt'), ('logs/practice_a001_B.log', 'right', 'wrong', 'is not the log of its receipt'),
                                    (f'logs/setup_{third}_none.log', 'none', 'None', 'is not the log that the setup was shown with'), ('logs/gemini_probe', 'hello', 'hallo', 'is not the log that the setup was shown with')):
            with p.changed(f'work/{path}', old, new):
                p.run('audit', fails=why)
        log = p.read('work/logs/practice_a001_A.log')
        p.write('work/logs/practice_a001_A.log', log[:-9])
        p.run('audit', fails='is not the log of its receipt')
        # even if its receipt was changed to go with the shorter log
        receipt = 'work/receipts/practice_a001_A.json'
        with p.changed(receipt, json.loads(p.read(receipt))['log'], reading.sha(log[:-9])):
            p.run('audit', fails='cut short')
        p.write('work/logs/practice_a001_A.log', log)
        p.write('work/logs/other.failed.log', '')
        p.run('audit', fails='logs that no receipt speaks of')
        os.unlink(f'{p.work}/logs/other.failed.log')
        p.run('audit')
        audit = json.loads(p.read('work/audit.json'))
        with p.changed('work/audit.json', audit['files']['replies/practice_a000_A.txt'], 'x'):
            p.python('practice.py', 'collect', p.work, fails='the audit is of other files')
        for path, old, new, why in (('replies/practice_a000_A.txt', 'wrong', 'right', 'of another packet or reply'), ('receipts/practice_a000_B.json', '"tool_calls": 0', '"tool_calls": 1', 'not a clean session'),
                                    ('receipts/practice_a000_A.bad.json', '"session": "', '"session": "x', 'not the receipt of its first try'), ('receipts/practice_ta000_C.json', '"model": "', '"model": "x', 'not the setup that was shown'),
                                    ('setup/gemini.json', 'a note', 'no note', 'not what was pinned'), ('receipts/practice_a001_B.try2.json', '"started": "2', '"started": "3', 'not its receipt')):
            with p.changed(f'work/{path}', old, new):
                p.python('practice.py', 'collect', p.work, fails=why)
        p.write('work/replies/practice_a000_D.txt', '')
        p.python('practice.py', 'collect', p.work, fails='files that nobody was asked for')
        os.unlink(f'{p.work}/replies/practice_a000_D.txt')
        p.python('practice.py', 'collect', p.work)
        votes, receipts = json.loads(p.read('repo/test/run/practice_votes.json')), p.read('repo/test/run/practice_receipts.json')
        self.assertEqual(sorted(votes['A']['C'].values()), ['right', 'unsure'])
        self.assertEqual(list(votes['B']['C'].values()), [90])
        self.assertEqual(sorted(set(votes['world']['B'].values())), ['common', 'odd'])
        self.assertNotIn('"model"', receipts)
        self.assertNotIn(p.top, receipts + p.read('repo/test/run/ready.json'))
        self.assertIn(third, receipts)
        return p

    def test_kimi_and_settling(self):
        p = self.whole('kimi')
        seen = json.loads(p.read('seen.json'))
        self.assertEqual((seen['env']['PI_CODING_AGENT_DIR'], seen['env']['KIMI_CODE_REGION']), (f'{p.top}/pi', 'global'))
        items = [x['id'] for x in json.loads(p.read('repo/test/items.json'))['items'] if x['part'] == 'practice']
        p.write('vectors.json', {i: [n % 5, n % 7, n % 3] for n, i in enumerate(items)})
        p.python('practice.py', 'settle', p.work, f'{p.top}/vectors.json', fails='commit practice_votes.json first')
        p.commit()
        with p.changed('repo/test/run/practice_votes.json', '"right"', '"wrong"', keep=True):
            p.commit()
            p.python('practice.py', 'settle', p.work, f'{p.top}/vectors.json', fails='not those of the replies')
        os.unlink(f'{p.mine}/run/practice_votes.json')
        os.unlink(f'{p.mine}/run/practice_receipts.json')
        p.python('practice.py', 'collect', p.work)
        p.commit()
        p.python('practice.py', 'settle', p.work, f'{p.top}/vectors.json')
        settled = json.loads(p.read('repo/test/run/settled.json'))
        self.assertEqual(settled['from']['practice_votes.json'], reading.sha(reading.data(f'{p.mine}/run/practice_votes.json')))
        self.assertEqual(set(settled['penalty']), set(json.loads(p.read('repo/test/settings.json'))['penalty']))
        p.python('practice.py', 'settle', p.work, f'{p.top}/vectors.json', fails='settled before')

    def test_numbers_and_penalties_once(self):
        """vectors.py with a small model that was never trained, in the place where the real one would be."""
        try:
            import tokenizers
            import torch
            import transformers
        except ImportError:
            self.skipTest('needs torch and transformers')
        import vectors
        p = self.whole('kimi')
        folder = f'{p.top}/hub/models--intfloat--e5-small-v2/snapshots/{vectors.REVISION}'
        os.makedirs(folder)
        words = sorted({w for t in json.loads(p.read('work/texts.json')) for w in t['sentence'].lower().rstrip('.').split()})
        with open(f'{folder}/vocab.txt', 'w') as f:
            f.write('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'query', ':', '.', *words]))
        transformers.BertTokenizerFast(f'{folder}/vocab.txt').save_pretrained(folder)
        torch.manual_seed(1)
        transformers.BertModel(transformers.BertConfig(vocab_size=len(words) + 8, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=8, max_position_embeddings=40)).save_pretrained(folder)
        have = {f: reading.sha(reading.data(f'{folder}/{f}')) for f in os.listdir(folder)}
        code = p.read('repo/test/vectors.py')
        a, b = code.index('FILES = {'), code.index('HOW = {')
        here = {'python': '.'.join(map(str, sys.version_info[:3])), 'numpy': __import__('numpy').__version__, 'tokenizers': tokenizers.__version__, 'torch': torch.__version__.split('+')[0], 'transformers': transformers.__version__}
        p.write('repo/test/vectors.py', code[:a].replace(', 384', ', 8') + f'FILES = {have!r}\nVERSIONS = {here!r}\n' + code[b:])
        p.env.update(HF_HUB_CACHE=f'{p.top}/hub', HOME=f'{p.top}/home')
        state = 'home/.local/state/unifyweaver/grammar_gates_test'
        head = lambda: subprocess.run(['git', '-C', p.mine, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        step = lambda name, fails=None, commit=None: p.python('vectors.py', name, p.work, commit or head(), fails=fails)
        step('embed', 'not the commit that was looked at')
        p.commit()
        step('embed', 'not the commit that was looked at', '0' * 40)
        step('settle', 'embed has not ended well')
        with p.changed('work/audit.json', '{', '{ '):
            step('embed', 'the votes are from another reading')
        with p.changed('work/replies/practice_a000_A.txt', '\n', ' \n'):
            step('embed', 'the audit is of other files')
        place = f'hub/models--intfloat--e5-small-v2/snapshots/{vectors.REVISION}'
        with p.changed(f'{place}/config.json', '{', '{ '):
            step('embed', 'not the pinned model')
        p.write(f'{place}/modeling.py', '')
        step('embed', 'could change how the model loads')
        os.unlink(f'{folder}/modeling.py')
        self.assertFalse(os.path.exists(f'{p.top}/{state}'))                # a refusal leaves no mark
        os.rename(f'{p.work}/texts.json', f'{p.top}/texts.json')            # not on that machine
        step('embed')
        step('embed', 'began before')
        shutil.copytree(p.work, f'{p.top}/work2')                           # another WORK is no way round
        p.python('vectors.py', 'embed', f'{p.top}/work2', head(), fails='began before')
        made = json.loads(p.read(f'{state}/vectors.json'))
        self.assertEqual({len(v) for v in made.values()}, {8})
        for path, old, new, why in (('vectors.json', '0.', '0.0', 'not the numbers that were made'), ('made.json', '"size": 8', '"size": 9', 'not the numbers that were made'), ('embed.json', '"batch": 32', '"batch": 1', 'made from something else')):
            with p.changed(f'{state}/{path}', old, new):
                step('settle', why)
        self.assertFalse(os.path.exists(f'{p.top}/{state}/settle.json'))
        step('settle')
        settled, record = (json.loads(p.read(f'repo/test/run/{n}.json')) for n in ('settled', 'practice_vectors'))
        self.assertEqual((record['settled'], record['embed']['inputs']['commit'], record['made']['vectors']), (reading.sha(reading.data(f'{p.mine}/run/settled.json')), head(), settled['from']['vectors']))
        self.assertNotIn(p.top, json.dumps(record))
        step('settle', 'settled before')
        for n in ('settled', 'practice_vectors'):
            os.unlink(f'{p.mine}/run/{n}.json')
        step('settle', 'settle began before')                               # as after a crash
        os.rename(f'{p.top}/texts.json', f'{p.work}/texts.json')
        p.python('practice.py', 'settle', p.work, f'{p.top}/{state}/vectors.json')
        self.assertEqual(json.loads(p.read('repo/test/run/settled.json')), settled)

    def test_grok(self):
        seen = json.loads(self.whole('grok').read('seen.json'))
        self.assertEqual((seen['env']['GROK_MEMORY'], seen['argv'][seen['argv'].index('--tools') + 1]), ('0', ''))

    def test_what_a_setup_refuses(self):
        p = self.place
        p.run('pin', 'kimi', fails='setup/')
        for program, what, why in (('claude', {'says': 'Ready!'}, 'did not say ready and nothing else'), ('claude', {'says': 'ready'}, 'did not say none and nothing else'), ('kimi', {'says': 'ready'}, 'did not say none and nothing else'),
                                   ('claude', {'cut': 1}, 'the log is not whole'), ('claude', {'turns': 2}, 'not one whole answer'), ('claude', {'also': ['system']}, 'did more than answer'), ('kimi', {'cut': 1}, 'not one message and one answer'),
                                   ('kimi', {'busy': 1}, 'not one message and one answer'), ('kimi', {'sections': {'date': 'today'}}, 'the system message has more'),
                                   ('claude', {'tools': ['Read']}, 'was given tools'), ('grok', {'tools': ['bash']}, 'was given tools'), ('grok', {'model': 'n'}, 'another model'), ('grok', {'calls': 1}, 'a tool was asked for'),
                                   ('kimi', {'calls': 1}, 'a tool was asked for'), ('kimi', {'also': ['tool_execution_start']}, 'a tool was asked for'), ('kimi', {'also': ['entry_appended']}, 'not one message and one answer'),
                                   ('kimi', {'more': ' and a note'}, 'not given the packet and nothing else'), ('kimi', {'stop': 'length'}, 'not one whole answer'), ('kimi', {'code': 1}, 'the program stopped')):
            with self.subTest(program, **what):
                p.run('setup', program, fails=why, **what)
                shutil.rmtree(f'{p.work}/logs')
                self.assertFalse(os.path.exists(f'{p.work}/setup/{program}.json'))
        for program, name in (('kimi', 'pi/APPEND_SYSTEM.md'), ('grok', 'grok/AGENTS.md')):
            p.write(name, 'Be kind.')
            p.run('setup', program, fails='has more than its sign-in')
        os.unlink(f'{p.top}/pi/APPEND_SYSTEM.md')
        p.run('setup', 'kimi')

    def test_what_stops_all_of_it(self):
        p = self.place
        p.setups('kimi')
        for k, (how, why) in enumerate((({'tool_calls': 1}, 'a tool was asked for'), ({'log': ''}, 'the log is missing'), ({'log': '["another"]'}, 'the log is missing'), ({'log_sha256': '0'}, 'the log is missing'), ({'version': '2'}, 'not the version'))):
            p.gemini('practice_a000', fails=why, **how)
            for name in ('practice_a000', 'practice_a001'):
                p.run('send', name, fails='stopped before')
            p.python('practice.py', 'collect', p.work, fails='stopped')
            for d in ('receipts', 'replies', 'logs'):
                shutil.rmtree(f'{p.work}/{d}', ignore_errors=True)
            os.unlink(f'{p.work}/STOPPED')

    def test_a_try_without_a_receipt_is_the_last(self):
        p = self.place
        p.setups('kimi')
        p.run('send', 'practice_a000')
        p.run('send', 'practice_a001', fails='practice_a000_B was sent already and has no receipt')
        shutil.rmtree(f'{p.work}/receipts')
        for name in p.names():
            p.gemini(name)
        p.run('ask', 'practice_a000', 'A', sleep=9, fails='TimeoutExpired')
        self.assertTrue(os.path.exists(f'{p.work}/logs/practice_a000_A.try1.failed.log'))
        for name in ('practice_a000', 'practice_a001'):
            p.run('ask', name, 'A', fails='ask first')

    def test_twice_in_a_wrong_form(self):
        p = self.place
        p.setups('kimi')
        p.gemini('practice_a000', form='{}: {}')
        self.assertIn('twice', p.gemini('practice_a000', form='{}: {}'))
        p.run('send', 'practice_a001', fails='wrong form twice')


# What pi 1.3.0 printed on John's PC on Jan 1 for the message 'Say the word ready and nothing else.', without the growing bits of the answer and the token counts
PI = r'''{"type":"session","version":3,"id":"01a2d37c-0437-75a6-8ebb-c18d1a3e7156","timestamp":"2027-01-01T23:00:49.847Z","cwd":"/tmp/tmpezvpiosg/empty"}
{"type":"agent_start"}
{"type":"turn_start"}
{"type":"message_start","message":{"role":"system","content":"","sections":{"preamble":"You answer what the message asks.","cwd":"<cwd>\n/tmp/tmpezvpiosg/empty\n</cwd>"},"timestamp":1798844449963}}
{"type":"message_end","message":{"role":"system","content":"","sections":{"preamble":"You answer what the message asks.","cwd":"<cwd>\n/tmp/tmpezvpiosg/empty\n</cwd>"},"timestamp":1798844449963}}
{"type":"message_start","message":{"role":"user","content":[{"type":"text","text":"Say the word ready and nothing else."}],"timestamp":1798844449963}}
{"type":"message_end","message":{"role":"user","content":[{"type":"text","text":"Say the word ready and nothing else."}],"timestamp":1798844449963}}
{"type":"message_start","message":{"role":"assistant","content":[{"type":"thinking","thinking":"The user has","thinkingSignature":"reasoning_content"}],"api":"openai-completions","provider":"kimi-coding","model":"k3","stopReason":"pending"}}
{"type":"message_update","assistantMessageEvent":{"type":"text_delta","contentIndex":1,"delta":"ready"}}
{"type":"message_end","message":{"role":"assistant","content":[{"type":"thinking","thinking":"I should just comply.","thinkingSignature":"reasoning_content"},{"type":"text","text":"ready"}],"api":"openai-completions","provider":"kimi-coding","model":"k3","stopReason":"stop","rawStopReason":"stop","durationMs":2434,"thinkingLevel":"medium"}}
{"type":"turn_end","toolResults":[]}
{"type":"agent_end","messages":[],"willRetry":false}
{"type":"agent_settled","aborted":false}
'''


class Logs(unittest.TestCase):
    def test_a_real_log_of_pi(self):
        sent = reading.PROBES['ready'].encode()
        self.assertEqual(reading.read_pi_log(PI.encode(), sent), ('ready', {'model': 'kimi-coding/k3  thinking medium', 'session': '01a2d37c-0437-75a6-8ebb-c18d1a3e7156', 'tools_offered': -1, 'tool_calls': 0, 'attest': reading.BY_PROGRAM}))
        lines = PI.splitlines(keepends=True)
        for bad in (PI[:-1], ''.join(lines[:-1]), ''.join(lines[1:]), ''.join(lines[:3] + lines[5:]), ''.join(lines[:3] + lines[5:7] + lines[3:5] + lines[7:]), PI + lines[-1], ''.join(lines[:-3] + lines[5:10] + lines[-3:]),
                    PI.replace('"aborted":false', '"aborted":true'), PI.replace('empty\\n</cwd>"}', 'empty\\n</cwd>","skills":"x"}'), PI.replace('"preamble":"You', '"preamble":"Be kind. You'), PI.replace('tmpezvpiosg/empty\\n', 'home\\n')):
            self.assertNotEqual(bad, PI)
            with self.assertRaises(SystemExit):
                reading.read_pi_log(bad.encode(), sent)
        with self.assertRaises(SystemExit):
            reading.read_pi_log(PI.encode(), sent + b' Or not.')

    def test_a_log_belongs_to_a_message_and_a_reply(self):
        sent, reply = 'Judge\n this.\n', '3 right\n4 wrong\n'
        some = transcript(sent, reply)
        first, last = some.splitlines(keepends=True)
        self.assertTrue(reading.whole(some.encode(), 'Judge this.', reply))
        for bad in ((some, 'Judge that.', reply), (some, sent, '3 wrong\n4 wrong'), (some, sent, '3 right'), (some, sent, ' '), (last + first, sent, reply), (first, sent, reply), (some + last, sent, reply), (first + last.replace('DONE', 'ERROR'), sent, reply),
                    (transcript(sent, reply, tool_calls=[]), sent, reply), (first + '{"source": "MODEL", "type": "VIEW_FILE", "status": "DONE"}\n' + last, sent, reply), ('["another"]\n', sent, reply)):
            self.assertFalse(reading.whole(bad[0].encode(), *bad[1:]))
        for cut in (some[:-1], some[:-9] + '\n'):
            with self.assertRaises(SystemExit):
                reading.whole(cut.encode(), sent, reply)

    def test_names(self):
        self.assertEqual([reading.kind(n) for n in ('practice_a000', 'practice_ta001', 'practice_b000', 'practice_tb000')], list('AABB'))
        for bad in ('test_a000', 'practice_c000', 'practice_a000_A', '../practice_a000'):
            with self.assertRaises(SystemExit):
                reading.kind(bad)

    def test_who_goes_to_the_third(self):
        self.assertTrue(reading.differ('A', 'right', 'broken'))
        self.assertFalse(reading.differ('B', (50, 'odd'), (80, 'common')))
        self.assertTrue(reading.differ('B', (50, 'odd'), (81, 'odd')))

    def test_a_real_packet_is_read_back(self):
        for name, text in packets.made('B', 'practice').items():
            self.assertEqual(reading.asked(name[:-4], text.decode()), list(range(40)))


if __name__ == '__main__':
    unittest.main()

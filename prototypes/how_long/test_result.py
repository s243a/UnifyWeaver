# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A rehearsal of the whole test in a copy, with made-up sentences, scores and replies."""
import contextlib
import gzip
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip('spacy')
pytest.importorskip('torch')
pytest.importorskip('transformers')
if not shutil.which('swipl'):
    pytest.skip('needs SWI-Prolog', allow_module_level=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gather  # noqa: E402
import packets  # noqa: E402
import practice  # noqa: E402
import reading  # noqa: E402
import result  # noqa: E402

NAMES = 'Oslo Rome Paris Lima Quito Cairo Delhi Milan Turin Porto Leeds Derby'.split()
FAKE = '''#!/usr/bin/env python3
# Stands in for the real program: answers from what.json, and prints the same kind of event log.
import json, os, re, sys, time, uuid
sent, what, i = sys.stdin.read(), json.load(open(os.environ['WHAT'])), str(uuid.uuid4())
time.sleep(what.get('sleep', 0))
ns = re.findall(r'^## (\\d+)$', sent, re.M)
reply = ''.join(what.get('form', '{} {}').format(n, what.get('change', {}).get(n, ('yes', 'no', 'unknown')[int(n) % 5 % 3])) + '\\n' for n in ns) or 'ready'
content = [{'type': 'text', 'text': reply}] + [{'type': 'tool_use'}] * what.get('calls', 0)
for e in ({'type': 'system', 'subtype': 'init', 'tools': what.get('tools', []), 'mcp_servers': [], 'model': 'm[1m]', 'claude_code_version': what.get('version', '1'), 'plugins': [{'path': 'builtin'}]},
          {'type': 'assistant', 'message': {'model': 'm', 'content': content}}, {'type': 'result', 'is_error': False, 'result': reply}):
    print(json.dumps({**e, 'session_id': i}))
sys.exit(what.get('code', 0))
'''


def rows():
    out = [{'id': f'a{i}', 'title': f'The mill of {n}', 'text': f'The old mill in {n} made paper from {1900 + 3 * i} to {1912 + 3 * i} and it was a school from {1950 + i} to {1981 + 2 * i}.'} for i, n in enumerate(NAMES)]
    return out + [{'id': f'b{i}', 'title': f'The club of {n}', 'text': f'The football club of {n} played in the same town for {10 + i} years.'} for i, n in enumerate(NAMES)]


def test_a_text_an_article_and_an_id_are_taken_once():
    a, b, c, d = rows()[:4]
    again = [a, dict(a, id='x', title='X', text=a['text'].replace(' ', '  ')), dict(b, title=a['title']), dict(c, id=a['id']), d]
    assert gather.once(again, set()) == [a, d]
    assert gather.once(again, {gather.digest(a['text'])}) == [again[2], again[3], d]


def test_every_kind_of_earlier_text_is_left_out():
    seen = gather.earlier()
    for p in ('search_lists/run/seen_texts.json', 'date_filter/run/earlier_texts.json', 'how_long/run/practice_texts.json'):
        assert set(result.read(f'{HERE}/../{p}')) <= seen
    for p in ('date_filter/run/practice.jsonl', 'date_filter/run/items.jsonl', 'how_long/run/practice.jsonl'):
        with open(f'{HERE}/../{p}') as f:
            assert {json.loads(x)['text'] for x in f} <= seen


def test_the_two_groups():
    some = [{'i': i, 'differ': i % 10 == 0} for i in range(1000)]
    out = gather.pick(some)
    assert len({x['i'] for x in out}) == len(out) and sum(x['group'] == 'random' for x in out) == 600
    assert {x['i'] for x in out if x['differ']} == {x['i'] for x in some if x['differ']} and all(x['differ'] for x in out if x['group'] == 'more')
    assert sum(x['group'] == 'more' for x in gather.pick([{'i': i, 'differ': True} for i in range(1000)])) == 100


def test_the_weights_are_those_of_practice():
    assert result.read(result.TRAINED) == result.trained()


def test_what_a_reply_must_look_like():
    assert packets.answers('3 yes\n4 unknown\n', [3, 4]) == {3: 'yes', 4: 'unknown'}
    for bad in ('3 yes', '4 unknown\n3 yes', '3 yes\n4 maybe', 'Here:\n3 yes\n4 no', '3 yes\n4 no\n4 no', '3 yes, 4 no', ''):
        assert packets.answers(bad, [3, 4]) is None


def test_a_packet_holds_the_statement_and_nothing_else():
    x = {'sentence': 'Ann was mayor from 1995 to 1999.', 'clause': 'Ann was mayor', 'when': 'for more than 7 years', 'statement': 'Ann was mayor for more than 7 years.', 'prolog': 'no', 'rule': 'own'}
    assert packets.packet([(7, x)])[len(packets.book()) + len(packets.ASK):] == '\n## 7\nsentence: Ann was mayor from 1995 to 1999.\nevent: Ann was mayor\nlength: for more than 7 years\n'
    for bad in ({'when': 'for more than 8 years'}, {'sentence': 'Ann was mayor.\n## 8'}):
        with pytest.raises(ValueError):
            packets.packet([(7, {**x, **bad})])


def log(**change):
    start = {'type': 'system', 'subtype': 'init', 'session_id': 's', 'tools': [], 'mcp_servers': [], 'model': 'm[1m]', 'claude_code_version': '1', 'slash_commands': [], 'skills': [], 'plugins': [{'name': 'x', 'path': 'builtin'}]}
    said = {'type': 'assistant', 'session_id': 's', 'message': {'model': 'm', 'content': [{'type': 'text', 'text': '0 yes'}]}}
    end = {'type': 'result', 'session_id': 's', 'is_error': False, 'result': '0 yes'}
    return '\n'.join(json.dumps(e) for e in ({'type': 'other', 'session_id': 's'}, {**start, **change.get('start', {})}, {**said, **change.get('said', {})}, {**end, **change.get('end', {})})).encode()


def test_what_the_log_must_show():
    reply, said = reading.read_log(log())
    assert reply == '0 yes' and said == {'version': '1', 'model': 'm[1m]', 'session': 's', 'tools_offered': 0, 'tool_calls': 0, 'attest': packets.BY_PROGRAM}
    assert reading.read_log(log(said={'message': {'model': 'm', 'content': [{'type': 'tool_use'}]}}))[1]['tool_calls'] == 1
    for bad in ({'start': {'tools': ['Read']}}, {'start': {'skills': ['x']}}, {'start': {'plugins': [{'name': 'x', 'path': '/home'}]}}, {'end': {'is_error': True}}, {'end': {'type': 'other'}}, {'end': {'session_id': 't'}},
                {'said': {'message': {'model': 'n', 'content': []}}}):
        with pytest.raises(SystemExit):
            reading.read_log(log(**bad))


def test_a_log_belongs_to_a_message_and_a_reply():
    some = b'{"a": [{"text": "<user> Judge\\n this. </user>"}]}\n{"b": "3 yes\\n4 no"}'
    assert reading.holds(some, 'Judge this.\n', '3 yes\n4 no\n')
    for bad in ((some, 'Judge that.', '3 yes'), (some, 'Judge this.', '3 no'), (some[:-3], 'Judge this.', '3 yes'), (b'', 'Judge this.', '3 yes'), (some, 'Judge this.', ' ')):
        assert not reading.holds(*bad)


@pytest.mark.parametrize('answers', [('yes', 'no'), ('yes',), ('no',), ('broken', 'unknown'), ('broken',)])
@pytest.mark.parametrize('group', ['random', 'more'])
def test_an_empty_group_does_not_stop_the_count(answers, group):
    some = [{**x, 'n': n, 'group': group} for n, x in enumerate(practice.rows()[:24])]
    votes = {str(n): {'A': a, 'B': a} for n in range(24) for a in [answers[n // 2 % len(answers)]]}
    said = result.text_of(some, votes, result.read(result.TRAINED), {})
    assert 'FIRST' in said and 'nan' not in said and 'it helps' not in said


class Place:
    def __init__(self, top):
        self.top, self.mine, self.work, self.sessions = top, top / 'prototypes/how_long', top / 'work', 0
        (top / 'bin').mkdir()
        (top / 'bin/claude').write_text(FAKE)
        (top / 'bin/claude').chmod(0o755)
        self.env = {**os.environ, 'PATH': f"{top / 'bin'}:{os.environ['PATH']}", 'WHAT': str(top / 'what.json')}

    def run(self, *words, fails=None):
        r = subprocess.run([sys.executable, *map(str, words)], cwd=self.mine, capture_output=True, text=True, env=self.env)
        assert (r.returncode == 0) == (fails is None) and (fails or '') in r.stderr, r.stderr[-900:]
        return r.stdout

    def step(self, name, fails=None):
        return self.run('result.py', name, self.work, *([self.top / 'relever'] if name == 'freeze' else []), fails=fails)

    def commit(self):
        for c in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'x']):
            subprocess.run(['git', '-C', self.top, *c], check=True)

    def claude(self, *words, fails=None, **what):
        (self.top / 'what.json').write_text(json.dumps(what))
        return self.run('reading.py', *words[:1], self.work, *words[1:], fails=fails)

    def write(self, **files):
        for f, text in files.items():
            (self.top / f).write_text(text if isinstance(text, str) else json.dumps(text))

    def setups(self):
        self.claude('setup', 'claude')
        self.write(log=json.dumps(['hello', 'ready']), sent='hello', reply='ready')
        row = {'program': 'gemini', 'version': '1', 'model': 'g', 'session': 'probe', 'command': 'x', 'given': 'a note', 'tools_offered': 57, 'evidence': {str(self.top / 'log'): result.sha(self.top / 'log')}, 'attest': packets.BY_READER_OF_SETUP,
               **{f'probe_{k}': str(self.top / k) for k in ('log', 'sent', 'reply')}}
        self.write(**{'setup.json': {**row, 'evidence': {}}})
        self.run('reading.py', 'setup', self.work, 'gemini', self.top / 'setup.json', fails='not what shows the setup')
        self.write(**{'setup.json': row})
        self.run('reading.py', 'setup', self.work, 'gemini', self.top / 'setup.json')

    def gemini(self, name, change=None, form='{} {}', fails=None, log=None, **said):
        self.run('reading.py', 'send', self.work, name)
        self.sessions += 1
        sent = (self.work / f'packets/{name}.txt').read_text()
        reply = ''.join(form.format(n, (change or {}).get(n, ('yes', 'no', 'unknown')[n % 5 % 3])) + '\n' for n in packets.asked(sent))
        self.write(reply=reply, log=json.dumps([sent, reply, self.sessions]) if log is None else log)
        self.write(**{'said.json': {'version': '1', 'model': 'g', 'session': f'g{self.sessions}', 'tools_offered': 57, 'tool_calls': 0, 'attest': packets.BY_READER_OF_LOG, 'reply_file': str(self.top / 'reply'), 'log_file': str(self.top / 'log'),
                                    'log_sha256': result.sha(self.top / 'log'), **said}})
        return self.run('reading.py', 'file', self.work, name, self.top / 'said.json', fails=fails)

    @contextlib.contextmanager
    def fault(self, path, old, new):
        """A file with one thing changed, and put back after."""
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, new, 1))
        yield
        path.write_text(text)


@pytest.fixture
def place(tmp_path):
    """A copy with its own small corpus, up to the packets."""
    there, work, corpus = (tmp_path / n for n in ('prototypes', 'work', 'relever/data/corpus'))
    keep = shutil.ignore_patterns('__pycache__', '.pytest_cache', 'frozen.json', 'votes.json', 'receipts.json', 'result.txt')
    for d in ('date_filter', 'how_long', 'missing_rules', 'other_wordings', 'attention_links', 'fallback_rules'):
        shutil.copytree(f'{HERE}/../{d}', there / d, ignore=keep)
    for d in (there / 'search_lists/run', work / 'packets', work / 'scores', corpus):
        d.mkdir(parents=True)
    shutil.copy(f'{HERE}/../search_lists/run/seen_texts.json', there / 'search_lists/run')
    (there / 'how_long/run/items.jsonl').unlink(missing_ok=True)
    (tmp_path / '.gitignore').write_text('work\nrelever\n__pycache__\nreply\nlog\nsent\n*.json\n!prototypes/**/*.json\nbin\n')
    for k in (0, 1):
        with gzip.open(corpus / f'{k}.jsonl.gz', 'wt') as f:
            f.writelines(json.dumps({'_id': r['id'], 'title': r['title'], 'text': r['text']}) + '\n' for r in rows()[k::2])
    p = Place(tmp_path)
    size = p.mine / 'packets.py'
    size.write_text(size.read_text().replace('SIZE, ANSWERS = 70', 'SIZE, ANSWERS = 9'))
    limit = p.mine / 'reading.py'
    limit.write_text(limit.read_text().replace('1800', '2'))
    p.run('gather.py', 'pin', tmp_path / 'relever', 1, 24)
    subprocess.run(['git', 'init', '-q', tmp_path], check=True)
    p.commit()
    p.run('gather.py', 'sentences', tmp_path / 'relever', work / 'sentences.json')
    p.run('gather.py', 'items', work / 'sentences.json', work / 'items.json')
    items = result.read(work / 'items.json')['items']
    assert 12 <= len(items) <= 23 and {x['lengths'] for x in items} == {1, 2}
    for k in (0, 1):
        result.score_model.part(work / 'items.json', work / 'scores', k, 2, [1.0, -1.0, 2.0] * len(items[k::2]), result.old.weights())
    p.run('packets.py', work / 'items.json', work / 'packets')
    return p


def test_what_stops_the_freeze(place):
    w = place.work
    with place.fault(w / 'scores/part1of2.json', f'"items": "{result.sha(w / "items.json")[:8]}', '"items": "00000000'):
        place.step('freeze', fails='of other items or another model')
    with place.fault(w / 'packets/q000.txt', 'length: for', 'length:  for'):
        place.step('freeze', fails='the packets are not the items')
    with place.fault(w / 'sentences.json', 'The ', 'the '):
        place.step('freeze', fails='not what the corpus gives')
    with place.fault(w / 'items.json', '"prolog": "', '"prolog": "x'):
        place.step('freeze', fails='not what the draw gives')
    with place.fault(place.mine / 'arms.py', '# SPDX', '#  SPDX'):
        place.step('freeze', fails='commit the code first')
    (w / 'replies').mkdir()
    place.step('freeze', fails='replies is there already')


def test_rehearsal(place):
    w, mine = place.work, place.mine
    place.step('freeze')
    place.step('collect', fails='commit frozen.json')
    place.commit()
    assert 'as frozen' in place.run('reading.py', 'check', w)
    place.setups()
    place.claude('claude', 'q000', 'A', fails='Gemini comes first')
    with place.fault(w / 'packets/q000.txt', 'yes', 'Yes'):
        place.run('reading.py', 'check', w, fails='not the frozen ones')
        place.step('third', fails='not the frozen ones')
        place.run('reading.py', 'send', w, 'q000', fails='is not a packet for B')
    names = sorted(f[:-4] for f in os.listdir(w / 'packets'))
    assert 'once more' in place.gemini('q001', form='{}: {}')
    for name in names:
        place.gemini(name, {0: 'broken', 3: 'no'})
    place.run('reading.py', 'send', w, 'q000', fails='is done for B')
    place.run('reading.py', 'claude', w, 'q000', 'B', fails='Claude is A or C')
    with place.fault(w / 'packets/q000.txt', 'yes', 'Yes'):
        place.claude('claude', 'q000', 'A', fails='is not a packet for A')
    for name in names:
        if name == 'q000':
            assert 'once more' in place.claude('claude', name, 'A', form='{}: {}')
        place.claude('claude', name, 'A')
    place.claude('claude', 'q000', 'A', fails='is done for A')
    place.claude('claude', 't000', 'C', fails='No such file')
    receipt, bad = w / 'receipts/q000_A.json', w / 'receipts/q000_A.bad.json'
    for path, old, new, why in ((w / 'replies/q000_A.txt', 'yes', 'no', 'of another packet or reply'), (w / 'receipts/q000_B.json', '"tool_calls": 0', '"tool_calls": 1', 'not a clean session'), (bad, '"session": "', '"session": "x', 'not the receipt of its first try'),
                                (bad, '"version": "1"', '"version": "2"', 'not the setup that was shown'), (w / 'replies/q000_A.bad.txt', ':', '', 'of another packet or reply'), (receipt, '"version": "1"', '"version": "2"', 'not the setup that was shown'),
                                (w / 'receipts/q000_A.try2.json', '"started": "2', '"started": "3', 'not its receipt'), (w / 'setup/gemini.json', 'a note', 'no note', 'not the setup that was shown')):
        with place.fault(path, old, new):
            place.step('third', fails=why)
    place.step('collect', fails='run third first')
    assert place.step('third').startswith('2 ')
    assert packets.asked((w / 'packets/t000.txt').read_text()) == [0, 3]
    place.step('collect', fails='is missing')
    with place.fault(w / 'packets/t000.txt', '## 3', '## 4'):
        place.claude('claude', 't000', 'C', fails='is not a packet for C')
    place.claude('claude', 't000', 'C')
    extra = w / 'replies/q000_D.txt'
    extra.write_text('')
    place.step('collect', fails='files that nobody was asked for')
    extra.unlink()
    last = json.loads((w / 'receipts/t000_C.json').read_text())['session']
    with place.fault(w / 'receipts/t000_C.json', last, json.loads(receipt.read_text())['session']):
        place.step('collect', fails='a session read more than one packet')
    place.step('collect')
    said = (mine / 'run/receipts.json').read_text()
    assert '"model"' not in said and packets.BY_READER_OF_SETUP in said and last in said
    place.step('score', fails='commit the votes')
    place.commit()
    place.step('again', fails='not scored yet')
    with place.fault(w / 'replies/t000_C.txt', '0 yes', '0 no'):
        place.step('score', fails='of another packet or reply')
    said = place.step('score')
    assert 'FIRST' in said and 'inconclusive (too few)' in said and 'nan' not in said
    place.step('score', fails='scored before')
    place.step('again')
    with place.fault(mine / 'lengths.pl', '% SPDX', '%  SPDX'):
        place.step('again', fails='not the frozen ones')
    with place.fault(mine / 'run/votes.json', '"yes"', '"no"'):
        place.commit()
        place.step('again', fails='not those of the replies')


@pytest.mark.parametrize('how, why', [({'tool_calls': 1}, 'a tool was asked for'), ({'log': ''}, 'the log is missing'), ({'log': '["another"]'}, 'the log is missing'), ({'log_sha256': '0'}, 'the log is missing'), ({'version': '2'}, 'not the version')])
def test_what_stops_all_of_it(place, how, why):
    place.step('freeze')
    place.commit()
    place.setups()
    place.gemini('q000', **how, fails=why)
    for words in (('send', 'q000'), ('send', 'q001')):
        place.run('reading.py', words[0], place.work, words[1], fails='stopped before')


def test_a_try_is_never_sent_again(place):
    place.step('freeze')
    place.commit()
    for what, why in (({'tools': ['Read']}, 'was given tools'), ({'calls': 1}, 'a tool was asked for')):
        place.claude('setup', 'claude', **what, fails=why)
        (place.work / 'logs/setup_claude.log').unlink()
    place.setups()
    for name in sorted(os.listdir(place.work / 'packets')):
        place.gemini(name[:-4], sender=1, fails='needs exactly') if name == 'q001.txt' else place.gemini(name[:-4])
    place.run('reading.py', 'send', place.work, 'q001', fails='ask first')
    place.claude('claude', 'q000', 'A', fails='Gemini comes first')
    (place.work / 'receipts/q001_B.json').write_text('{}')
    place.claude('claude', 'q000', 'A', sleep=9, fails='TimeoutExpired')
    place.claude('claude', 'q000', 'A', fails='ask first')
    assert (place.work / 'logs/q000_A.try1.failed.log').exists()
    place.claude('claude', 'q001', 'A', code=1, fails='the program stopped')
    place.claude('claude', 'q001', 'A', fails='ask first')


def test_votes_from_before_the_freeze(place):
    early = place.mine / 'run/votes.json'
    early.write_text('{}')
    place.step('freeze', fails='votes.json is there already')
    early.unlink()
    place.step('freeze')
    place.commit()
    place.setups()
    names = sorted(f[:-4] for f in os.listdir(place.work / 'packets'))
    for name in names:
        place.gemini(name)
    for name in names:
        place.claude('claude', name, 'A')
    assert place.step('third').startswith('no items') and not (place.work / 'packets/t000.txt').exists()
    place.step('collect')
    subprocess.run(['git', '-C', place.top, 'reset', '-q', '--soft', 'HEAD~1'], check=True)          # freeze and votes in one commit
    place.commit()
    place.step('score', fails='not committed after the freeze')

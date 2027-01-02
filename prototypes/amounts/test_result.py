# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A rehearsal of the whole test in a copy, with made-up sentences, scores and replies."""
import contextlib
import gzip
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('spacy')
pytest.importorskip('torch')
pytest.importorskip('transformers')
if not shutil.which('swipl'):
    pytest.skip('needs SWI-Prolog', allow_module_level=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arms  # noqa: E402
import exclude  # noqa: E402
import gather  # noqa: E402
import packets  # noqa: E402
import practice  # noqa: E402
import reading  # noqa: E402
import result  # noqa: E402

NAMES = 'Oslo Rome Paris Lima Quito Cairo Delhi Milan Turin Porto Leeds Derby'.split()
WORDS = 'yes', 'no', 'unknown'
FAKE = '''#!/usr/bin/env python3
# Stands in for Claude Code: answers every item, and prints the same kind of event log.
import json, os, re, sys, uuid
sent, what, i = sys.stdin.read(), json.load(open(os.environ['WHAT'])), str(uuid.uuid4())
ns = re.findall(r'^## (\\d+)$', sent, re.M)
reply = ''.join(what.get('form', '{} {}').format(n, ('yes', 'no', 'unknown')[int(n) % 5 % 3]) + '\\n' for n in ns) or 'ready'
for e in ({'type': 'system', 'subtype': 'init', 'tools': [], 'mcp_servers': [], 'model': 'm[1m]', 'claude_code_version': '1', 'plugins': []},
          {'type': 'assistant', 'message': {'model': 'm', 'content': [{'type': 'text', 'text': reply}] + [{'type': 'tool_use'}] * what.get('calls', 0)}}, {'type': 'result', 'is_error': False, 'result': reply}):
    print(json.dumps({**e, 'session_id': i}))
'''


def rows():
    out = [{'id': f'a{i}', 'title': f'The mill of {n}', 'text': f'The brick chimney of the mill in {n} was {101 + 9 * i} metres tall, and the yard below it had a wall {4 + i} metres high.'} for i, n in enumerate(NAMES)]
    return out + [{'id': f'b{i}', 'title': f'The lake of {n}', 'text': f'{n} has a lake that covers {41 + 7 * i} hectares.'} for i, n in enumerate(NAMES)]


def test_near_copies():
    a = 'The old tower in the middle of the town was 30 metres tall when it was built.'
    assert gather.near(a, 'The Old Tower in the middle of the town, was 45 metres tall when it was built') and gather.near('It is 5 km long.', 'It is 7 km long!')
    assert not gather.near(a, a.replace('tower', 'chimney')) and not gather.near('', 'Ann')
    long = ' '.join(f'w{chr(97 + i // 26)}{chr(97 + i % 26)}' for i in range(102))          # 100 runs of three words
    for cut, want in ((5, True), (11, False)):          # of 100 runs, 95 and 89 are shared
        assert gather.near(long, ' '.join(long.split()[cut:])) == want
    some = [a, long, a.replace('30', '31'), 'Something else altogether.']
    assert gather.copies(some, []) == {2} and gather.copies(some, [a]) == {0, 2} and gather.copies(some, [' '.join(long.split()[3:]), 'something ELSE, altogether']) == {1, 2, 3}


def test_an_article_a_text_and_an_id_are_taken_once():
    a, b, c, d = rows()[:4]
    again = [a, dict(a, id='x', title='X', text=a['text'].replace(' ', '  ')), dict(b, title=a['title']), dict(c, id=a['id']), d]
    assert gather.once(again, set(), set()) == [a, d]
    assert gather.once([a, d], {exclude.article(a['title'])}, set()) == [d] and gather.once([a, d], set(), {exclude.digest(d['text'])}) == [a]


def test_what_is_left_out():
    left = result.read(gather.LEFT_OUT)
    seen = exclude.hashes()
    for f in exclude.ROWS:
        with open(f'{HERE}/../{f}.jsonl') as g:
            assert {json.loads(x)['text'] for x in g} <= seen
    with open(f'{HERE}/run/practice.jsonl') as g:
        assert {json.loads(x)['article'] for x in g} <= set(left['articles'])
    assert left['count']['texts'] == len(seen) and left['count']['articles'] == len(left['articles'])


def test_the_weights_are_those_of_practice():
    assert result.read(result.TRAINED) == result.trained()


def test_the_arms():
    x = {'thing': 1, 'dim': 'length', 'way': 'more', 'n': 90}
    far, near = (20, 21, 'length', 97, 103, 1, 1), (4, 5, 'length', 48.5, 51.5, 1, 1)
    assert arms.sums(x, [near, far]) == {'all': 0, 'near': -1, 'near_far': -.625, 'far': .4621, 'many': .6931}
    assert arms.sums({**x, 'way': 'less'}, [near])['all'] == 1 and arms.sums(x, [(4, 5, 'length', 50, float('inf'), 1, 1)])['near'] == 0
    row = {**dict.fromkeys(arms.SCORES, 5.0), **arms.sums(x, [near]), 'prolog': 'unknown', 'right': True}
    assert arms.features(row, 'both')[-2:] == [0, 0] and arms.features({**row, 'prolog': 'no'}, 'both')[-2:] == [0, 1]
    p, y = np.array([.9, .8, .7, .6, .5]), np.array([1, 0, 1, 1, 0.])
    assert arms.keeping(p, y, .6) == .7 and arms.shown(p, y, .7) == (2 / 3, .5) and arms.keeping(p, y, .9) == .6
    assert list(arms.chance([row], 'model', np.array([0, 99, 0.]))) == [.999]


def test_no_arm_can_know_the_draw():
    """The same sentence and statement with another amount drawn, or another owner said, give the same signs."""
    import spacy
    import read
    doc = spacy.load('en_core_web_md')(rows()[3]['text'])
    amounts = read.amounts([doc])[0]
    x = gather.made(rows()[3], doc, amounts)
    assert set(x) == {'id', 'title', 'text', 'thing_word', 'sentence', 'thing', 'prop', 'way', 'n', 'statement', 'size', 'dim', 'converted', *arms.SUMS}          # nothing says which amount was drawn
    want = gather.seen_by_the_arms(x, amounts)
    assert gather.seen_by_the_arms({**x, 'drawn': amounts[-1], 'owner': 9, 'prolog': 'yes', 'id': '', 'title': ''}, amounts[::-1]) == want == {k: x[k] for k in want}


def test_what_a_reply_must_look_like():
    assert packets.answers('3 yes\n4 unknown\n', [3, 4]) == {3: 'yes', 4: 'unknown'}
    for bad in ('3 yes', '4 unknown\n3 yes', '3 yes\n4 maybe', 'Here:\n3 yes\n4 no', '3 yes\n4 no\n4 no', ''):
        assert packets.answers(bad, [3, 4]) is None


def test_a_packet_holds_the_statement_and_nothing_else():
    x = {'sentence': 'The hut is 5 metres high.', 'statement': 'The hut is less than 30 feet tall.', 'prolog': 'no', 'converted': 'The hut is less than 9.14 metres tall.'}
    assert packets.packet([(7, x)])[len(packets.book()) + len(packets.ASK):] == '\n## 7\nsentence: The hut is 5 metres high.\nstatement: The hut is less than 30 feet tall.\n'
    for bad in ({'statement': 'The hut is tall.'}, {'sentence': 'The hut is 5 metres high.\n## 8'}, {'sentence': 'The hut is 5 *metres high.'}, {'sentence': 'The hut is <5 metres high.'}, {'sentence': 'The [hut](x) is 5 metres high.'}):
        with pytest.raises(ValueError):
            packets.packet([(7, {**x, **bad})])


HOW = {'poster': 'U1', 'reader': 'U2', 'signed': '*Sent using* Kimi', 'dispatch': ''}


def slack(messages, reply, who='U2', sign='\n*Sent using* Kimi', extra=(), ts=1000, last=''):
    """A thread as the Slack tool gives it back: type marks changed, tables with a rule, and each typed line behind "> "."""
    def typed(m):
        m = '\n'.join(re.sub('^#+ (.*)', r'*\1*', re.sub('^- ', '\u2022 ', v)) for v in m.replace('**', '*').splitlines()).replace('|---|', '| --- |').replace('&', '&amp;')
        return '\n'.join(f'> {v}'.rstrip() for v in m.splitlines())
    every = [('U1', m + '\n*Sent using* Claude') for m in messages] + list(extra) + [(who, reply + sign)]
    out = 'Channel: #x (C1)\n\n'
    for k, (w, m) in enumerate(every):
        head = f'=== THREAD PARENT MESSAGE ===' if k == 0 else f'--- Reply {k} of {len(every) - 1} ---'
        out += f'{head}\nFrom: Some One <a@example.com> ({w})\nTime: now\nMessage TS: {ts}.{k:06}\n{typed(m)}\n' + (f'> Thread: {len(every) - 1} replies (latest: now)\n\n=== THREAD REPLIES (1 of 1 replies) ===\n' if k == 0 else '') + '\n'
    return json.dumps({'messages': out + last, 'pagination_info': 'There are no more messages in this thread.\n'})


def test_a_packet_as_slack_messages():
    text = packets.packet([(n, {'sentence': f'The hut number {n} is 1.5 metres high & "new" at example.com' + ' and old' * 40 + '.', 'statement': 'The hut is less than 30 feet tall.'}) for n in range(60)])
    some = packets.messages(text)
    assert max(map(len, some)) <= packets.SLACK and reading.same('\n'.join(some[1:-1])) == reading.same(text) and [n for m in some for n in packets.asked(m)] == list(range(60))
    reply = '0 yes\n1 no'
    assert reading.read_thread(slack(some, reply), text, HOW) == (reply, '1000.000000') == reading.read_thread(slack(some, reply).replace('example.com and', '<http://example.com|example.com> and'), text, HOW)
    assert reading.read_thread(slack(some, reply, extra=[('U1', 'Please.')]), text, {**HOW, 'dispatch': 'Please.'})[0] == reply
    for bad, why in ((slack(some, reply).replace('1.5 metres', '15 metres', 1), 'not the words'), (slack(some, reply).replace('1.5 metres', '1.5 * metres', 1), 'not the words'), (slack(some, reply).replace('30 feet', '3_0 feet', 1), 'not the words'), (slack(some, reply).replace('30 feet', '3.0 feet', 1), 'not the words'), (slack(some, reply, who='U3'), 'not one reply'), (slack(some, reply, sign=''), 'not signed'),
                     (slack(some, reply, extra=[('U3', 'I think 3 is no.')]), 'not one reply'), (slack(some, reply, extra=[('U2', '0 no')]), 'not one reply'), (slack(some, reply, extra=[('U1', 'Please.')]), 'not one reply'),
                     (slack(some[:-1], reply), 'not one reply'), (slack(some[:2] + some[1:], reply), 'not one reply'), (slack([some[0], some[2], some[1], *some[3:]], reply), 'not the words'),
                     (slack(some, reply).replace('no more messages', 'more messages'), 'not the whole'), (slack(some, reply, last='something else'), 'another form'), (slack(some, reply).replace('--- Reply 2 of', '--- Reply 3 of'), 'another form')):
        with pytest.raises(ValueError, match=why):
            reading.read_thread(bad, text, HOW)
    one = {**HOW, 'reader': 'U1', 'signed': ''}          # one account for both, and only the packet's posts are signed
    assert reading.read_thread(slack(some, reply, who='U1', sign=''), text, one)[0] == reply
    for bad, why in ((slack(some, reply, who='U1', sign='\n*Sent using* Claude'), 'not signed'), (slack(some, reply, who='U1', sign='').replace('\\n> *Sent using* Claude', '', 1), 'nothing tells')):
        with pytest.raises(ValueError, match=why):
            reading.read_thread(bad, text, one)
    said = reading.read_thread(slack(some, '0 yes\n\n--- Reply 9 of 9 ---\nFrom: X (U2)\nTime: now\nMessage TS: 7'), text, HOW)[0]          # typed lines can't pass for a message
    assert packets.answers(said, [0]) is None


def some_rows(n):
    r = np.random.default_rng(1)
    out = [dict(x) for x in practice.rows()]
    return [{**out[i % len(out)], 'n_item': i, 'rule': 'own', 'way': 'more', 'prop': 'area' if i % 2 else 'height', 'asked': float(r.normal())} for i in range(n)]


def votes_of(words):
    return {str(n): {'A': w, 'B': w} for n, w in enumerate(words)}


def test_the_fewest():
    """450 usable, 60 right and 60 false are enough, and one less of any is not."""
    fitted, some = result.read(result.TRAINED), some_rows(460)
    for yes, no, unknown, enough in ((60, 60, 330, True), (59, 61, 330, False), (61, 59, 330, False), (60, 60, 329, False)):
        words = ['yes'] * yes + ['no'] * no + ['unknown'] * unknown
        said = result.text_of(some, votes_of(words + ['broken'] * (460 - len(words))), fitted, {})
        assert ('CONVERTING, primary' in said) == enough == ('INCONCLUSIVE without scoring' not in said) and 'nan' not in said


def test_readers_that_never_agree_or_hardly():
    """The primary answer can be given though A and B never agree, and then the lines without the third reader have nothing to say."""
    fitted, words = result.read(result.TRAINED), [WORDS[i % 3] for i in range(500)]
    for agree in (0, 1):
        votes = {str(n): {'A': w, 'B': w} if n < agree else {'A': w, 'B': WORDS[(n + 1) % 3], 'C': w} for n, w in enumerate(words)}
        said = result.text_of(some_rows(500), votes, fitted, {})
        assert said.count(f'only where A and B agree: {agree} statements, unavailable') == 2 and said.count('DEPENDS') == 2 and 'nan' not in said and 'CONVERTING, primary' in said
    votes = votes_of(words)
    votes['0'], votes['1'] = {'A': 'broken', 'B': 'broken'}, {'A': 'broken', 'B': 'yes', 'C': 'yes'}
    assert result.text_of(some_rows(500), votes, fitted, {}).count('the mean over the 499 statements') == 2


def test_unsettled_ones_are_left_out_of_every_arm_and_counted_both_ways():
    votes = votes_of([WORDS[i % 3] for i in range(500)])
    votes['0'], votes['1'] = {'A': 'yes', 'B': 'no', 'C': 'unknown'}, {'A': 'no', 'B': 'unknown', 'C': 'no'}
    said = result.text_of(some_rows(500), votes, result.read(result.TRAINED), {})
    assert 'CONVERTING, only where A and B agree: 498 statements' in said and 'WHOSE, A alone: 500 statements' in said
    assert '1 unsettled' in said and said.count('499 statements, log loss') >= 4 and 'counted as right: converted over model, 500 statements' in said and 'counted as not right: both over cheap, 500' in said
    assert 'sides with A (Claude) on 1 and with B (Gemini) on 0' in said


def test_the_interval_is_the_same_again_and_wide_enough():
    d = np.random.default_rng(3).normal(.1, 1, 600)
    a, b = result.interval(d, 97.5), result.interval(d, 95)
    assert a == result.interval(d, 97.5) and a[1] < b[1] < b[0] == d.mean() < b[2] < a[2]
    assert abs((a[2] - a[1]) / 2 - 2.2414 * d.std() / 600 ** .5) < .005


class Place:
    def __init__(self, top):
        self.top, self.mine, self.work, self.sessions = top, top / 'prototypes/amounts', top / 'work', 0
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

    def write(self, **files):
        for f, text in files.items():
            (self.top / f).write_text(text if isinstance(text, str) else json.dumps(text))

    def claude(self, *words, fails=None, **what):
        self.write(**{'what.json': what})
        return self.run('reading.py', words[0], self.work, *words[1:], fails=fails)

    def setups(self):
        self.claude('setup', 'claude')
        self.write(log=json.dumps(['hello', 'ready']), sent='hello', reply='ready')
        row = {'version': '1', 'model': 'g', 'session': 'probe', 'command': 'x', 'given': 'a note', 'evidence': {str(self.top / 'log'): result.sha(self.top / 'log')}}
        self.write(**{'setup.json': {**row, 'program': 'gemini', 'tools_offered': 57, 'attest': packets.BY_READER_OF_SETUP, **{f'probe_{k}': str(self.top / k) for k in ('log', 'sent', 'reply')}}})
        self.run('reading.py', 'setup', self.work, 'gemini', self.top / 'setup.json')
        for reply, attest, model, why in (('0 yes', 'something', packets.SELF + 'k', 'not what shows the setup'), ('0 yes', packets.SLACK_SETUP, 'k', 'only what it calls itself'), ('0: yes', packets.SLACK_SETUP, packets.SELF + 'k', 'no practice thread'),
                                          ('0 yes\n1 no', packets.SLACK_SETUP, packets.SELF + 'k', None)):
            self.write(log=slack(['Try this.'], reply, ts=1))
            self.write(**{'setup.json': {**row, **HOW, 'evidence': {str(self.top / 'log'): result.sha(self.top / 'log')}, 'version': model, 'model': model, 'session': '1.000000', 'program': 'kimi', 'tools_offered': -1, 'attest': attest}})
            self.run('reading.py', 'setup', self.work, 'kimi', self.top / 'setup.json', fails=why)

    def reply(self, name, change, form):
        return ''.join(form.format(n, (change or {}).get(n, WORDS[n % 5 % 3])) + '\n' for n in packets.asked((self.work / f'packets/{name}.txt').read_text()))

    def gemini(self, name, change=None, form='{} {}'):
        self.run('reading.py', 'send', self.work, name)
        self.sessions += 1
        reply = self.reply(name, change, form)
        self.write(reply=reply, log=json.dumps([(self.work / f'packets/{name}.txt').read_text(), reply, self.sessions]))
        self.write(**{'said.json': {'version': '1', 'model': 'g', 'session': f'g{self.sessions}', 'tools_offered': 57, 'tool_calls': 0, 'attest': packets.BY_READER_OF_LOG, 'reply_file': str(self.top / 'reply'), 'log_file': str(self.top / 'log'), 'log_sha256': result.sha(self.top / 'log')}})
        return self.run('reading.py', 'file', self.work, name, self.top / 'said.json')

    def kimi(self, name, change=None, form='{} {}', log=None, fails=None):
        self.run('reading.py', 'post', self.work, name)
        self.sessions += 1
        reply = self.reply(name, change, form)
        self.write(told='I read only that thread.', reply=reply, log=log or slack(packets.messages((self.work / f'packets/{name}.txt').read_text()), reply, ts=self.sessions))
        self.write(**{'said.json': {'version': packets.SELF + '3', 'model': packets.SELF + 'k', 'session': f'{self.sessions}.000000', 'address': f'https://x.example/p{self.sessions}000000', 'told_file': str(self.top / 'told'), 'attest': packets.SLACK_SESSION, 'reply_file': str(self.top / 'reply'), 'log_file': str(self.top / 'log')}})
        return self.run('reading.py', 'thread', self.work, name, self.top / 'said.json', fails=fails)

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
    for d in ('date_filter', 'how_long', 'amounts', 'missing_rules', 'other_wordings', 'attention_links', 'fallback_rules'):
        shutil.copytree(f'{HERE}/../{d}', there / d, ignore=keep)
    for d in (there / 'search_lists/run', work / 'packets', work / 'scores', corpus):
        d.mkdir(parents=True)
    shutil.copy(f'{HERE}/../search_lists/run/seen_texts.json', there / 'search_lists/run')
    (there / 'amounts/run/items.jsonl').unlink(missing_ok=True)
    (tmp_path / '.gitignore').write_text('work\nrelever\n__pycache__\ntold\nreply\nlog\nsent\n*.json\n!prototypes/**/*.json\nbin\n')
    for k in (0, 1):
        with gzip.open(corpus / f'{k}.jsonl.gz', 'wt') as f:
            f.writelines(json.dumps({'_id': r['id'], 'title': r['title'], 'text': r['text']}) + '\n' for r in rows()[k::2])
    p = Place(tmp_path)
    size = p.mine / 'packets.py'
    size.write_text(size.read_text().replace('SIZE, ANSWERS = 60', 'SIZE, ANSWERS = 9'))
    (p.mine / 'run/earlier_passages.json').write_text(json.dumps(dict.fromkeys(exclude.hashes(), 'a0')))          # so the first article is one of an earlier test
    p.run('exclude.py', tmp_path / 'relever', work)
    assert exclude.digest(rows()[0]['text']) in result.read(work / 'earlier.json') and result.read(p.mine / 'run/left_out.json')['articles'] == [exclude.article('The mill of Oslo')]
    p.run('gather.py', 'pin', tmp_path / 'relever', 0, 24)
    subprocess.run(['git', 'init', '-q', tmp_path], check=True)
    p.commit()
    p.run('gather.py', 'sentences', tmp_path / 'relever', work / 'sentences.json')
    p.run('gather.py', 'items', work / 'sentences.json', work / 'earlier.json', work / 'items.json')
    items = result.read(work / 'items.json')['items']
    assert 10 <= len(items) <= 23 and 'The mill of Oslo' not in {x['title'] for x in items} and {x['prop'] for x in items} == {'height', 'area'}
    for k in (0, 1):
        result.score_model.part(work / 'items.json', work / 'scores', k, 2, [1.0, -1.0, 2.0, -2.0] * len(items[k::2]), result.old.weights())
    p.run('packets.py', work / 'items.json', work / 'packets')
    return p


def test_what_stops_the_freeze(place):
    w = place.work
    first = result.read(w / 'items.json')['items'][0]
    for path, old, new, why in ((w / 'scores/part1of2.json', f'"items": "{result.sha(w / "items.json")[:8]}', '"items": "00000000', 'of other items or another model'), (w / 'packets/q000.txt', 'than', 'then', 'the packets are not the items'),
                                (w / 'sentences.json', 'The ', 'the ', 'not what the corpus gives'), (w / 'items.json', f'"near": {first["near"]}', '"near": 7', 'not what the draw gives'),
                                (w / 'earlier.json', 'brick', 'stone', 'earlier.json is not the one'), (place.mine / 'run/left_out.json', '"earlier.json": "', '"earlier.json": "0', 'commit the code first'), (place.mine / 'arms.py', '# SPDX', '#  SPDX', 'commit the code first')):
        with place.fault(path, old, new):
            place.step('freeze', fails=why)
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
    names = sorted(f[:-4] for f in os.listdir(w / 'packets'))
    assert len(names) >= 2 and 'once more' in place.gemini('q001', form='{}: {}')
    for name in names:
        place.gemini(name, {0: 'broken', 3: 'no'})
    for name in names:
        place.claude('claude', name, 'A')
    place.claude('claude', 't000', 'C', fails='Claude is A')
    with place.fault(w / 'receipts/q000_B.json', '"tool_calls": 0', '"tool_calls": 1'):
        place.step('third', fails='not a clean session')
    place.step('collect', fails='run third first')
    assert place.step('third').startswith('2 ') and packets.asked((w / 'packets/t000.txt').read_text()) == [0, 3]
    with place.fault(w / 'packets/t000.txt', '## 3', '## 4'):
        place.run('reading.py', 'post', w, 't000', fails='is not a packet for C')
    place.step('collect', fails='is missing')
    assert 'once more' in place.kimi('t000', form='{}. {}')
    assert 'filed' in place.kimi('t000')
    place.run('reading.py', 'post', w, 't000', fails='is done for C')
    receipt = w / 'receipts/t000_C.json'
    for path, old, new, why in ((receipt, '"tool_calls": -1', '"tool_calls": 0', 'not a thread as it was shown'), (w / 'replies/t000_C.txt', 'yes', 'no', 'of another packet or reply'), (w / 'setup/kimi.json', 'a note', 'no note', 'not a thread as it was shown'),
                                (w / 'receipts/t000_C.try2.json', '"started": "2', '"started": "3', 'not its receipt'), (w / 'logs/t000_C.told.txt', 'only', 'not only', 'not the thread that was filed'), (w / 'logs/t000_C.log', '> 0 yes', '> 0 no', 'not the thread that was filed'),
                                (w / 'logs/t000_C.log', 'metres', 'feet', 'not the thread that was filed')):
        with place.fault(path, old, new):
            place.step('collect', fails=why)
    place.step('collect')
    said = (mine / 'run/receipts.json').read_text()
    assert '"model"' not in said and packets.SLACK_SESSION in said
    place.step('score', fails='commit the votes')
    place.commit()
    place.step('again', fails='not scored yet')
    with place.fault(w / 'replies/t000_C.txt', '0 yes', '0 no'):
        place.step('score', fails='of another packet or reply')
    assert 'INCONCLUSIVE without scoring' in place.step('score')
    place.step('score', fails='scored before')
    place.step('again')
    with place.fault(mine / 'amounts.pl', '% SPDX', '%  SPDX'):
        place.step('again', fails='not the frozen ones')
    with place.fault(w / 'earlier.json', 'brick', 'stone'):
        place.step('again', fails='not the frozen ones')


def test_a_thread_that_holds_something_else_stops_it(place):
    place.step('freeze')
    place.commit()
    place.setups()
    names = sorted(f[:-4] for f in os.listdir(place.work / 'packets'))
    for name in names:
        place.gemini(name, {0: 'broken'})
    for name in names:
        place.claude('claude', name, 'A')
    place.step('third')
    place.kimi('t000', log=slack(['Another thread.'], '0 yes'), fails='not one reply, from the reader')
    place.run('reading.py', 'post', place.work, 't000', fails='stopped before')

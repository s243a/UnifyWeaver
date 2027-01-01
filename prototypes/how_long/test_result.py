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
MODEL = {'version': '1', 'model': 'm', 'started': '2027-01-01T00:00:00+00:00', 'also_given': 'nothing', 'tools_offered': 0, 'tool_calls': 0}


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
    start = {'type': 'system', 'subtype': 'init', 'session_id': 's', 'tools': [], 'mcp_servers': [], 'model': 'm', 'claude_code_version': '1', 'slash_commands': [], 'skills': [], 'plugins': [{'name': 'x', 'path': 'builtin'}]}
    said = {'type': 'assistant', 'session_id': 's', 'message': {'content': [{'type': 'text', 'text': '0 yes'}]}}
    end = {'type': 'result', 'session_id': 's', 'is_error': False, 'result': '0 yes'}
    return '\n'.join(json.dumps(e) for e in ({'type': 'other', 'session_id': 's'}, {**start, **change.get('start', {})}, {**said, **change.get('said', {})}, {**end, **change.get('end', {})})).encode()


def test_what_the_log_must_show():
    reply, said = reading.read_log(log())
    assert reply == '0 yes' and said == {'version': '1', 'model': 'm', 'session': 's', 'tools_offered': 0, 'tool_calls': 0}
    assert reading.read_log(log(said={'message': {'content': [{'type': 'tool_use'}]}}))[1]['tool_calls'] == 1
    for bad in ({'start': {'tools': ['Read']}}, {'start': {'skills': ['x']}}, {'start': {'plugins': [{'name': 'x', 'path': '/home'}]}}, {'end': {'is_error': True}}, {'end': {'type': 'other'}}, {'end': {'session_id': 't'}}):
        with pytest.raises(SystemExit):
            reading.read_log(log(**bad))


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

    def run(self, *words, fails=None):
        r = subprocess.run([sys.executable, *map(str, words)], cwd=self.mine, capture_output=True, text=True)
        assert (r.returncode == 0) == (fails is None) and (fails or '') in r.stderr, r.stderr[-900:]
        return r.stdout

    def step(self, name, fails=None):
        return self.run('result.py', name, self.work, *([self.top / 'relever'] if name == 'freeze' else []), fails=fails)

    def commit(self):
        for c in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'x']):
            subprocess.run(['git', '-C', self.top, *c], check=True)

    def answer(self, name, who, change=None, form='{} {}', fails=None, **said):
        """A reply, filed as reading.py does."""
        self.sessions += 1
        numbers = packets.asked((self.work / f'packets/{name}.txt').read_text())
        for f, text in (('reply', ''.join(form.format(n, (change or {}).get(n, ('yes', 'no', 'unknown')[n % 5 % 3])) + '\n' for n in numbers)), ('log', f'log {self.sessions}')):
            (self.top / f).write_text(text)
        (self.top / 'said.json').write_text(json.dumps({**MODEL, 'session': f's{self.sessions}', 'reply_file': str(self.top / 'reply'), 'log_file': str(self.top / 'log'), **said}))
        return self.run('reading.py', 'file', self.work, name, who, self.top / 'said.json', fails=fails)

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
    (tmp_path / '.gitignore').write_text('work\nrelever\n__pycache__\nreply\nlog\nsaid.json\n')
    for k in (0, 1):
        with gzip.open(corpus / f'{k}.jsonl.gz', 'wt') as f:
            f.writelines(json.dumps({'_id': r['id'], 'title': r['title'], 'text': r['text']}) + '\n' for r in rows()[k::2])
    p = Place(tmp_path)
    size = p.mine / 'packets.py'
    size.write_text(size.read_text().replace('SIZE, ANSWERS = 70', 'SIZE, ANSWERS = 9'))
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
    with place.fault(w / 'packets/q000.txt', 'yes', 'Yes'):
        place.run('reading.py', 'check', w, fails='not the frozen ones')
        place.step('third', fails='not the frozen ones')
    names = sorted(f[:-4] for f in os.listdir(w / 'packets'))
    for name in names:
        for who in 'AB':
            if (name, who) == ('q000', 'A'):
                assert 'once more' in place.answer(name, who, form='{}: {}')
            place.answer(name, who, {0: 'broken', 3: 'no'} if who == 'B' else None)
    place.answer('q000', 'A', fails='went to A already')
    reply, receipt = w / 'replies/q000_A.txt', w / 'receipts/q000_A.json'
    with place.fault(reply, 'yes', 'no'):
        place.step('third', fails='of another packet or reply')
    with place.fault(w / 'receipts/q000_B.json', '"tool_calls": 0', '"tool_calls": 1'):
        place.step('third', fails='not a clean session')
    with place.fault(w / 'replies/q000_A.bad.txt', ':', ''):
        place.step('third', fails='a second try without its reason')
    with place.fault(receipt, '"version": "1"', '"version": "2"'):
        place.step('collect', fails='run third first')
    assert place.step('third').startswith('2 ')
    assert packets.asked((w / 'packets/t000.txt').read_text()) == [0, 3]
    place.step('collect', fails='replies/t000_C.txt is missing')
    place.answer('t000', 'C')
    with place.fault(receipt, '"version": "1"', '"version": "2"'):
        place.step('collect', fails='not one version and one model')
    with place.fault(w / 'receipts/t000_C.json', f'"session": "s{place.sessions}"', '"session": "s1"'):
        place.step('collect', fails='a session read more than one packet')
    extra = w / 'replies/q000_D.txt'
    extra.write_text('')
    place.step('collect', fails='files that nobody was asked for')
    extra.unlink()
    place.step('collect')
    assert '"model"' not in (mine / 'run/receipts.json').read_text()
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


def test_a_tool_call_ends_it(place):
    place.step('freeze')
    place.commit()
    place.answer('q000', 'B', tool_calls=1, fails='no second try')
    place.answer('q000', 'B', fails='went to B already')
    place.answer('q000', 'A', form='{}: {}', tool_calls=1, fails='no second try')
    place.answer('q000', 'A', fails='went to A already')


def test_votes_from_before_the_freeze(place):
    early = place.mine / 'run/votes.json'
    early.write_text('{}')
    place.step('freeze', fails='votes.json is there already')
    early.unlink()
    place.step('freeze')
    for f in sorted(os.listdir(place.work / 'packets')):
        for who in 'AB':
            place.answer(f[:-4], who)
    place.commit()
    assert place.step('third').startswith('no items') and not (place.work / 'packets/t000.txt').exists()
    place.step('collect')
    subprocess.run(['git', '-C', place.top, 'reset', '-q', '--soft', 'HEAD~1'], check=True)          # freeze and votes in one commit
    place.commit()
    place.step('score', fails='not committed after the freeze')

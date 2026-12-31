# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A rehearsal of the whole test in a copy, with made-up sentences, scores and answers."""
import contextlib
import gzip
import json
import os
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
import gather  # noqa: E402
import result  # noqa: E402
import score_model  # noqa: E402
import source  # noqa: E402
import statements  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = 'Oslo Rome Paris Lima Quito Cairo Delhi Milan Turin Porto Leeds Derby'.split()


def rows():
    out = [{'id': f'a{i}', 'title': f'The mill of {n}', 'text': f'The old mill in {n} was built in {1900 + 3 * i} and it was sold to a local farmer in {1960 + 2 * i}.'} for i, n in enumerate(NAMES)]
    return out + [{'id': f'b{i}', 'title': f'The club of {n}', 'text': f'The football club of {n} moved to a new ground in {1950 + 4 * i}.'} for i, n in enumerate(NAMES)]


def test_a_text_an_article_and_an_id_are_taken_once():
    r = rows()[0]
    again = [r, dict(r, id='x', title='X', text=r['text'].replace(' ', '  ') + '\n'), dict(rows()[1], title=r['title']), dict(rows()[2], id=r['id']), rows()[3]]
    assert gather.once(again, set()) == [r, rows()[3]]
    assert gather.once(again, {statements.digest(' ' + r['text'])}) == [rows()[1] | {'title': r['title']}, rows()[2] | {'id': r['id']}, rows()[3]]


def test_every_kind_of_earlier_text_is_left_out():
    seen = gather.earlier()
    for p in ('run/earlier_texts.json', '../search_lists/run/seen_texts.json'):
        with open(f'{HERE}/{p}') as f:
            assert set(json.load(f)) <= seen
    assert {json.loads(x)['text'] for x in open(f'{HERE}/run/practice.jsonl')} <= seen


def test_settled():
    assert result.settled({'0': {'A': 'yes', 'B': 'yes'}, '1': {'A': 'yes', 'B': 'no', 'C': 'unknown'}}, 2) == {0: 'yes', 1: 'unknown'}
    for bad in ({'0': {'A': 'yes'}}, {'0': {'A': 'yes', 'B': 'no'}}, {'0': {'A': 'yes', 'B': 'yes', 'C': 'yes'}}, {'1': {'A': 'yes', 'B': 'yes'}}):
        with pytest.raises(SystemExit):
            result.settled(bad, 1)


def test_the_weights_are_those_of_practice():
    assert result.read(result.TRAINED) == result.trained()


def test_cutoffs_go_by_weight_and_ties_go_together():
    p, y, w = np.array([.9, .8, .8, .5, .7]), np.array([1, 1, 1, 1, 0]), np.array([1., 1., 1., 7., 1.])
    assert result.keeping(p, y, .3, w) == .8 and result.keeping(p, y, .4, w) == .5
    assert result.keeping(p, y, .5, np.ones(5)) == .8
    assert result.keeping(p, y * 0, .9, w) is None
    assert result.shown(p, y, p > 0, w, .8) == '30.0% of the right and 0.0% of the others shown'
    assert result.shown(p, y * 0, p > 0, w, .8) == 'n/a of the right and 27.3% of the others shown'


def test_all_broken_is_inconclusive():
    rows = [dict(json.loads(x), n=n) for n, x in zip(range(4), open(f'{HERE}/run/practice.jsonl'))]
    said = result.text_of(rows, dict.fromkeys(range(4), 'broken'), result.read(result.TRAINED), [2, 2])
    assert said.endswith('inconclusive (every statement is broken)\n')


@pytest.mark.parametrize('years, answers', [((0,), ('yes', 'no')), ((1,), ('yes', 'no')), ((0, 1), ('yes',)), ((0, 1), ('no',)), ((0, 1), ('broken', 'unknown'))])
def test_an_empty_group_does_not_stop_the_count(years, answers):
    rows = [dict(json.loads(x), n=n, years=years[n % len(years)]) for n, x in zip(range(24), open(f'{HERE}/run/practice.jsonl'))]
    said = result.text_of(rows, {n: answers[n // 2 % len(answers)] for n in range(24)}, result.read(result.TRAINED), [sum(r['years'] == k for r in rows) for k in (0, 1)])
    assert 'FIRST' in said and 'nan' not in said and 'it helps' not in said


@pytest.fixture
def place(tmp_path):
    """A copy with its own small corpus and candidates, up to the packets."""
    there, work, corpus, cand = (tmp_path / n for n in ('prototypes', 'work', 'relever/data/corpus', 'cand'))
    keep = shutil.ignore_patterns('__pycache__', '.pytest_cache', 'frozen.json', 'items.jsonl', 'votes.json', 'attested.json', 'result.txt')
    for d in ('date_filter', 'missing_rules', 'other_wordings', 'attention_links', 'fallback_rules'):
        shutil.copytree(f'{HERE}/../{d}', there / d, ignore=keep)
    for d in (there / 'search_lists/run', work / 'packets', work / 'scores', corpus, cand):
        d.mkdir(parents=True)
    shutil.copy(f'{HERE}/../search_lists/run/seen_texts.json', there / 'search_lists/run')
    (tmp_path / '.gitignore').write_text('work\nrelever\ncand\n__pycache__\n')
    for k in (0, 1):
        with gzip.open(corpus / f'{k}.jsonl.gz', 'wt') as f:
            f.writelines(json.dumps({'_id': r['id'], 'title': r['title'], 'text': r['text']}) + '\n' for r in rows()[k::2])
    (cand / 's0.json').write_text(json.dumps({'top': [{'text': 'An old  text.'}]}))
    (there / 'search_lists/frozen.json').write_text(json.dumps({'raw': {'cand/s0.json': source.sha(cand / 's0.json')}}))
    p = Place(tmp_path)
    p.run('source.py', 'earlier', cand, 'write')
    p.run('source.py', 'pin', tmp_path / 'relever', 2, 24)
    subprocess.run(['git', 'init', '-q', tmp_path], check=True)
    p.commit()
    p.run('source.py', 'draw', tmp_path / 'relever', work / 'sentences.json')
    p.run('gather.py', work / 'sentences.json', work / 'items.json', result.MIXED, result.PLAIN, '2027')
    items = source.read(work / 'items.json')['items']
    assert len(items) >= 18 and all(x['clause'] in x['statement'] for x in items)
    for k in (0, 1):
        score_model.part(work / 'items.json', work / 'scores', k, 2, [1.0, -1.0, 2.0] * len(items[k::2]), result.weights())
    p.run('packets.py', work / 'items.json', work / 'packets', 10)
    shutil.copy(p.mine / 'CODEBOOK.md', work / 'packets')
    return p


class Place:
    def __init__(self, top):
        self.top, self.mine, self.work = top, top / 'prototypes/date_filter', top / 'work'

    def run(self, *words, fails=None):
        r = subprocess.run([sys.executable, *map(str, words)], cwd=self.mine, capture_output=True, text=True)
        assert (r.returncode == 0) == (fails is None) and (fails or '') in r.stderr, r.stderr[-900:]
        return r.stdout

    def step(self, name, fails=None):
        more = (self.top / 'relever', self.top / 'cand') if name == 'freeze' else ()
        return self.run('result.py', name, self.work, *more, fails=fails)

    def commit(self):
        for c in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'x']):
            subprocess.run(['git', '-C', self.top, *c], check=True)

    def answer(self, packet, who, change=None):
        asked = [json.loads(x)['n'] for x in (self.work / f'packets/{packet}.jsonl').read_text().splitlines()]
        said = [{'n': n, 'answer': (change or {}).get(n, ('yes', 'no', 'unknown')[n % 5 % 3])} for n in asked]
        (self.work / f'packets/{packet}_{who}.jsonl').write_text('\n'.join(map(json.dumps, [*said, {'said': result.SAID}])) + '\n')

    @contextlib.contextmanager
    def fault(self, path, old, new):
        """A file with one thing changed, and put back after."""
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, new, 1))
        yield
        path.write_text(text)


def test_what_stops_the_freeze(place):
    w = place.work
    first = json.loads((w / 'packets/q000.jsonl').read_text().split('\n')[0])
    assert set(first) == {'n', 'sentence', 'event', 'when'}
    score = w / 'scores/part1of2.json'
    with place.fault(score, f'"items": "{source.sha(w / "items.json")[:8]}', '"items": "00000000'):
        place.step('freeze', fails='of other items or another model')
    with place.fault(w / 'packets/q000.jsonl', '"when": "', '"when": "not '):
        place.step('freeze', fails='not the items')
    with place.fault(w / 'sentences.json', 'The ', 'the '):
        place.step('freeze', fails='not what the corpus gives')
    with place.fault(place.top / 'cand/s0.json', 'old', 'new'):
        place.step('freeze', fails='not the pinned candidates')
    place.answer('q000', 'A')
    place.step('freeze', fails='somebody has read the test')


def test_scores_must_be_of_the_same_items(place):
    items, folder, model = place.work / 'items.json', place.work / 'scores', result.weights()
    assert len(score_model.join(items, folder, model)) == len(source.read(items)['items'])
    said = source.read(folder / 'part0of2.json')
    k = next(iter(said['scores']))
    for bad in ({'model': {}}, {'part': [1, 2]}, {'scores': {**said['scores'], k: [1.0, 2.0]}}, {'scores': {**said['scores'], k: [1.0, 2.0, float('nan')]}}, {'scores': dict(list(said['scores'].items())[1:])}):
        (folder / 'part0of2.json').write_text(json.dumps({**said, **bad}))
        with pytest.raises(SystemExit):
            score_model.join(items, folder, model)
    (folder / 'part0of2.json').unlink()
    with pytest.raises(SystemExit):
        score_model.join(items, folder, model)


def test_rehearsal(place):
    packets, mine = place.work / 'packets', place.mine
    place.step('freeze')
    place.step('collect', fails='commit frozen.json')
    place.commit()
    names = [f[:-6] for f in sorted(os.listdir(packets)) if f[0] == 'q']
    for name in names:
        for who in 'AB':
            place.answer(name, who, {0: 'broken', 3: 'no'} if who == 'B' else None)
    a, b = packets / 'q000_A.jsonl', packets / 'q001_A.jsonl'
    texts = a.read_text(), b.read_text()
    a.write_text(texts[1])
    b.write_text(texts[0])
    place.step('third', fails='not one answer to each item of its packet')
    a.write_text(texts[0])
    b.write_text(texts[1])
    with place.fault(a, 'I read every item', 'I read some'):
        place.step('third', fails='has not said how')
    place.step('collect', fails='run third first')
    place.step('third')
    assert [json.loads(x)['n'] for x in (packets / 't000.jsonl').read_text().splitlines()] == [0, 3]
    place.step('collect', fails='t000_C.jsonl is missing')
    place.answer('t000', 'C')
    extra = packets / 'q000_D.jsonl'
    extra.write_text('')
    place.step('collect', fails='files that no reader was asked for')
    extra.unlink()
    place.step('collect')
    place.step('score', fails='commit the votes')
    place.commit()
    place.step('again', fails='not scored yet')
    with place.fault(a, '"answer": "no"', '"answer": "unknown"'):
        place.step('score', fails='not what the first two differ on')
    with place.fault(packets / 't000_C.jsonl', '"answer": "yes"', '"answer": "unknown"'):
        place.step('score', fails='not those of the answer files')
    said = place.step('score')
    assert 'FIRST' in said and 'inconclusive (too few)' in said and 'nan' not in said
    place.step('score', fails='scored before')
    place.step('again')
    with place.fault(mine / 'times.pl', '% SPDX', '%  SPDX'):
        place.step('again', fails='not the frozen ones')
    with place.fault(mine / 'run/votes.json', '"yes"', '"no"'):
        place.commit()
        place.step('again', fails='not those of the answer files')


def test_votes_from_before_the_freeze(place):
    for f in ('votes.json', 'attested.json'):
        (place.mine / 'run' / f).write_text('{}')
    place.step('freeze', fails='votes.json is there already')
    for f in ('votes.json', 'attested.json'):
        (place.mine / 'run' / f).unlink()
    place.step('freeze')
    for name in sorted(os.listdir(place.work / 'packets')):
        if name[0] == 'q':
            for who in 'AB':
                place.answer(name[:-6], who)
    place.commit()
    assert 'no third reader' in place.step('third') and not (place.work / 'packets/t000.jsonl').exists()
    place.step('collect')
    subprocess.run(['git', '-C', place.top, 'reset', '-q', '--soft', 'HEAD~1'], check=True)          # freeze and votes in one commit
    place.commit()
    place.step('score', fails='not committed after the freeze')

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A rehearsal of the whole test in a copy, with made-up sentences, scores and answers."""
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
import gather  # noqa: E402
import result  # noqa: E402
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


def test_rehearsal(tmp_path):
    there, work = tmp_path / 'prototypes', tmp_path / 'work'
    keep = shutil.ignore_patterns('__pycache__', '.pytest_cache', 'frozen.json', 'items.jsonl', 'votes.json', 'attested.json', 'result.txt')
    for d in ('date_filter', 'missing_rules', 'other_wordings', 'attention_links', 'fallback_rules'):
        shutil.copytree(f'{HERE}/../{d}', there / d, ignore=keep)
    (there / 'search_lists/run').mkdir(parents=True)
    shutil.copy(f'{HERE}/../search_lists/run/seen_texts.json', there / 'search_lists/run')
    (tmp_path / '.gitignore').write_text('work\n__pycache__\n')
    (work / 'packets').mkdir(parents=True)
    mine = there / 'date_filter'

    def run(*words, fails=None):
        r = subprocess.run([sys.executable, *map(str, words)], cwd=mine, capture_output=True, text=True)
        assert (r.returncode == 0) == (fails is None) and (fails or '') in r.stderr, r.stderr[-900:]
        return r.stdout

    def commit():
        for c in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'x']):
            subprocess.run(['git', '-C', tmp_path, *c], check=True)
    subprocess.run(['git', 'init', '-q', tmp_path], check=True)
    commit()
    (work / 'sentences.json').write_text(json.dumps(rows()))
    run('gather.py', work / 'sentences.json', work / 'items.json', result.MIXED, result.PLAIN, '2027')
    items = json.loads((work / 'items.json').read_text())['items']
    assert len(items) >= 20 and all(x['clause'] in x['statement'] for x in items)
    model = {x['text']: [1.0, -1.0, 2.0] for x in items}
    (work / 'model.json').write_text(json.dumps(model))
    run('packets.py', work / 'items.json', work / 'packets', 10)
    first = (work / 'packets/q000.jsonl').read_text()
    assert set(json.loads(first.split('\n')[0])) == {'n', 'sentence', 'event', 'when'}
    shutil.copy(mine / 'CODEBOOK.md', work / 'packets')

    (work / 'model.json').write_text(json.dumps(dict(list(model.items())[1:])))
    run('result.py', 'freeze', work, fails='the scores are not those of the items')
    (work / 'model.json').write_text(json.dumps(model))
    (work / 'packets/q000.jsonl').write_text(first.replace('"when": "', '"when": "not '))
    run('result.py', 'freeze', work, fails='not the items')
    (work / 'packets/q000.jsonl').write_text(first)
    run('result.py', 'freeze', work)
    run('result.py', 'collect', work, fails='commit frozen.json')
    commit()
    for name in sorted(os.listdir(work / 'packets')):
        if name[0] == 'q':
            asked = [json.loads(x)['n'] for x in (work / 'packets' / name).read_text().splitlines()]
            for who in 'AB':
                said = [{'n': n, 'answer': ('yes', 'no', 'unknown')[n % 5 % 3]} for n in asked]
                if who == 'B' and 0 in asked:
                    said[0]['answer'] = 'broken'
                (work / 'packets' / f'{name[:-6]}_{who}.jsonl').write_text('\n'.join(map(json.dumps, [*said, {'said': result.SAID}])) + '\n')
    run('result.py', 'collect', work, fails="0: {'A'")
    extra = work / 'packets/q000_C.jsonl'
    extra.write_text(json.dumps({'n': 0, 'answer': 'yes'}) + '\n')
    run('result.py', 'collect', work, fails='has not said how')
    extra.write_text(json.dumps({'n': 0, 'answer': 'yes'}) + '\n' + json.dumps({'said': result.SAID}) + '\n')
    run('result.py', 'collect', work)
    run('result.py', 'score', work, fails='commit the votes')
    commit()
    run('result.py', 'again', work, fails='not scored yet')
    said = run('result.py', 'score', work)
    assert 'FIRST' in said and 'inconclusive (too few)' in said and 'nan' not in said
    run('result.py', 'score', work, fails='scored before')
    run('result.py', 'again', work)
    votes = mine / 'run/votes.json'
    votes.write_text(votes.read_text().replace('"no"', '"yes"', 1))
    commit()
    run('result.py', 'again', work, fails='the votes were changed')
    (mine / 'times.pl').write_text((mine / 'times.pl').read_text() + '\n% changed\n')
    run('result.py', 'again', work, fails='not the frozen ones')

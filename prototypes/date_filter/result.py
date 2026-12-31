#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test. PLAN.md says what is counted.

    python result.py train              # run/trained.json, from practice alone
    python result.py freeze WORK        # frozen.json and run/items.jsonl, before a reader starts
    python result.py collect WORK       # run/votes.json and run/attested.json, to be committed together
    python result.py score WORK         # run/result.txt, once
    python result.py again WORK         # a repeat, which must give the same text

WORK has sentences.json (../missing_rules/sample.py), items.json (gather.py), model.json (score_model.py, parts joined) and packets/.
"""
import collections
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys

import numpy as np

import arms
import practice
import statements

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN, ITEMS, VOTES, ATTESTED, TRAINED, RESULT = (f'{HERE}/{n}' for n in ('frozen.json', 'run/items.jsonl', 'run/votes.json', 'run/attested.json', 'run/trained.json', 'run/result.txt'))
LATER = {'frozen.json', 'README.md', 'votes.json', 'attested.json', 'result.txt'}
SAID = 'I read every item and wrote every answer myself. I used no program to decide an answer, filled in no default, and opened no other file.'
ANSWERS = {'yes', 'no', 'unknown', 'broken'}
MIXED, PLAIN, FEWEST, DRAWS = 400, 200, 300, 10000
SIGNS = ('years', 'year_near', 'all', 'near', 'walled', 'tree', 'prolog', 'rule', 'direct')


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, value):
    with open(path, 'x') as f:
        json.dump(value, f, indent=0, sort_keys=True)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def git(*words):
    return subprocess.run(['git', '-C', HERE, *words], capture_output=True, text=True, check=True).stdout.strip()


def out_of_fold(rows, arm):
    fold, p = np.random.default_rng(0).permutation(len(rows)) % 10, np.zeros(len(rows))
    for k in range(10):
        w = arms.fit([x for x, f in zip(rows, fold) if f != k], arm)
        p[fold == k] = arms.chance([x for x, f in zip(rows, fold) if f == k], arm, w)
    return p


def keeping(p, y, share):
    """The highest cutoff at which that share of the right ones is shown."""
    t = np.sort(p[y == 1])[::-1]
    return float(t[math.ceil(share * len(t)) - 1])


def trained():
    rows = practice.rows()
    y = np.array([x['right'] for x in rows], int)
    return {'rows': hashlib.sha256('\n'.join(x['text'] for x in rows).encode()).hexdigest(), 'n': len(rows),
            'arms': {a: {'weights': [round(float(v), 9) for v in arms.fit(rows, a)], 'cutoff': round(keeping(out_of_fold(rows, a), y, .9), 9)} for a in arms.ARMS}}


def files(work):
    mine = [os.path.relpath(os.path.join(d, f), HERE) for d in (HERE, f'{HERE}/run') for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and f not in LATER]
    beside = [f'../{f}' for f in ('missing_rules/sample.py', 'search_lists/run/seen_texts.json', 'other_wordings/wording.py', 'attention_links/bert.py', 'fallback_rules/qa.py')]
    raw = ['sentences.json', 'items.json', 'model.json'] + [f'packets/{f}' for f in sorted(os.listdir(f'{work}/packets')) if f[0] == 'q' and '_' not in f or f == 'CODEBOOK.md']
    return {'files': {f: sha(f'{HERE}/{f}') for f in sorted(mine) + beside}, 'raw': {f: sha(f'{work}/{f}') for f in raw},
            'versions': {**{p: importlib.metadata.version(p) for p in ('spacy', 'en_core_web_md', 'numpy', 'torch', 'transformers', 'tokenizers')},
                         'swipl': subprocess.run(['swipl', '--version'], capture_output=True, text=True).stdout.strip()}}


def whole(work, redraw=True):
    """Stops unless the items are what the draw gives, new, complete and well formed. Gives the rows without their text."""
    import gather
    import packets
    said, model = read(f'{work}/items.json'), read(f'{work}/model.json')
    items = said['items']
    for k in ('text', 'title', 'id'):
        if len({x[k] for x in items}) != len(items):
            raise SystemExit(f'the same {k} twice')
    if any(x['text'] != statements.digest(x['sentence']) for x in items) or {x['text'] for x in items} & gather.earlier():
        raise SystemExit('a text is not new')
    if set(model) != {x['text'] for x in items} or not all(len(v) == 3 and all(isinstance(s, float) and math.isfinite(s) for s in v) for v in model.values()):
        raise SystemExit('the scores are not those of the items')
    if any(x['prolog'] not in ('yes', 'no', 'unknown') or x['direct'] not in ('yes', 'no', 'unknown') or any(x[k] not in (-1, 0, 1) for k in SIGNS[:6]) for x in items):
        raise SystemExit('a sign is not well formed')
    if redraw:
        import spacy
        _, again = gather.gather(read(f'{work}/sentences.json'), spacy.load('en_core_web_md'), '2027', gather.earlier())
        if [sum(x['years'] == 0 for x in again), sum(x['years'] != 0 for x in again)] != said['found'] or json.loads(json.dumps(gather.pick(again, MIXED, PLAIN, '2027'))) != items:
            raise SystemExit('the items are not what the draw gives')
    size, names = 0, sorted(f for f in os.listdir(f'{work}/packets') if f[0] == 'q' and '_' not in f)
    for f in names:
        with open(f'{work}/packets/{f}') as g:
            text = g.read()
        n = text.count('\n')
        if text != packets.packet(items[size:size + n], size):
            raise SystemExit(f'{f}: not the items')
        size += n
    if size != len(items) or sha(f'{work}/packets/CODEBOOK.md') != sha(f'{HERE}/CODEBOOK.md'):
        raise SystemExit('the packets are not whole')
    return said['found'], [{'n': n, 'id': x['id'], 'text': x['text'], 'sha256': hashlib.sha256(x['sentence'].encode()).hexdigest(), 'statement': hashlib.sha256(x['statement'].encode()).hexdigest(), 'verb': x['verb'],
                            'verb_word': x['verb_word'], 'when': x['when'], **{k: x[k] for k in SIGNS}, 'model': model[x['text']]} for n, x in enumerate(items)]


def freeze(work, redraw=True):
    for p in (FROZEN, ITEMS, VOTES, ATTESTED, RESULT):
        if os.path.exists(p):
            raise SystemExit(f'{os.path.basename(p)} is there already')
    if any('_' in f for f in os.listdir(f'{work}/packets')):
        raise SystemExit('somebody has read the test')
    if read(TRAINED) != trained():
        raise SystemExit('run/trained.json is not what practice gives')
    found, rows = whole(work, redraw)
    with open(ITEMS, 'x') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    write(FROZEN, {'found': found, 'kept': [sum(r['years'] == 0 for r in rows), sum(r['years'] != 0 for r in rows)], 'before': git('rev-parse', 'HEAD'), **files(work)})
    print('frozen', len(rows), 'items, found', found)


def check(work):
    was = read(FROZEN)
    for k, v in files(work).items():
        if was[k] != v:
            raise SystemExit(f'{k}: not the frozen ones: {[f for f in {*was[k], *v} if was[k].get(f) != v.get(f)][:5]}')
    if git('status', '--porcelain', '--', FROZEN, ITEMS) or not git('ls-files', '--', FROZEN):
        raise SystemExit('commit frozen.json and run/items.jsonl first')
    return was


def collect(work):
    """{number: {reader: answer}}. A and B answer all, C only and all where they differ."""
    check(work)
    votes, said = collections.defaultdict(dict), {}
    for name in sorted(os.listdir(f'{work}/packets')):
        base, _, rest = name.partition('_')
        if not rest.endswith('.jsonl'):
            continue
        with open(f'{work}/packets/{name}') as f:
            lines = [json.loads(x) for x in f if x.strip()]
        if lines[-1] != {'said': SAID}:
            raise SystemExit(f'{name}: the reader has not said how the answers were made')
        said[name[:-6]] = SAID
        for x in lines[:-1]:
            if set(x) != {'n', 'answer'} or x['answer'] not in ANSWERS or rest[0] in votes[x['n']]:
                raise SystemExit(f'{name}: {x}')
            votes[x['n']][rest[0]] = x['answer']
    settled(votes, sum(1 for _ in open(ITEMS)))
    write(VOTES, {str(k): v for k, v in votes.items()})
    write(ATTESTED, said)
    print('agree', sum(v['A'] == v['B'] for v in votes.values()), 'of', len(votes))


def settled(votes, count):
    votes = {int(k): v for k, v in votes.items()}
    if sorted(votes) != list(range(count)):
        raise SystemExit('an item has no answers, or one too many')
    for n, v in votes.items():
        if set(v) != ({'A', 'B'} if v.get('A') == v.get('B') else {'A', 'B', 'C'}):
            raise SystemExit(f'{n}: {v}')
    return {n: v.get('C', v['A']) for n, v in votes.items()}


def interval(values, weights, strata):
    """The mean and its 95% interval. One statement a sentence and one sentence an article, redrawn within each group."""
    r, draws = np.random.default_rng(2027), []
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(DRAWS):
        k = np.concatenate([r.choice(g, len(g)) for g in groups])
        draws.append(np.average(values[k], weights=weights[k]))
    return float(np.average(values, weights=weights)), *map(float, np.percentile(draws, [2.5, 97.5]))


def text_of(rows, label, fitted, found):
    out, every = [], rows
    counts = {name: collections.Counter(label[r['n']] for r in every if (r['years'] == 0) == m) for name, m in (('years disagree', True), ('the others', False))}
    for name, c in counts.items():
        out.append(f'{name}: {sum(c.values())} statements, ' + ', '.join(f'{c[a]} {a}' for a in sorted(ANSWERS)) + '. Broken ones are left out below.')
    rows = [r for r in every if label[r['n']] != 'broken']
    y = np.array([label[r['n']] == 'yes' for r in rows], int)
    mixed = np.array([r['years'] == 0 for r in rows])
    kept = [sum((r['years'] == 0) == m for r in every) for m in (True, False)]
    natural = np.where(mixed, found[0] / kept[0], found[1] / kept[1])
    p = {a: arms.chance(rows, a, np.array(fitted['arms'][a]['weights'])) for a in arms.ARMS}
    lost = {a: arms.loss(p[a], y) for a in arms.ARMS}
    few = mixed.sum() < FEWEST
    for a in arms.ARMS:
        line = f'  {a:7}'
        for name, m, w in (('years disagree', mixed, np.ones(len(rows))), ('natural mix', mixed | True, natural)):
            good, bad = m & (y == 1), m & (y == 0)
            shown = p[a] >= fitted['arms'][a]['cutoff']
            line += f' | {name}: log loss {np.average(lost[a][m], weights=w[m]):.4f}; at the cutoff from practice {np.average(shown[good], weights=w[good]):.1%} of the right and {np.average(shown[bad], weights=w[bad]):.1%} of the others shown; the others shown with'
            line += ','.join(f' {s:.0%}: {np.average(p[a][bad] >= keeping(p[a][m], y[m], s), weights=w[bad]):.1%}' for s in (.8, .9, .95)) + ' of the right'
        out.append(line)

    def compare(title, b, a, use, w, says=True):
        if not use.any():
            out.append(f'{title}: no such statement')
            return
        mean, low, high = interval((lost[a] - lost[b])[use], w[use], mixed[use])
        verdict = f": {'inconclusive (too few)' if few else 'it helps' if low > 0 else 'it hurts' if high < 0 else 'inconclusive'}" if says else ''
        out.append(f'{title}: {b} over {a}, log loss lower by {mean:+.4f} ({low:+.4f} to {high:+.4f}){verdict}')
    one = np.ones(len(rows))
    compare('FIRST, the one primary question, years disagree', 'both', 'cheap', mixed, one)
    compare("SECOND, planned, not corrected, years disagree, over spaCy's links without rules", 'logic', 'tree', mixed, one)
    compare('THIRD, planned, not corrected, natural mix', 'cheap', 'model', mixed | True, natural)
    compare('FOURTH, planned, not corrected, natural mix', 'both', 'model', mixed | True, natural)
    out.append('For description only.')
    compare('  only the rules that link a date to the verb, years disagree', 'direct', 'cheap', mixed, one, False)
    compare('  the other rules, years disagree', 'both', 'direct', mixed, one, False)
    compare('  the periods over bare years, natural mix', 'cheap', 'years', mixed | True, natural, False)
    known = np.array([label[r['n']] != 'unknown' for r in rows])
    compare('  FIRST without the statements whose time is unknown', 'both', 'cheap', mixed & known, one, False)
    sure = np.array([r['prolog'] != 'unknown' for r in rows])
    compare('  FIRST where Prolog has an answer', 'both', 'cheap', mixed & sure, one, False)
    compare('  FIRST where it has none', 'both', 'cheap', mixed & ~sure, one, False)
    out.append(f'  Prolog has an answer for {sure[mixed].mean():.1%} where the years disagree and {np.average(sure, weights=natural):.1%} of the natural mix')
    rules = collections.defaultdict(collections.Counter)
    for r in rows:
        rules[r['rule'].split('(')[0]][f"{r['prolog']}/{label[r['n']]}"] += 1
    for k in sorted(rules):
        out.append(f'  rule {k}, its answer/the readers\': ' + ', '.join(f'{a} {n}' for a, n in sorted(rules[k].items())))
    return '\n'.join(out) + '\n'


def score(work, again=False):
    was = check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('not scored yet' if again else 'scored before')
    votes, attested = (git('log', '--format=%H', '--', p).split() for p in (VOTES, ATTESTED))
    if git('status', '--porcelain', '--', VOTES, ATTESTED) or not votes or votes[-1:] != attested[-1:]:
        raise SystemExit('commit the votes and what the readers said together first')
    if votes != attested or len(votes) != 1 or set(read(ATTESTED).values()) != {SAID}:
        raise SystemExit('the votes were changed, or a reader said something else')
    with open(ITEMS) as f:
        rows = [json.loads(x) for x in f]
    said = f'Votes: commit {git("log", "-1", "--format=%H", "--", VOTES)[:12]}, sha256 {sha(VOTES)[:16]}.\n' + text_of(rows, settled(read(VOTES), len(rows)), read(TRAINED), was['found'])
    if again:
        with open(RESULT) as f:
            if f.read() != said:
                raise SystemExit('NOT the same')
        print('the same')
    else:
        with open(RESULT, 'x') as f:
            f.write(said)
        print(said)


if __name__ == '__main__':
    {'train': lambda: write(TRAINED, trained()), 'freeze': freeze, 'check': check, 'collect': collect, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](*sys.argv[2:])

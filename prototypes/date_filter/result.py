#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test. PLAN.md says what is counted.

    python result.py train                          # run/trained.json, from practice alone
    python result.py freeze WORK RELEVER CAND       # frozen.json and run/items.jsonl, before a reader starts
    python result.py third WORK                     # packets/t000.jsonl, what the first two readers differ on
    python result.py collect WORK                   # run/votes.json and run/attested.json, to be committed together
    python result.py score WORK                     # run/result.txt, once
    python result.py again WORK                     # a repeat, which must give the same text

WORK has sentences.json (source.py draw), items.json (gather.py), scores/ (score_model.py) and packets/ (packets.py, CODEBOOK.md).
"""
import ast
import collections
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np

import arms
import packets
import practice
import score_model
import source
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


sha = source.sha


def git(*words):
    return subprocess.run(['git', '-C', HERE, *words], capture_output=True, text=True, check=True).stdout.strip()


def out_of_fold(rows, arm):
    fold, p = np.random.default_rng(0).permutation(len(rows)) % 10, np.zeros(len(rows))
    for k in range(10):
        w = arms.fit([x for x, f in zip(rows, fold) if f != k], arm)
        p[fold == k] = arms.chance([x for x, f in zip(rows, fold) if f == k], arm, w)
    return p


def keeping(p, y, share, w):
    """The highest cutoff at which at least that share of the right ones is shown, each counted by its weight. Ties are shown together."""
    right = np.flatnonzero(y == 1)
    if not len(right):
        return None
    t = right[np.argsort(-p[right], kind='stable')]
    c = np.cumsum(w[t])
    return float(p[t[np.searchsorted(c, share * c[-1] * (1 - 1e-12))]])


def trained():
    rows = practice.rows()
    y, w = np.array([x['right'] for x in rows], int), practice.weights(rows)
    return {'rows': hashlib.sha256('\n'.join(x['text'] for x in rows).encode()).hexdigest(), 'n': len(rows),
            'arms': {a: {'weights': [round(float(v), 9) for v in arms.fit(rows, a)], 'cutoff': round(keeping(out_of_fold(rows, a), y, .9, w), 9)} for a in arms.ARMS}}


def tree(folder):
    """One hash for all files of an installed package, apart from Python's own caches."""
    h = hashlib.sha256()
    for d, ds, fs in os.walk(folder):
        ds[:] = sorted(x for x in ds if x != '__pycache__')
        for f in sorted(fs):
            h.update(f'{os.path.relpath(os.path.join(d, f), folder)} {sha(os.path.join(d, f))}\n'.encode())
    return h.hexdigest()


def models():
    return {'en_core_web_md': tree(os.path.dirname(importlib.util.find_spec('en_core_web_md').origin)), 'MNLI_DIR': weights()}


def weights():
    """The hashes that ../other_wordings/wording.py demands of the language model's files, without loading PyTorch."""
    with open(f'{HERE}/../other_wordings/wording.py') as f:
        return next(ast.literal_eval(x.value) for x in ast.parse(f.read()).body if isinstance(x, ast.Assign) and getattr(x.targets[0], 'id', '') == 'SHA256')


def asked(work):
    """The packets that hold all items, as they must be named."""
    return sorted(f for f in os.listdir(f'{work}/packets') if re.fullmatch(r'q\d{3}\.jsonl', f))


def files(work):
    mine = [os.path.relpath(os.path.join(d, f), HERE) for d in (HERE, f'{HERE}/run') for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and f not in LATER]
    beside = [f'../{f}' for f in ('missing_rules/sample.py', 'search_lists/frozen.json', 'search_lists/run/seen_texts.json', 'other_wordings/wording.py', 'attention_links/bert.py', 'fallback_rules/qa.py')]
    raw = ['sentences.json', 'items.json', *(f'scores/{f}' for f in sorted(os.listdir(f'{work}/scores'))), *(f'packets/{f}' for f in [*asked(work), 'CODEBOOK.md'])]
    return {'files': {f: sha(f'{HERE}/{f}') for f in sorted(mine) + beside}, 'raw': {f: sha(f'{work}/{f}') for f in raw}, 'models': models(),
            'versions': {**{p: importlib.metadata.version(p) for p in ('spacy', 'en_core_web_md', 'numpy', 'torch', 'transformers', 'tokenizers')},
                         'python': platform.python_version(), 'swipl': subprocess.run(['swipl', '--version'], capture_output=True, text=True).stdout.strip()}}


def whole(work, relever, candidates):
    """Stops unless the items are what the draw gives, new, complete and well formed. Gives the rows without their text."""
    import gather
    import spacy
    said, sentences = read(f'{work}/items.json'), read(f'{work}/sentences.json')
    items = said['items']
    source.earlier(candidates)
    with tempfile.TemporaryDirectory() as d:
        source.draw(relever, f'{d}/sentences.json')
        if read(f'{d}/sentences.json') != sentences:
            raise SystemExit('the sentences are not what the corpus gives')
    for k in ('text', 'title', 'id'):
        if len({x[k] for x in items}) != len(items):
            raise SystemExit(f'the same {k} twice')
    if any(x['text'] != statements.digest(x['sentence']) for x in items) or {x['text'] for x in items} & gather.earlier():
        raise SystemExit('a text is not new')
    if any(x['prolog'] not in ('yes', 'no', 'unknown') or x['direct'] not in ('yes', 'no', 'unknown') or any(x[k] not in (-1, 0, 1) for k in SIGNS[:6]) for x in items):
        raise SystemExit('a sign is not well formed')
    _, again = gather.gather(sentences, spacy.load('en_core_web_md'), '2027', gather.earlier())
    if [sum(x['years'] == 0 for x in again), sum(x['years'] != 0 for x in again)] != said['found'] or json.loads(json.dumps(gather.pick(again, MIXED, PLAIN, '2027'))) != items:
        raise SystemExit('the items are not what the draw gives')
    model, size = score_model.join(f'{work}/items.json', f'{work}/scores', weights()), 0
    for k, f in enumerate(asked(work)):
        with open(f'{work}/packets/{f}') as g:
            text = g.read()
        n = text.count('\n')
        if f != f'q{k:03}.jsonl' or text != packets.packet(items[size:size + n], size):
            raise SystemExit(f'{f}: not the items')
        size += n
    if size != len(items) or sha(f'{work}/packets/CODEBOOK.md') != sha(f'{HERE}/CODEBOOK.md'):
        raise SystemExit('the packets are not whole')
    return said['found'], [{'n': n, 'id': x['id'], 'text': x['text'], 'sha256': hashlib.sha256(x['sentence'].encode()).hexdigest(), 'statement': hashlib.sha256(x['statement'].encode()).hexdigest(), 'verb': x['verb'],
                            'verb_word': x['verb_word'], 'when': x['when'], **{k: x[k] for k in SIGNS}, 'model': model[x['text']]} for n, x in enumerate(items)]


def freeze(work, relever, candidates):
    for p in (FROZEN, ITEMS, VOTES, ATTESTED, RESULT):
        if os.path.exists(p):
            raise SystemExit(f'{os.path.basename(p)} is there already')
    if set(os.listdir(f'{work}/packets')) != {*asked(work), 'CODEBOOK.md'}:
        raise SystemExit('somebody has read the test')
    if read(TRAINED) != trained():
        raise SystemExit('run/trained.json is not what practice gives')
    if git('status', '--porcelain', '--', '..'):
        raise SystemExit('commit the code first')
    found, rows = whole(work, relever, candidates)
    with open(ITEMS, 'x') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    write(FROZEN, {'found': found, 'kept': [sum(r['years'] == 0 for r in rows), sum(r['years'] != 0 for r in rows)], 'before': git('rev-parse', 'HEAD'), **files(work)})
    print('frozen', len(rows), 'items, found', found)


def commits(path):
    return git('log', '--format=%H', '--', path).split()


def check(work):
    """What was frozen, and the one commit that froze it."""
    was = read(FROZEN)
    for k, v in files(work).items():
        if was[k] != v:
            raise SystemExit(f'{k}: not the frozen ones: {[f for f in {*was[k], *v} if was[k].get(f) != v.get(f)][:5]}')
    if git('status', '--porcelain', '--', FROZEN, ITEMS) or not commits(FROZEN):
        raise SystemExit('commit frozen.json and run/items.jsonl first')
    if len(commits(FROZEN)) != 1 or commits(FROZEN) != commits(ITEMS):
        raise SystemExit('frozen more than once')
    return was, commits(FROZEN)[0]


def lines(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def one(work, packet, reader):
    """One reader's answers to one packet: the packet's numbers, each once, and how they were made."""
    name = f'{packet[:-6]}_{reader}.jsonl'
    if not os.path.exists(f'{work}/packets/{name}'):
        raise SystemExit(f'{name} is missing')
    *said, last = lines(f'{work}/packets/{name}')
    if last != {'said': SAID}:
        raise SystemExit(f'{name}: the reader has not said how the answers were made')
    if any(set(x) != {'n', 'answer'} or x['answer'] not in ANSWERS for x in said) or [x['n'] for x in said] != [x['n'] for x in lines(f'{work}/packets/{packet}')]:
        raise SystemExit(f'{name}: not one answer to each item of its packet')
    return name, {x['n']: x['answer'] for x in said}


def first_two(work):
    names, votes = [], collections.defaultdict(dict)
    for packet in asked(work):
        for reader in 'AB':
            name, said = one(work, packet, reader)
            names.append(name)
            for n, a in said.items():
                votes[n][reader] = a
    return names, votes


def differ(work, votes):
    """The packet for the third reader: the items on which A and B differ, and no answers."""
    return ''.join(json.dumps(x, ensure_ascii=False) + '\n' for p in asked(work) for x in lines(f'{work}/packets/{p}') if votes[x['n']]['A'] != votes[x['n']]['B'])


def third(work):
    check(work)
    text = differ(work, first_two(work)[1])
    if not text:
        print('the first two agree on every item: no third reader')
        return
    with open(f'{work}/packets/t000.jsonl', 'x') as f:
        f.write(text)
    print(text.count('\n'), 'items for a third reader')


def gathered(work):
    """All votes, and what each answer file is and says, read again from the files."""
    names, votes = first_two(work)
    text = differ(work, votes)
    if text:
        if not os.path.exists(f'{work}/packets/t000.jsonl'):
            raise SystemExit('run third first')
        with open(f'{work}/packets/t000.jsonl') as f:
            if f.read() != text:
                raise SystemExit('t000.jsonl is not what the first two differ on')
        name, said = one(work, 't000.jsonl', 'C')
        names += [name]
        for n, a in said.items():
            votes[n]['C'] = a
    there = {*asked(work), *names, 'CODEBOOK.md', *(['t000.jsonl'] if text else [])}
    if set(os.listdir(f'{work}/packets')) != there:
        raise SystemExit(f'files that no reader was asked for: {sorted(set(os.listdir(f"{work}/packets")) ^ there)[:5]}')
    settled(votes, sum(1 for _ in open(ITEMS)))
    return {str(n): v for n, v in votes.items()}, {f: {'sha256': sha(f'{work}/packets/{f}'), 'said': SAID} for f in names}


def collect(work):
    check(work)
    votes, said = gathered(work)
    write(VOTES, votes)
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


def shown(p, y, m, w, cutoff):
    """How many of the right and of the others are shown at that cutoff, ties included."""
    good, bad = (f'{np.average(p[g] >= cutoff, weights=w[g]):.1%}' if g.any() else 'n/a' for g in (m & (y == 1), m & (y == 0)))
    return f'{good} of the right and {bad} of the others shown'


def text_of(rows, label, fitted, found):
    out, every = [], rows
    counts = {name: collections.Counter(label[r['n']] for r in every if (r['years'] == 0) == m) for name, m in (('years disagree', True), ('the others', False))}
    for name, c in counts.items():
        out.append(f'{name}: {sum(c.values())} statements, ' + ', '.join(f'{c[a]} {a}' for a in sorted(ANSWERS)) + '. Broken ones are left out below.')
    rows = [r for r in every if label[r['n']] != 'broken']
    if not rows:
        return '\n'.join([*out, 'FIRST, the one primary question: inconclusive (every statement is broken)']) + '\n'
    y = np.array([label[r['n']] == 'yes' for r in rows], int)
    mixed = np.array([r['years'] == 0 for r in rows])
    kept = [sum((r['years'] == 0) == m for r in every) for m in (True, False)]
    natural = np.where(mixed, found[0] / max(kept[0], 1), found[1] / max(kept[1], 1))
    p = {a: arms.chance(rows, a, np.array(fitted['arms'][a]['weights'])) for a in arms.ARMS}
    lost = {a: arms.loss(p[a], y) for a in arms.ARMS}
    few = mixed.sum() < FEWEST
    for a in arms.ARMS:
        out.append(f'  {a}')
        for name, m, w in (('years disagree', mixed, np.ones(len(rows))), ('natural mix', mixed | True, natural)):
            if not m.any():
                out.append(f'    {name}: n/a')
                continue
            line = f'    {name}: log loss {np.average(lost[a][m], weights=w[m]):.4f}; at the cutoff from practice {shown(p[a], y, m, w, fitted["arms"][a]["cutoff"])}'
            for s in (.8, .9, .95):
                c = keeping(p[a][m], y[m], s, w[m])
                line += f'; at the one that keeps {s:.0%} here ' + ('n/a' if c is None else shown(p[a], y, m, w, c))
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
    out.append(f'  Prolog has an answer for {f'{sure[mixed].mean():.1%}' if mixed.any() else 'n/a'} where the years disagree and {np.average(sure, weights=natural):.1%} of the natural mix')
    rules = collections.defaultdict(collections.Counter)
    for r in rows:
        rules[r['rule'].split('(')[0]][f"{r['prolog']}/{label[r['n']]}"] += 1
    for k in sorted(rules):
        out.append(f'  rule {k}, its answer/the readers\': ' + ', '.join(f'{a} {n}' for a, n in sorted(rules[k].items())))
    return '\n'.join(out) + '\n'


def score(work, again=False):
    was, froze = check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('not scored yet' if again else 'scored before')
    votes, attested = commits(VOTES), commits(ATTESTED)
    if git('status', '--porcelain', '--', VOTES, ATTESTED) or not votes or votes[-1:] != attested[-1:]:
        raise SystemExit('commit the votes and what the readers said together first')
    if votes != attested or len(votes) != 1 or (read(VOTES), read(ATTESTED)) != gathered(work):
        raise SystemExit('the votes are not those of the answer files')
    if votes[0] == froze or subprocess.run(['git', '-C', HERE, 'merge-base', '--is-ancestor', froze, votes[0]]).returncode:
        raise SystemExit('the votes were not committed after the freeze')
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
    {'train': lambda: write(TRAINED, trained()), 'freeze': freeze, 'check': check, 'third': third, 'collect': collect, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](*sys.argv[2:])

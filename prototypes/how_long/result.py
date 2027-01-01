#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test. PLAN.md says what is counted.

    python result.py train                     # run/trained.json, from practice alone
    python result.py freeze WORK RELEVER_DIR   # frozen.json and run/items.jsonl, before anybody reads
    python result.py third WORK                # packets/t000.txt ..., what the first two readers differ on
    python result.py collect WORK              # run/votes.json and run/receipts.json, to be committed together
    python result.py score WORK                # run/result.txt, once
    python result.py again WORK                # a repeat, which must give the same text

WORK has sentences.json and items.json (gather.py), scores/ (../date_filter/score_model.py), packets/ (packets.py), and then replies/ and receipts/ (reading.py).
"""
import collections
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile

import numpy as np

import arms
import gather
import lengths
import packets
import practice
import statements

HERE = lengths.HERE
source = gather.source
score_model = sys.modules.setdefault('score_model', lengths.load('score_model', 'date_filter/score_model'))          # the next line asks for it by this name
old = lengths.load('result_of_dates', 'date_filter/result')          # only its helpers; their arms are the ones here
read, write, sha, git, commits = old.read, old.write, old.sha, old.git, old.commits
FROZEN, ITEMS, VOTES, RECEIPTS, TRAINED, RESULT = (f'{HERE}/{n}' for n in ('frozen.json', 'run/items.jsonl', 'run/votes.json', 'run/receipts.json', 'run/trained.json', 'run/result.txt'))
LATER = {'frozen.json', 'README.md', 'votes.json', 'receipts.json', 'result.txt'}
BESIDE = [f'../{f}' for f in ('missing_rules/sample.py', 'search_lists/run/seen_texts.json', 'other_wordings/wording.py', 'attention_links/bert.py', 'fallback_rules/qa.py',
                              *(f'date_filter/{g}' for g in ('source.py', 'statements.py', 'read.py', 'times.pl', 'score_model.py', 'result.py', 'run/earlier_texts.json', 'run/practice.jsonl', 'run/items.jsonl')))]
FEWEST = 450
SIGNS = ('group', 'way', 'years', 'differ', 'apart', 'all', 'near', 'walled', 'near_far', 'walled_far', 'inside', 'none_inside', 'inside_far', 'lengths', 'clauses', 'tree', 'tree_far', 'prolog', 'rule')
PRIVATE = {'model', 'also_given'}          # kept with the logs


def trained():
    rows = practice.rows()
    y, one = np.array([x['right'] for x in rows], int), np.ones(len(rows))
    return {'rows': hashlib.sha256('\n'.join(x['text'] for x in rows).encode()).hexdigest(), 'n': len(rows),
            'arms': {a: {'weights': [round(float(v), 9) for v in arms.fit(rows, a)], 'cutoff': round(old.keeping(old.out_of_fold(rows, a), y, .9, one), 9)} for a in arms.ARMS}}


def files(work):
    mine = [os.path.relpath(os.path.join(d, f), HERE) for d in (HERE, f'{HERE}/run') for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and f not in LATER]
    raw = ['sentences.json', 'items.json', *(f'scores/{f}' for f in sorted(os.listdir(f'{work}/scores'))), *(f'packets/{f}' for f in sorted(os.listdir(f'{work}/packets')) if not f.startswith('t'))]
    return {'files': {f: sha(f'{HERE}/{f}') for f in sorted(mine) + BESIDE}, 'raw': {f: sha(f'{work}/{f}') for f in raw}, 'models': old.models(),
            'versions': {**{p: importlib.metadata.version(p) for p in ('spacy', 'en_core_web_md', 'numpy', 'torch', 'transformers', 'tokenizers')},
                         'python': platform.python_version(), 'swipl': subprocess.run(['swipl', '--version'], capture_output=True, text=True).stdout.strip()}}


def whole(work, relever):
    """Stops unless the items are what the draw gives, new, complete and well formed. Gives the counts and the rows without their text."""
    import spacy
    said, sentences = read(f'{work}/items.json'), read(f'{work}/sentences.json')
    items = said['items']
    with tempfile.TemporaryDirectory() as d:
        source.draw(relever, f'{d}/sentences.json')
        if read(f'{d}/sentences.json') != sentences:
            raise SystemExit('the sentences are not what the corpus gives')
    for k in ('text', 'title', 'id'):
        if len({x[k] for x in items}) != len(items):
            raise SystemExit(f'the same {k} twice')
    if any(x['text'] != statements.digest(x['sentence']) for x in items) or {x['text'] for x in items} & gather.earlier():
        raise SystemExit('a text is not new')
    count, again = gather.gather(sentences, spacy.load('en_core_web_md'), gather.earlier())
    if count != said['count'] or json.loads(json.dumps(gather.pick(again))) != items:
        raise SystemExit('the items are not what the draw gives')
    model = score_model.join(f'{work}/items.json', f'{work}/scores', old.weights())
    there = {}
    for f in os.listdir(f'{work}/packets'):
        with open(f'{work}/packets/{f}', 'rb') as g:
            there[f] = g.read()
    if there != {f'{k}.txt': v.encode() for k, v in packets.split(enumerate(items)).items()}:
        raise SystemExit('the packets are not the items')
    return count, [{'n': n, 'id': x['id'], 'text': x['text'], 'sha256': packets.sha(x['sentence']), 'statement': packets.sha(x['statement']), 'verb': x['verb'], 'verb_word': x['verb_word'],
                    **{k: x[k] for k in SIGNS}, 'model': model[x['text']]} for n, x in enumerate(items)]


def freeze(work, relever):
    for p in (FROZEN, ITEMS, VOTES, RECEIPTS, RESULT, f'{work}/replies', f'{work}/receipts'):
        if os.path.exists(p):
            raise SystemExit(f'{os.path.basename(p)} is there already')
    if read(TRAINED) != trained():
        raise SystemExit('run/trained.json is not what practice gives')
    if git('status', '--porcelain', '--', '..'):
        raise SystemExit('commit the code first')
    count, rows = whole(work, relever)
    with open(ITEMS, 'x') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    write(FROZEN, {'count': count, 'kept': {g: sum(r['group'] == g for r in rows) for g in ('random', 'more')}, 'before': git('rev-parse', 'HEAD'), **files(work)})
    print('frozen', len(rows), 'items')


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


def one(work, name, reader):
    """One reader's answers to one packet, and the receipt of the session that gave them."""
    here, paths = f'{name}_{reader}', {}
    for k, p in (('sent', f'packets/{name}.txt'), ('reply', f'replies/{name}_{reader}.txt'), ('receipt', f'receipts/{name}_{reader}.json')):
        if not os.path.exists(f'{work}/{p}'):
            raise SystemExit(f'{p} is missing')
        with open(f'{work}/{p}', 'rb') as f:
            paths[k] = f.read()
    r = json.loads(paths['receipt'])
    if set(r) != packets.RECEIPT or (r['packet'], r['reader'], r['program']) != (name, reader, packets.READERS[reader]):
        raise SystemExit(f'{here}: not its receipt')
    if r['sent'] != packets.sha(paths['sent']) or r['reply'] != packets.sha(paths['reply']):
        raise SystemExit(f'{here}: the receipt is of another packet or reply')
    if r['tool_calls'] != 0 or r['program'] == 'claude' and r['tools_offered'] != 0 or not all(isinstance(r[k], str) and r[k] for k in ('session', 'started', 'version', 'model', 'log')):
        raise SystemExit(f'{here}: not a clean session')
    first, bad = r['first_try'], f'{work}/replies/{here}.bad.txt'
    if (first is not None) != os.path.exists(bad) or first and (first['tool_calls'] != 0 or first['session'] == r['session'] or first['reply'] != sha(bad)):
        raise SystemExit(f'{here}: a second try without its reason')
    if first:
        with open(bad, encoding='utf-8', newline='') as f:
            if packets.answers(f.read(), packets.asked(paths['sent'].decode())) is not None:
                raise SystemExit(f'{here}: the first try was in the right form')
    said = packets.answers(paths['reply'].decode(), packets.asked(paths['sent'].decode()))
    if said is None:
        raise SystemExit(f'{here}: not one answer to each item of its packet')
    return said, r


def first_two(work):
    votes, receipts = collections.defaultdict(dict), {}
    for name in sorted(f[:-4] for f in os.listdir(f'{work}/packets') if f.startswith('q')):
        for reader in 'AB':
            said, receipts[f'{name}_{reader}'] = one(work, name, reader)
            for n, a in said.items():
                votes[n][reader] = a
    return votes, receipts


def differ(work, votes):
    """The packets for the third reader: the items on which A and B differ, and no word on what they said."""
    items = read(f'{work}/items.json')['items']
    return packets.split([(n, x) for n, x in enumerate(items) if votes[n]['A'] != votes[n]['B']], 't')


def third(work):
    check(work)
    some = differ(work, first_two(work)[0])
    for name, text in some.items():
        with open(f'{work}/packets/{name}.txt', 'xb') as f:
            f.write(text.encode())
    print(sum(len(packets.asked(t)) for t in some.values()) or 'no', 'items for a third reader')


def gathered(work):
    """All votes and receipts, read again from the files."""
    votes, receipts = first_two(work)
    some = differ(work, votes)
    for name, text in some.items():
        if not os.path.exists(f'{work}/packets/{name}.txt'):
            raise SystemExit('run third first')
        with open(f'{work}/packets/{name}.txt', 'rb') as f:
            if f.read() != text.encode():
                raise SystemExit(f'{name}.txt is not what the first two differ on')
        said, receipts[f'{name}_C'] = one(work, name, 'C')
        for n, a in said.items():
            votes[n]['C'] = a
    bad = {k for k, r in receipts.items() if r['first_try']}
    there = {'packets': {f'{k[:-2]}.txt' for k in receipts}, 'replies': {*(f'{k}.txt' for k in receipts), *(f'{k}.bad.txt' for k in bad)}, 'receipts': {*(f'{k}.json' for k in receipts), *(f'{k}.bad.json' for k in bad)}}
    for d, names in there.items():
        if set(os.listdir(f'{work}/{d}')) != names:
            raise SystemExit(f'{d}: files that nobody was asked for, or too few: {sorted(set(os.listdir(f"{work}/{d}")) ^ names)[:5]}')
    sessions = [s for r in receipts.values() for s in (r['session'], *([r['first_try']['session']] if r['first_try'] else []))]
    if len(set(sessions)) != len(sessions):
        raise SystemExit('a session read more than one packet')
    for program in set(packets.READERS.values()):
        if len({(r['version'], r['model']) for r in receipts.values() if r['program'] == program}) > 1:
            raise SystemExit(f'{program}: not one version and one model')
    with open(ITEMS) as f:
        old.settled(votes, sum(1 for _ in f))
    return {str(n): v for n, v in votes.items()}, {k: {a: b for a, b in r.items() if a not in PRIVATE} for k, r in receipts.items()}


def collect(work):
    check(work)
    votes, receipts = gathered(work)
    write(VOTES, votes)
    write(RECEIPTS, receipts)
    print('agree', sum(v['A'] == v['B'] for v in votes.values()), 'of', len(votes))


def text_of(rows, votes, fitted, count):
    label = old.settled(votes, len(rows))
    out = ['The draw: ' + '; '.join(f'{k} {v}' for k, v in count.items()) + '.']
    parts = (('at random', lambda r: r['group'] == 'random'), ('lengths disagree', lambda r: r['differ']))
    for name, of in parts:
        c, v = collections.Counter(label[r['n']] for r in rows if of(r)), [votes[str(r['n'])] for r in rows if of(r)]
        out.append(f'{name}: {len(v)} statements, ' + ', '.join(f'{c[a]} {a}' for a in packets.ANSWERS) + f'. The first two readers agree on {sum(x["A"] == x["B"] for x in v)}. Broken ones are left out below.')
    rows = [r for r in rows if label[r['n']] != 'broken']
    if not rows:
        return '\n'.join([*out, 'FIRST, the one primary question: inconclusive (every statement is broken)']) + '\n'
    y, one = np.array([label[r['n']] == 'yes' for r in rows], int), np.ones(len(rows))
    main, mixed = (np.array([of(r) for r in rows]) for _, of in parts)
    p = {a: arms.chance(rows, a, np.array(fitted['arms'][a]['weights'])) for a in arms.ARMS}
    lost = {a: arms.loss(p[a], y) for a in arms.ARMS}
    for a in arms.ARMS:
        out.append(f'  {a}')
        for name, m in (('at random', main), ('lengths disagree', mixed)):
            if not m.any():
                out.append(f'    {name}: n/a')
                continue
            line = f'    {name}: log loss {lost[a][m].mean():.4f}; at the cutoff from practice {old.shown(p[a], y, m, one, fitted["arms"][a]["cutoff"])}'
            for s in (.8, .9, .95):
                c = old.keeping(p[a][m], y[m], s, one[m])
                line += f'; at the one that keeps {s:.0%} here ' + ('n/a' if c is None else old.shown(p[a], y, m, one, c))
            out.append(line)

    def compare(title, b, a, use, says=False):
        if not use.any():
            out.append(f'{title}: no such statement')
            return
        mean, low, high = old.interval((lost[a] - lost[b])[use], one[use], one[use])
        verdict = f": {'inconclusive (too few)' if main.sum() < FEWEST else 'it helps' if low > 0 else 'it hurts' if high < 0 else 'inconclusive'}" if says else ''
        out.append(f'{title}: {b} over {a}, {use.sum()} statements, log loss lower by {mean:+.4f} ({low:+.4f} to {high:+.4f}){verdict}')
    compare('FIRST, the one primary question, at random', 'both', 'cheap', main, True)
    compare("SECOND, planned, not corrected, at random, over spaCy's links without rules", 'logic', 'tree', main, True)
    compare('THIRD, planned, not corrected, at random', 'both', 'model', main, True)
    out.append('For description only.')
    many, two = np.array([r['lengths'] > 1 for r in rows]), np.array([r['clauses'] > 1 for r in rows])
    compare('  where the lengths disagree', 'both', 'cheap', mixed)
    compare('  the lengths over the years furthest apart, at random', 'cheap', 'apart', main)
    for name, m in (('one length', ~many), ('several lengths', many), ('one clause', ~two), ('several clauses', two)):
        compare(f'  FIRST with {name}', 'both', 'cheap', main & m)
    compare('  FIRST without the statements that the readers call unknown', 'both', 'cheap', main & np.array([label[r['n']] != 'unknown' for r in rows]))
    sure = np.array([r['prolog'] != 'unknown' for r in rows])
    compare('  FIRST where Prolog has an answer', 'both', 'cheap', main & sure)
    compare('  FIRST where it has none', 'both', 'cheap', main & ~sure)
    for name, say in (('Prolog', lambda r: r['prolog']), ('the nearest length', lambda r: practice.SAY[r['walled']])):
        c = collections.Counter((say(r), label[r['n']]) for r, m in zip(rows, main) if m)
        out.append(f'  {name}, at random: ' + '; '.join(f"says {s}, of them {', '.join(f'{c[s, t]} {t}' for t in packets.ANSWERS[:3])}" for s in packets.ANSWERS[:3]))
    rules = collections.defaultdict(collections.Counter)
    for r in rows:
        rules[r['rule'].split('(')[0]][f"{r['prolog']}/{label[r['n']]}"] += 1
    for k in sorted(rules):
        out.append(f"  rule {k}, both groups, its answer/the readers': " + ', '.join(f'{a} {n}' for a, n in sorted(rules[k].items())))
    return '\n'.join(out) + '\n'


def score(work, again=False):
    was, froze = check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('not scored yet' if again else 'scored before')
    votes, receipts = commits(VOTES), commits(RECEIPTS)
    if git('status', '--porcelain', '--', VOTES, RECEIPTS) or not votes or votes[-1:] != receipts[-1:]:
        raise SystemExit('commit the votes and the receipts together first')
    if votes != receipts or len(votes) != 1 or (read(VOTES), read(RECEIPTS)) != gathered(work):
        raise SystemExit('the votes are not those of the replies')
    if votes[0] == froze or subprocess.run(['git', '-C', HERE, 'merge-base', '--is-ancestor', froze, votes[0]]).returncode:
        raise SystemExit('the votes were not committed after the freeze')
    with open(ITEMS) as f:
        rows = [json.loads(x) for x in f]
    said = f'Votes: commit {git("log", "-1", "--format=%H", "--", VOTES)[:12]}, sha256 {sha(VOTES)[:16]}.\n' + text_of(rows, read(VOTES), read(TRAINED), was['count'])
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

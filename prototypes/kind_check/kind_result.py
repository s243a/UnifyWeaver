#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of direction and kind together, on new actions. PLAN.md says what is counted.

    ... python3 kind_result.py freeze WORK_DIR TOPIC_DIR DIRECTION_DIR     # frozen.json, before a reader starts
    ... python3 kind_result.py check WORK_DIR                              # stops unless everything is as frozen
    ... python3 kind_result.py score WORK_DIR                              # run/result.txt, once
    ... python3 kind_result.py again WORK_DIR                              # a repeat, which must give the same text

... stands for the model files, as in ../topic_gates/topic_result.py, whose locks these are.
"""
import collections
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../direction_check']
import kind_actions as new  # noqa: E402  (first: it notes the earlier actions)
import kind_harvest as harvest  # noqa: E402
import kind_arms as arms  # noqa: E402
import direction_result as last  # noqa: E402

actions, gates, locks = harvest.actions, arms.gates, last.locks
locks.FOLDERS = tuple(dict.fromkeys(locks.FOLDERS + ('direction_check',)))
FROZEN, VOTES, RESULT, TRAINED = (f'{HERE}/{n}' for n in ('frozen.json', 'run/votes.json', 'run/result.txt', 'run/trained.json'))
LATER, PARTS = ('frozen.json', 'README.md', 'votes.json', 'attested.json'), 3
FEWEST_RIGHT, FEWEST_ACTIONS = 100, 40


def texts(work):
    """{(pair, sentence): text} of the declared pairs only, each once and exactly those with a reading."""
    rows = [(p['id'], r['id'], r['text']) for p in actions.read(f'{HERE}/run/kind_pairs.json') for r in actions.read(f"{work}/cand/{p['id']}.json")['top']]
    reading = [(r['pair'], r['sentence']) for r in actions.read(f'{HERE}/run/readings.json')]
    out = {(p, s): t for p, s, t in rows}
    if len(out) != len(rows) or len(set(reading)) != len(reading) or set(out) != set(reading):
        raise SystemExit('the sentences are not exactly those with a reading')
    return out


def inputs(work):
    mine = sorted(f for f in glob.glob(f'{HERE}/*.*') + glob.glob(f'{HERE}/run/*.json') if os.path.basename(f) not in LATER)
    return {'files': {os.path.relpath(f, HERE): locks.sha(f) for f in mine}, 'texts': {' '.join(k): hashlib.sha256(t.encode()).hexdigest() for k, t in texts(work).items()}, **locks.around()}


def whole(work, topics, direction):
    """Every sentence has a reading and two scores, belongs to its pair and to a new action, and is new in id, text and paragraph."""
    text, reading, pairs = texts(work), actions.read(f'{HERE}/run/readings.json'), {p['id']: p for p in actions.read(f'{HERE}/run/kind_pairs.json')}
    kept, mine, flow, source = harvest.drawn(work, topics, direction)
    if [kept, mine, flow] != [reading, list(pairs.values()), actions.read(f'{HERE}/run/flow.json')] or any(source[s] != t for (_, s), t in text.items()):
        raise SystemExit('the draw from the raw readings gives something else')
    model, keys = actions.read(f'{HERE}/run/model.json'), {' '.join(k) for k in text}
    if model != harvest.joined(work, PARTS):
        raise SystemExit("the scores are not the ones that the model's runs left")
    if keys != set(model) or not all(set(m) == set(gates.WAYS) and np.isfinite([*m.values()]).all() for m in model.values()):
        raise SystemExit('a score is missing')
    names, kinds = actions.anchors(), actions.kinds()
    for r in reading:
        p = pairs[r['pair']]
        if r['relation'] != p['relation'] or r['relation'] not in new.NEW or r['relation'] in new.OLD:
            raise SystemExit(f"{r['pair']} {r['sentence']}: not a new action")
        if not (r['by'] or r['to']) or type(r['somewhere']) is not bool or not 0 < r['sampled'] <= 1 or p['anchor'] != names[p['x']] or p['x'] not in kinds[new.NEW[p['relation']][1]]:
            raise SystemExit(f"{r['pair']} {r['sentence']}: not a reading of its pair")
    before, ids = harvest.earlier(topics, direction)
    old, digests = actions.judged()
    plain, paragraphs = [harvest.harvest.plain(t) for t in text.values()], [s.split('#')[0] for _, s in text]
    if {s for _, s in text} & (ids | old) or {actions.digest(t) for t in text.values()} & digests or set(plain) & before['text'] or set(paragraphs) & before['paragraph']:
        raise SystemExit('a sentence was judged before, or shares its paragraph with practice')
    if len(set(plain)) != len(plain) or len(set(paragraphs)) != len(paragraphs):
        raise SystemExit('two sentences share a text or a paragraph')
    return {'sentences, each once with exactly its reading and scores': len(text), 'new actions': len({r['relation'] for r in reading}), 'drawn again from the raw readings and the same': True, 'scored both ways round': len(model),
            'actions whose words meet those of an earlier one': flow['actions whose words meet those of an earlier one in a drawn sentence'],
            'raw files': {os.path.basename(f): locks.sha(f) for f in sorted(glob.glob(f'{work}/{harvest.WHICH}_*.json') + glob.glob(f'{work}/model.json.?'))}, 'judged before, or in a paragraph of practice': 0, 'texts or paragraphs twice': 0}


def freeze(work, topics, direction):
    for path in (FROZEN, VOTES, RESULT):
        if os.path.exists(path):
            raise SystemExit(f'{os.path.basename(path)} is there already')
    if glob.glob(f'{work}/judge/*.ans'):
        raise SystemExit('somebody has read the test')
    receipt = whole(work, topics, direction)
    if actions.read(f'{HERE}/run/practice_somewhere.json') != harvest.somewhere(topics):
        raise SystemExit('run/practice_somewhere.json is not what the readings of practice give')
    if actions.read(TRAINED) != json.loads(json.dumps(arms.trained())):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    receipt |= {'texts of practice as in the frozen.json of': {n: locks.sha(f'{HERE}/../{n}/frozen.json') for n in ('topic_gates', 'direction_check')},
                'training repeated and the same': True, 'commit before the freeze': locks.git('rev-parse', 'HEAD', folder=HERE)}
    actions.write(FROZEN, {'receipt': receipt, **inputs(work)})
    print(json.dumps(receipt, indent=1))


def check(work):
    if not os.path.exists(FROZEN):
        raise SystemExit('freeze first')
    was, now = actions.read(FROZEN), inputs(work)
    was.pop('receipt', None)
    if was != now:
        raise SystemExit(f"not the frozen ones: {[f'{p}: {k}' for p in was for k in {*was[p], *now[p]} if was[p].get(k) != now[p].get(k)][:9]}")


def sealed():
    if not locks.git('ls-files', '--', FROZEN, folder=HERE) or locks.git('status', '--porcelain', '--', FROZEN, folder=HERE):
        raise SystemExit('commit frozen.json first')


def rows():
    import kind_readers
    label, model = kind_readers.labels(), actions.read(f'{HERE}/run/model.json')
    out = [{**r, 'label': label[k], 'model': model[k]} for r in actions.read(f'{HERE}/run/readings.json') for k in [f"{r['pair']} {r['sentence']}"]]
    if len(out) != len(label):
        raise SystemExit('a vote has no sentence')
    return out


def text(commit):
    trained, everything = actions.read(TRAINED), rows()
    some = arms.items(everything)
    if not some:
        return 'Every statement is unsure: inconclusive, n/a.\n'
    y, back, out = arms.right(some), arms.reversed_(some), []
    other, names, unsure = ~y & ~back, {r['relation'] for r, _ in some}, sum(v == 'unsure' for r in everything for v in r['label'].values())
    few = y.sum() < FEWEST_RIGHT or len(names) < FEWEST_ACTIONS
    out.append(f'Votes: commit {commit[:12]}, sha256 {locks.sha(VOTES)[:16]}.')
    out.append(f'{len(everything)} sentences of {len(names)} new actions, {2 * len(everything)} statements, {unsure} of them unsure and left out. {len(some)} scored: {y.sum()} right, {back.sum()} the wrong way round, {other.sum()} others.')
    z = {a: arms.matrix(some, a) @ np.array(trained[a]['numbers']) for a in arms.ARMS}
    lost, yes = {a: gates.loss(v, y) for a, v in z.items()}, {a: v >= trained[a]['cutoff'] for a, v in z.items()}
    for a in arms.ARMS:
        part = [f'{yes[a][k].mean():.1%}' if k.any() else 'n/a' for k in (y, back, other)]
        out.append(f'  {a:9} log loss {lost[a].mean():.4f}; accepted at the cutoff from practice: {part[0]} of the right, {part[1]} of those the wrong way round, {part[2]} of the others')

    def compare(name, b, a, keep=None, verdict=True):
        keep = np.ones(len(some), bool) if keep is None else keep
        part, g = [s for s, k in zip(some, keep) if k], (lost[a] - lost[b])[keep]
        if len({r['relation'] for r, _ in part}) < 2:
            out.append(f'{name}: n/a, too few')
            return
        low, high = gates.interval(g, part, 10000)
        says = '' if not verdict else ': inconclusive (too few)' if few else ': it helps' if low > 0 else ': it harms' if high < 0 else ': inconclusive'
        out.append(f'{name}: log loss lower by {g.mean():+.4f} ({low:+.4f} to {high:+.4f}){says}')

    def shares(name, b, a, keep):
        part = [s for s, k in zip(some, keep) if k]
        if len({r['relation'] for r, _ in part}) < 2:
            out.append(f'  {name}: n/a, too few')
            return
        p, q = yes[b][keep], yes[a][keep]
        low, high = last.share_interval(p, q, part)
        out.append(f'  {name}, accepted {p.mean():.1%} by {b} and {q.mean():.1%} by {a}: {p.mean() - q.mean():+.1%} ({low:+.1%} to {high:+.1%})')
    compare('FIRST, the one main question: how well the party that Prolog reads fits, over direction', *arms.PAIRS['FIRST'])
    compare('SECOND, planned, not corrected: the same over direction and something of the right kind anywhere in the sentence', *arms.PAIRS['SECOND'])
    compare('THIRD, planned, not corrected: direction over the model that compares both ways, now on new actions', *arms.PAIRS['THIRD'])
    out.append('At the cutoffs from practice, no verdict:')
    for b, a in (arms.PAIRS['FIRST'], ('kind', 'model')):
        for n, k in (('others', other), ('the wrong way round', back), ('right', y)):
            shares(n, b, a, k)
    out.append('For description only.')
    compare('  the right kind anywhere, over direction', 'anywhere', 'direction', verdict=False)
    compare('  direction and kind, over the model', 'kind', 'model', verdict=False)
    kind_of = np.array([new.NEW[r['relation']][1] for r, _ in some])
    for k in ('countries', 'companies', 'organizations'):
        compare(f'  FIRST among {k}', *arms.PAIRS['FIRST'], kind_of == k, False)
    met = set(actions.read(f'{HERE}/run/flow.json')['actions whose words meet those of an earlier one in a drawn sentence'])
    compare('  FIRST without the actions that share a word with an earlier one', *arms.PAIRS['FIRST'], np.array([r['relation'] not in met for r, _ in some]), False)
    known = np.array([bool(r[w]) for r, w in some])
    compare('  FIRST where Prolog reads the statement', *arms.PAIRS['FIRST'], known, False)
    w = np.array([1 / r['sampled'] for r, _ in some])
    g = lost['direction'] - lost['kind']
    out.append(f'  FIRST with every sentence weighed by how many it was drawn from: {(g * w).sum() / w.sum():+.4f}')
    ways = [arms.level(r, v) for r, v in some]
    for n in gates.gate.LEVELS:
        m = np.array([v == n for v in ways])
        out.append(f'  the party read is {n}: {m.sum()} statements, ' + (f'{y[m].mean():.1%} right' if m.any() else 'n/a'))
    per = collections.defaultdict(float)
    for v, (r, _) in zip(g, some):
        per[r['relation']] += v
    best = max(per, key=per.get)
    keep = np.array([r['relation'] != best for r, _ in some])
    out.append(f"  FIRST without the action that gains most ({best}): {f'{g[keep].mean():+.4f}' if keep.any() else 'n/a'}; {sum(v > 0 for v in per.values())} of {len(per)} actions gain")
    return '\n'.join(out) + '\n'


def score(work, again=False):
    check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('scored before' if not again else 'not scored yet')
    said = text(locks.committed(VOTES, FROZEN))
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
    {'freeze': freeze, 'check': check, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](*sys.argv[2:])

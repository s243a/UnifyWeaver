#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of Prolog as a check on direction. PLAN.md says what is counted.

    ... python3 direction_result.py freeze WORK_DIR HARVEST_DIR     # frozen.json, before a reader starts
    ... python3 direction_result.py check WORK_DIR                  # stops unless everything is as frozen
    ... python3 direction_result.py score WORK_DIR                  # run/result.txt, once
    ... python3 direction_result.py again WORK_DIR                  # a repeat, which must give the same text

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
sys.path[:0] = [HERE, f'{HERE}/../topic_gates']
import actions  # noqa: E402
import direction_arms as arms  # noqa: E402
import direction_draw as draw  # noqa: E402
import topic_result as locks  # noqa: E402

gates, harvest = arms.gates, draw.harvest
locks.FOLDERS = tuple(dict.fromkeys(locks.FOLDERS + ('topic_gates',)))
FROZEN, VOTES, RESULT, TRAINED = (f'{HERE}/{n}' for n in ('frozen.json', 'run/votes.json', 'run/result.txt', 'run/trained.json'))
FEWEST_RIGHT, FEWEST_REVERSED, FEWEST_ACTIONS = 100, 100, 40


def texts(work):
    """{(pair, sentence): text} of the declared pairs only, each once and exactly those with a reading."""
    rows = [(p['id'], r['id'], r['text']) for p in actions.read(f'{HERE}/run/pairs.json') for r in actions.read(f"{work}/cand/{p['id']}.json")['top']]
    reading = [(r['pair'], r['sentence']) for r in actions.read(f'{HERE}/run/readings.json')]
    out = {(p, s): t for p, s, t in rows}
    if len(out) != len(rows) or len(set(reading)) != len(reading) or set(out) != set(reading):
        raise SystemExit('the sentences are not exactly those with a reading')
    return out


def prior():
    """The actions that ../topic_gates practised on, and the ones that only its test had: from its two committed lists and nothing else."""
    a, b = ({p['relation'] for p in actions.read(f'{draw.OLD}/{w}_pairs.json')} for w in ('practice', 'test'))
    return a, b - a


def inputs(work):
    mine = sorted(f for f in glob.glob(f'{HERE}/*.*') + glob.glob(f'{HERE}/run/*.json') if os.path.basename(f) not in ('frozen.json', 'README.md', 'votes.json'))
    return {'files': {os.path.relpath(f, HERE): locks.sha(f) for f in mine}, 'texts': {' '.join(k): hashlib.sha256(t.encode()).hexdigest() for k, t in texts(work).items()}, **locks.around()}


def whole(work, topics):
    """Every sentence has a reading, a word order and two scores, belongs to its pair, and is new in id, text and paragraph."""
    text, reading, pairs = texts(work), actions.read(f'{HERE}/run/readings.json'), {p['id']: p for p in actions.read(f'{HERE}/run/pairs.json')}
    order, model, keys = actions.read(f'{HERE}/run/order.json'), actions.read(f'{HERE}/run/model.json'), {' '.join(k) for k in text}
    if not keys == set(order) == set(model) or not all(set(m) == set(gates.WAYS) and np.isfinite([*m.values()]).all() for m in model.values()):
        raise SystemExit('a word order or a score is missing')
    forms, names, kinds = actions.everything(), actions.anchors(), actions.kinds()
    for r in reading:
        p = pairs[r['pair']]
        if r['relation'] != p['relation'] or not (r['by'] or r['to']) or p['anchor'] != names[p['x']] or p['x'] not in kinds[forms[p['relation']][1]]:
            raise SystemExit(f"{r['pair']} {r['sentence']}: not a reading of its pair")
        if order[f"{r['pair']} {r['sentence']}"] != draw.order(forms[p['relation']][0], p['anchor'], text[r['pair'], r['sentence']]):
            raise SystemExit(f"{r['pair']} {r['sentence']}: another word order")
    if not all(np.isfinite(r['sampled']) and 0 < r['sampled'] <= 1 for r in reading):
        raise SystemExit('a share of the draw is not above 0 and up to 1')
    if strange := {r['relation'] for r in reading} - set.union(*prior()):
        raise SystemExit(f'actions that ../topic_gates never judged: {sorted(strange)}')
    before, ids = draw.of_topics(topics)
    old, digests = actions.judged()
    plain, paragraphs = [harvest.plain(t) for t in text.values()], [s.split('#')[0] for _, s in text]
    if {s for _, s in text} & (ids | old) or {actions.digest(t) for t in text.values()} & digests or set(plain) & before['text'] or set(paragraphs) & before['paragraph']:
        raise SystemExit('a sentence was judged before, or shares its paragraph with practice')
    if len(set(plain)) != len(plain) or len(set(paragraphs)) != len(paragraphs):
        raise SystemExit('two sentences share a text or a paragraph')
    return {'sentences, each once with exactly its reading, word order and scores': len(text), 'judged before, or in a paragraph of practice': 0, 'texts or paragraphs twice': 0}


def freeze(work, topics):
    for path in (FROZEN, VOTES, RESULT):
        if os.path.exists(path):
            raise SystemExit(f'{os.path.basename(path)} is there already')
    if glob.glob(f'{work}/judge/*.ans'):
        raise SystemExit('somebody has read the test')
    if actions.read(f'{HERE}/run/practice_order.json') != draw.practice_order(topics):
        raise SystemExit('run/practice_order.json is not what the frozen practice sentences give')
    if actions.read(TRAINED) != json.loads(json.dumps(arms.trained())):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    out = inputs(work)
    receipt = {**whole(work, topics), 'texts of ../topic_gates as in its frozen.json': locks.sha(f'{draw.OLD}/frozen.json'), 'word order of practice and training repeated and the same': True, 'commit before the freeze': locks.git('rev-parse', 'HEAD', folder=HERE)}
    actions.write(FROZEN, {'receipt': receipt, **out})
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
    import direction_readers as readers
    label, order, model = readers.labels(), actions.read(f'{HERE}/run/order.json'), actions.read(f'{HERE}/run/model.json')
    out = [{**r, 'label': label[k], 'order': order[k], 'model': model[k]} for r in actions.read(f'{HERE}/run/readings.json') for k in [f"{r['pair']} {r['sentence']}"]]
    if len(out) != len(label):
        raise SystemExit('a vote has no sentence')
    return out


def share_interval(a, b, some, seed=20270126, draws=10000):
    """95% of the difference of two shares, the same statements in both, when whole actions are drawn again."""
    sums = collections.defaultdict(lambda: [0, 0])
    for d, (r, _) in zip(a.astype(int) - b.astype(int), some, strict=True):
        sums[r['relation']][0] += d
        sums[r['relation']][1] += 1
    s, rng = np.array([sums[k] for k in sorted(sums)]), np.random.default_rng(seed)
    got = s[rng.integers(0, len(s), (draws, len(s)))].sum(1)
    return tuple(np.percentile(got[:, 0] / got[:, 1], [2.5, 97.5]))


def text(commit):
    trained, everything = actions.read(TRAINED), rows()
    some = arms.items(everything)
    if not some:
        return 'Every statement is unsure: inconclusive, n/a.\n'
    y, back, out = arms.right(some), arms.reversed_(some), []
    names, unsure = {r['relation'] for r, _ in some}, sum(v == 'unsure' for r in everything for v in r['label'].values())
    out.append(f'Votes: commit {commit[:12]}, sha256 {locks.sha(VOTES)[:16]}.')
    out.append(f'{len(everything)} sentences of {len(names)} actions, {len(some)} statements: {y.sum()} right, {back.sum()} the wrong way round, {(~y & ~back).sum()} wrong both ways or alone. {unsure} unsure and left out of every arm.')
    z = {a: arms.matrix(some, a) @ np.array(trained[a]['numbers']) for a in arms.ARMS}
    lost, yes = {a: gates.loss(v, y) for a, v in z.items()}, {a: v >= trained[a]['cutoff'] for a, v in z.items()}
    few = y.sum() < FEWEST_RIGHT or back.sum() < FEWEST_REVERSED or len(names) < FEWEST_ACTIONS
    for a in arms.ARMS:
        part = [f'{yes[a][k].mean():.1%}' if k.any() else 'n/a' for k in (y, back, ~y & ~back)]
        out.append(f'  {a:7} log loss {lost[a].mean():.4f}; accepted at the cutoff from practice: {part[0]} of the right, {part[1]} of those the wrong way round, {part[2]} of the others')

    def compare(name, b, a, keep=None, verdict=True):
        keep = np.ones(len(some), bool) if keep is None else keep
        part, g = [s for s, k in zip(some, keep) if k], (lost[a] - lost[b])[keep]
        if len({r['relation'] for r, _ in part}) < 2:
            out.append(f'{name}: n/a, too few')
            return
        low, high = gates.interval(g, part, 10000)
        says = '' if not verdict else ': inconclusive (too few)' if few else ': it helps' if low > 0 else ': it harms' if high < 0 else ': inconclusive'
        out.append(f'{name}: log loss lower by {g.mean():+.4f} ({low:+.4f} to {high:+.4f}){says}')
    compare("FIRST, the one main question: Prolog's direction over the model that checks itself", 'prolog', 'model')
    compare("SECOND, not corrected for being another one: Prolog's direction over the model and plain word order", 'all', 'order')
    wrong, good = [s for s, k in zip(some, back) if k], [s for s, k in zip(some, y) if k]
    for name, k, part in (('the wrong way round', back, wrong), ('right', y, good)):
        if len({r['relation'] for r, _ in part}) < 2:
            out.append(f'THIRD: {name}: n/a, too few')
            continue
        low, high = share_interval(yes['prolog'][k], yes['model'][k], part)
        out.append(f"THIRD, no verdict, at the cutoffs from practice: {name}, accepted {yes['prolog'][k].mean():.1%} with Prolog and {yes['model'][k].mean():.1%} without, {yes['prolog'][k].mean() - yes['model'][k].mean():+.1%} ({low:+.1%} to {high:+.1%})")
    out.append('For description only.')
    compare('  the kind of the other party over direction alone', 'kinds', 'prolog', verdict=False)
    compare('  word order over the model that checks itself', 'order', 'model', verdict=False)
    compare('  the model that checks itself over the model that does not', 'model', 'one', verdict=False)
    _, only = prior()
    compare('  FIRST in the actions that only the topic test had judged', 'prolog', 'model', np.array([r['relation'] in only for r, _ in some]), False)
    w = np.array([1 / r['sampled'] for r, _ in some])
    g = lost['model'] - lost['prolog']
    out.append(f'  FIRST with every sentence weighed by how many it was drawn from: {(g * w).sum() / w.sum():+.4f}')
    one = [r for r in everything if sorted(r['label'].values()) == ['no', 'yes']]
    way = ['by' if r['label']['by'] == 'yes' else 'to' for r in one]
    model = [r['model'][v] > r['model'][arms.OTHER[v]] for r, v in zip(one, way)]
    reads = ['right' if r[v] and not r[arms.OTHER[v]] else 'wrong' if r[arms.OTHER[v]] and not r[v] else 'both' for r, v in zip(one, way)]
    order = [r['order'][0] * (1 if v == 'by' else -1) > 0 for r, v in zip(one, way)]
    out.append(f'  Of {len(one)} sentences where exactly one way round is right: the model scores it higher in {sum(model)}, word order gets {sum(order)}, Prolog reads only it in {reads.count("right")}, only the other in {reads.count("wrong")}, both in {reads.count("both")}')
    bad = [r for r, m in zip(reads, model) if not m]
    out.append(f'  Where the model did not score the right one higher ({len(bad)}): Prolog reads the right one in {bad.count("right")}, the wrong one in {bad.count("wrong")}, both in {bad.count("both")}')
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

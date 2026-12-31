#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the signs on new search lists. PLAN.md says what is counted.

    ... python3 list_result.py freeze WORK_DIR     # frozen.json, before a reader starts
    ... python3 list_result.py check WORK_DIR      # stops unless everything is as frozen
    ... python3 list_result.py score WORK_DIR      # run/result.txt, once
    ... python3 list_result.py again WORK_DIR      # a repeat, which must give the same text

WORK_DIR has cand/, out/, judge/ and earlier/. ... stands for the model files, as in ../topic_gates/topic_result.py, whose locks these are.
"""
import collections
import glob
import hashlib
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import list_arms as arms  # noqa: E402
import list_earlier  # noqa: E402

seek, gate, read, WAYS, OTHER, closer = arms.seek, arms.gate, arms.read, arms.WAYS, arms.OTHER, arms.more.closer
locks = seek.load('locks_of_lists', 'topic_gates/topic_result')
locks.FOLDERS = (*locks.FOLDERS, 'topic_gates', 'direction_check', 'kind_check')
locks.PACKAGES = (*locks.PACKAGES, 'scipy')
FROZEN, VOTES, ATTESTED, RESULT, TRAINED = (f'{HERE}/{n}' for n in ('frozen.json', 'run/votes.json', 'run/attested.json', 'run/result.txt', 'run/trained.json'))
LATER = ('frozen.json', 'README.md', 'votes.json', 'attested.json')
FEWEST_SEARCHES, FEWEST_ACTIONS, USEFUL = 100, 40, .02


def texts(work):
    """{(pair, sentence): (cosine, text)} of the kept pairs, twenty of each and each once."""
    out = {}
    for p in read(f'{HERE}/pairs.json'):
        out |= {(p['id'], r['id']): (r['cosine'], r['text']) for r in seek.twenty(f'{work}/cand', p['id'])}
    return out


def inputs(work):
    mine = sorted(f for f in glob.glob(f'{HERE}/*.*') + glob.glob(f'{HERE}/run/*.json') if os.path.basename(f) not in LATER)
    raw = [f"{work}/cand/{p['id']}.json" for p in read(f'{HERE}/wide.json')] + sorted(glob.glob(f'{work}/out/*.json'))          # also what the pairs that are left out were judged by
    return {'files': {os.path.relpath(f, HERE): locks.sha(f) for f in mine}, 'raw': {os.path.relpath(f, work): locks.sha(f) for f in raw}, 'texts': {' '.join(k): [c, hashlib.sha256(t.encode()).hexdigest()] for k, (c, t) in texts(work).items()}, **locks.around()}


def rows(text):
    """The new sentences with everything that the arms use. Stops unless each stands there exactly once and is well formed."""
    model, reading, found, bare, own = (read(f'{HERE}/run/{n}.json') for n in ('model', 'readings', 'frames', 'bare', 'own'))
    pairs, frames = {p['id']: p for p in read(f'{HERE}/pairs.json')}, {(p, s): x for p, s, x in found}
    keys, there = [(r['pair'], r['sentence']) for r in reading], {tuple(x.split(' ')[1:]): x[0] == '1' for x in read(f'{HERE}/run/somewhere.json')}
    if len(set(keys)) != len(keys) or len(frames) != len(found) or not set(keys) == {tuple(k.split(' ')) for k in model} == set(frames) == set(there) == set(text):
        raise SystemExit('the readings, the frames or the scores are not those of the sentences')
    closer.well_formed(found, bare, own, {p: v['relation'] for p, v in pairs.items()}, (None, *closer.RULES))
    out = []
    for k, r in zip(keys, reading, strict=True):
        said = model[' '.join(k)]
        if r['relation'] != pairs[k[0]]['relation'] or r['relation'] not in seek.NEW or r['kind_somewhere'] > there[k]:          # that one was asked only where the searched word stands
            raise SystemExit(f'{k}: not a reading of its pair')
        if set(said) != set(WAYS) or not all(isinstance(v, float) and math.isfinite(v) for v in said.values()):
            raise SystemExit(f'{k}: no finite score')
        out.append({**{n: r[n] for n in ('pair', 'relation', 'sentence', *WAYS)}, 'somewhere': there[k], 'cosine': text[k][0], 'model': said,
                    **closer.closest(frames[k], bare.get(r['relation'], {}), own.get(r['relation'], {}))})
    return out


def whole(work):
    """The pairs are the ones that seek.py picks and keeps, with new actions, and no sentence of theirs was judged before under any id."""
    text, pairs, wide = texts(work), read(f'{HERE}/pairs.json'), read(f'{HERE}/wide.json')
    if wide != seek.roster(read(f'{HERE}/counts.json')):
        raise SystemExit('wide.json is not what the draw gives')
    kept, scores, best = seek.kept(wide, f'{work}/cand', sorted(glob.glob(f'{work}/out/w?.json')))
    if kept != pairs or best != read(f'{HERE}/run/best.json') or scores != read(f'{HERE}/run/model.json'):
        raise SystemExit("the kept pairs or their scores are not what the model's runs give")
    if {p['relation'] for p in pairs} & set(seek.OLD) or {s for _, s in text} & seek.judged() or {seek.digest(t) for _, t in text.values()} & set(read(f'{HERE}/run/seen_texts.json')):
        raise SystemExit('an action was in a list before, or a sentence was judged before')
    earlier, made, sizes = list_earlier.check(f'{work}/earlier'), rows(text), lambda some: {'pairs': len(some), 'actions': len({p['relation'] for p in some}), 'names': len({p['x'] for p in some})}
    last, new = arms.means([r for r in arms.practice() if r['pair'][0] == 'm']), arms.means(made)
    both = {n: [*last[n], *new[n]] for n in new}
    return {'drawn': sizes(wide), 'kept': sizes(pairs), "the model's best score in a kept pair is at least": min(v for p, v in best if p in {q['id'] for q in pairs}), 'sentences': len(made),
            'different ids': len({s for _, s in text}), 'different texts': len({seek.digest(t) for _, t in text.values()}),
            'the pairs picked and kept again and the same': True, 'judged before, by id or by text': 0, 'earlier tests': earlier, 'Prolog reads the searched word in': sum(bool(r['by'] or r['to']) for r in made),
            'a frame counts in': sum(bool(r['more']) for r in made), 'mean of each sign and how often it is there, in the last used list and in the new ones': both}


def freeze(work):
    for path in (FROZEN, VOTES, ATTESTED, RESULT):
        if os.path.exists(path):
            raise SystemExit(f'{os.path.basename(path)} is there already')
    if [f for f in glob.glob(f'{work}/judge/*') if os.path.basename(f) not in ('HOW.md', 'codebook.md')]:
        raise SystemExit('somebody has read the test')
    receipt = whole(work)
    if read(TRAINED) != json.loads(json.dumps(arms.trained())):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    if arms.used_somewhere(*sorted(glob.glob(f'{work}/earlier/*'))) != read(f'{HERE}/run/practice_somewhere.json'):          # the texts are those that whole() just compared with the earlier tests
        raise SystemExit('run/practice_somewhere.json is not what the used sentences give')
    if arms.new_somewhere(f'{work}/cand') != read(f'{HERE}/run/somewhere.json'):
        raise SystemExit('run/somewhere.json is not what the new sentences give')
    receipt |= {'training repeated and the same': True, 'the right kind anywhere, asked in the same way of every used and every new sentence, repeated and the same': True, 'commit before the freeze': locks.git('rev-parse', 'HEAD', folder=HERE)}
    seek.topic.write(FROZEN, {'receipt': receipt, **inputs(work)})
    print(json.dumps(receipt, indent=1))


def check(work):
    if not os.path.exists(FROZEN):
        raise SystemExit('freeze first')
    was, now = read(FROZEN), json.loads(json.dumps(inputs(work)))
    was.pop('receipt', None)
    if was != now:
        raise SystemExit(f"not the frozen ones: {[f'{p}: {k}' for p in was for k in {*was[p], *now[p]} if was[p].get(k) != now[p].get(k)][:9]}")


def sealed():
    if not locks.git('ls-files', '--', FROZEN, folder=HERE) or locks.git('status', '--porcelain', '--', FROZEN, folder=HERE):
        raise SystemExit('commit frozen.json first')


def attested():
    """The hash of what the readers said about how they wrote their answers. Stops unless it was committed with the votes and every reader said it."""
    import list_readers
    if locks.committed(ATTESTED, FROZEN) != locks.committed(VOTES, FROZEN):
        raise SystemExit('the votes and what the readers said were not committed together')
    said = read(ATTESTED)
    if not {k[0] for k in said} >= {'A', 'B'} or any(v != list_readers.SAID for v in said.values()):
        raise SystemExit('a reader has not said that every line was written by hand')
    return locks.sha(ATTESTED)[:16]


def both_ways(gains, *groups):
    """An interval for the mean that allows for searches that share an action and searches that share a name (Cameron, Gelbach and Miller 2011)."""
    keys, mean = sorted(gains), statistics.mean(gains.values())

    def spread(of):
        total = collections.defaultdict(float)
        for k in keys:
            total[of(k)] += gains[k] - mean
        return sum(v * v for v in total.values()) * len(total) / max(1, len(total) - 1)
    a, b = groups
    wide = max(spread(lambda k: a[k[0]]) + spread(lambda k: b[k[0]]) - spread(lambda k: (a[k[0]], b[k[0]])), spread(lambda k: a[k[0]]), spread(lambda k: b[k[0]]))          # never narrower than either alone
    off = 1.96 * math.sqrt(wide) / len(keys)
    return mean, mean - off, mean + off


def verdict(mean, low, high, few):
    return 'inconclusive (too few)' if few else 'a gain' if low > 0 and mean >= USEFUL else 'no useful gain' if high < USEFUL else 'inconclusive'


def text_of(every, trained, commit, names):
    """The whole result. every: the rows with their settled labels."""
    action, name, out = {r['pair']: r['relation'] for r in every}, names, []
    lists = {a: arms.lists(every, a) for a in arms.ARMS}
    order = {a: {k: arms.precision(trained[a]['order'], *v) for k, v in lists[a].items()} for a in arms.ARMS}
    keys = list(order['model'])
    if not keys:
        return 'No search has a right sentence: inconclusive, n/a.\n'
    few = len(keys) < FEWEST_SEARCHES or len({action[p] for p, _ in keys}) < FEWEST_ACTIONS
    some = arms.statements(every)
    y = np.array([r['label'][w] == 'yes' for r, w in some])
    z = {a: arms.table(some, a)[0] @ np.array(trained[a]['foresee']) for a in arms.ARMS}
    lost = {a: arms.lost(v, y) for a, v in z.items()}
    unsure = sum(v == 'unsure' for r in every for v in r['label'].values())
    out.append(f'Votes: commit {commit[:12]}, sha256 {locks.sha(VOTES)[:16] if os.path.exists(VOTES) else "none"}.')
    out.append(f'{len(action)} pairs of searches, {len(set(action.values()))} actions, {len(set(name.values()))} names, {len(every)} sentences. {len(keys)} of {2 * len(action)} searches have a right sentence. '
               f'{len(some)} statements, {y.sum()} right, and {unsure} unsure, which count as not right in the order and are left out of the log loss.')
    for a in arms.ARMS:
        first = [first_is_right(trained[a]['order'], *lists[a][k]) for k in keys]
        shown = z[a] >= trained[a]['cutoff']
        out.append(f'  {a:7} average precision {statistics.mean(order[a].values()):.3f}; a right one on top in {statistics.mean(first):.1%}; log loss {lost[a].mean():.4f}; '
                   f'over all statements a right one is above a wrong one in {above(z[a], y):.1%}; '
                   f'at the cutoff from practice {shown[y].mean():.1%} of the right ones and {(shown & ~y).sum()} wrong ones are shown')

    def compare(title, b, a, use=None, group=action, says=True):
        mine = [k for k in keys if use is None or use(k)]
        if len({group[p] for p, _ in mine}) < 2:
            out.append(f'{title}: n/a, too few')
            return
        gains = {k: order[b][k] - order[a][k] for k in mine}
        mean, (low, high) = statistics.mean(gains.values()), gate.interval(gains, group, 10000)
        out.append(f'{title}: average precision {mean:+.4f} ({low:+.4f} to {high:+.4f})' + (f': {verdict(mean, low, high, few)}' if says else f', {len(mine)} searches'))
    compare('FIRST, the one main question: everything over the model alone', 'whole', 'model')
    compare('SECOND, planned, not corrected: the two checks alone over the model alone', 'checks', 'model')
    mean, low, high = arms.by_action(lost['model'] - lost['whole'], some)
    out.append(f"THIRD, planned, not corrected: over all statements, log loss of everything lower than the model's by {mean:+.4f} ({low:+.4f} to {high:+.4f})"
               + f": {'inconclusive (too few)' if few else 'it helps' if low > 0 else 'it harms' if high < 0 else 'inconclusive'}")
    out.append('For description only.')
    compare('  what related words add: everything over the two checks', 'whole', 'checks', says=False)
    mean, low, high = arms.by_action(lost['model'] - lost['checks'], some)
    out.append(f'  log loss of the two checks lower than the model\'s by {mean:+.4f} ({low:+.4f} to {high:+.4f})')
    compare('  FIRST, drawn by name', 'whole', 'model', group=name, says=False)
    out.append('  FIRST, allowing for both a shared action and a shared name: average precision {:+.4f} ({:+.4f} to {:+.4f})'.format(*both_ways({k: order['whole'][k] - order['model'][k] for k in keys}, action, name)))
    for kind in ('countries', 'companies', 'organizations'):
        compare(f'  FIRST among {kind}', 'whole', 'model', lambda k, kind=kind: seek.actions().get(action[k[0]], (0, 0))[1] == kind, says=False)
    per = collections.defaultdict(float)
    for k in keys:
        per[action[k[0]]] += order['whole'][k] - order['model'][k]
    best = max(sorted(per), key=per.get)
    compare(f'  FIRST without the action that gains most ({best})', 'whole', 'model', lambda k: action[k[0]] != best, says=False)
    better, worse = (sum(s * (order['whole'][k] - order['model'][k]) > 1e-9 for k in keys) for s in (1, -1))
    out.append(f'  {better} searches are in a better order, {worse} in a worse one and {len(keys) - better - worse} the same')
    empty = {a: {k for k in ((p, w) for p in action for w in WAYS) if k not in order['model']} for a in arms.ARMS}
    count = len(empty['model'])
    for a in arms.ARMS:
        empty[a] -= {(r['pair'], w) for i, (r, w) in enumerate(some) if z[a][i] >= trained[a]['cutoff']}
    out.append(f"  of {count} searches with nothing right, {len(empty['model'])} show nothing with the model alone and {len(empty['whole'])} with everything")
    return '\n'.join(out) + '\n'


def above(z, y):
    """How often a right statement has a higher score than a wrong one, over all searches together. A tie counts half. How sure the scores are doesn't matter here."""
    from scipy.stats import rankdata
    n = int(y.sum())
    return (rankdata(z)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if 0 < n < len(y) else float('nan')


def first_is_right(weights, x, y, some):
    z = (x.double() @ arms.torch.tensor(weights, dtype=arms.torch.double)).tolist()
    return bool(y[min(range(len(z)), key=lambda i: (-z[i], -some[i]['cosine'], some[i]['sentence']))])


def score(work, again=False):
    import list_readers
    check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('scored before' if not again else 'not scored yet')
    commit, label, made = locks.committed(VOTES, FROZEN), list_readers.labels(), rows(texts(work))
    hand = attested()
    if set(label) != {(r['pair'], r['sentence']) for r in made}:
        raise SystemExit('the votes are not about these sentences')
    said = f'Every reader said that every answer was written by hand: sha256 {hand}.\n' + text_of([{**r, 'label': label[r['pair'], r['sentence']]} for r in made], read(TRAINED), commit, {p['id']: p['x'] for p in read(f'{HERE}/pairs.json')})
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
    arms.torch.set_num_threads(1)
    {'freeze': freeze, 'check': check, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](*sys.argv[2:])

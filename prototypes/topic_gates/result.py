#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the topic gates on actions that were never judged before. PLAN.md says what is counted.

    ... python3 result.py freeze WORK_DIR        # frozen.json, before a reader starts
    ... python3 result.py check WORK_DIR         # stops unless code, texts, readings and scores are the frozen ones
    ... python3 result.py score WORK_DIR         # run/result.txt, once
    ... python3 result.py again WORK_DIR         # a repeat, which must give the same text
"""
import collections
import glob
import hashlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402
import gates  # noqa: E402

FEWEST_RIGHT, FEWEST_ACTIONS = 100, 40
OTHERS = ('rule_gates/gate.py', 'who_did_what/judge.py', 'who_did_what/codebook.md', 'who_did_what/relations.py', 'other_party/look.py', 'other_party/party.pl', 'other_party/kinds.py',
          'noun_rules/rules.pl', 'noun_rules/check.py', 'fallback_rules/from_spacy.py', 'fallback_rules/defaults.pl', 'other_wordings/wording.py', 'more_frames/seek.py',
          'sentence_structure_test/retrieve.py')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def inputs(work):
    mine = sorted(f for f in glob.glob(f'{HERE}/*.*') + glob.glob(f'{HERE}/run/*.json') if os.path.basename(f) not in ('frozen.json', 'README.md', 'test_votes.json'))
    texts = {f"{p['id']} {r['id']}": hashlib.sha256(r['text'].encode()).hexdigest() for p in actions.read(f'{HERE}/test_pairs.json')
             for r in actions.read(f"{work}/test_cand/{p['id']}.json")['top']}
    return {'files': {os.path.relpath(f, HERE): sha(f) for f in mine + [f'{HERE}/../{n}' for n in OTHERS]}, 'texts': texts}


def whole(texts):
    """Every reading has one text, five cosines and two scores, and no text or action was judged before."""
    keys = [f"{r['pair']} {r['sentence']}" for r in actions.read(f'{HERE}/run/test_readings.json')]
    topic, model = (actions.read(f'{HERE}/run/test_{n}.json') for n in ('topics', 'model'))
    if len(set(keys)) != len(keys) or not set(keys) == set(texts) == set(topic) == set(model):
        raise SystemExit('the readings, texts, topics and scores do not fit together')
    if not all(np.isfinite([*t, *model[k].values()]).all() and len(t) == 5 and set(model[k]) == set(gates.WAYS) for k, t in topic.items()):
        raise SystemExit('a score is missing')
    if {r['relation'] for r in actions.read(f'{HERE}/run/test_readings.json')} - set(actions.of('test')):
        raise SystemExit('an action of practice is in the test')
    ids, _ = actions.judged()
    if {k.split(' ')[1] for k in keys} & (ids | {r['sentence'] for r in actions.read(f'{HERE}/run/practice_readings.json')}):
        raise SystemExit('a sentence was judged before')


def freeze(work):
    out = inputs(work)
    whole(out['texts'])
    now = actions.read(f'{HERE}/run/trained.json')
    gates.train()
    if actions.read(f'{HERE}/run/trained.json') != now:
        raise SystemExit('run/trained.json is not what the practice sentences give')
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('frozen before')
    actions.write(f'{HERE}/frozen.json', out)
    print(len(out['texts']), 'sentences frozen')


def check(work):
    was, now = actions.read(f'{HERE}/frozen.json'), inputs(work)
    if was != now:
        raise SystemExit(f"not the frozen ones: {[k for k in was['files'] if now['files'].get(k) != was['files'][k]] or 'the texts'}")


def foresee(trained, arm, some, model, share=None):
    t = trained[f'{arm}{" and model" if model else ""}']
    x, _ = gates.matrix(some, arm, t['heat'], model, share)
    return x @ np.array(t['numbers'])


def verdict(gain, some, right):
    low, high = gates.interval(gain, some, 10000)
    if right < FEWEST_RIGHT or len({r['relation'] for r, _ in some}) < FEWEST_ACTIONS:
        return low, high, 'inconclusive (too few)'
    return low, high, 'they help' if low > 0 else 'they harm' if high < 0 else 'inconclusive'


def text():
    trained, some = actions.read(f'{HERE}/run/trained.json'), gates.items(gates.rows('test'))
    y, out = np.array([r['label'][w] == 'yes' for r, w in some]), []
    names = {r['relation'] for r, _ in some}
    out.append(f'{len(some)} readings of {len(names)} actions, {y.sum()} right and {(~y).sum()} wrong.')
    seen, questions = {}, (('FIRST: switches over the general gates', False, 'general', 'switches'), ('SECOND: topics over the kind of the parties', False, 'kind', 'switches'),
                           ('THIRD: switches over the general gates, beside the model', True, 'general', 'switches'))
    for model in (False, True):
        for a in gates.ARMS:
            seen[a, model] = gates.loss(foresee(trained, a, some, model), y)
            out.append(f"  log loss, {a}{' and model' if model else ''}: {seen[a, model].mean():.4f}")
    for name, model, a, b in questions:
        low, high, says = verdict(seen[a, model] - seen[b, model], some, y.sum())
        out.append(f'{name}: lower by {(seen[a, model] - seen[b, model]).mean():+.4f} ({low:+.4f} to {high:+.4f}): {says}')
    gain = seen['general', False] - seen['switches', False]
    out.append('For description only.')
    for a, b, m in (('general', 'level', False), ('level', 'switches', False), ('general', 'kind', False), ('general', 'kind', True)):
        low, high = gates.interval(seen[a, m] - seen[b, m], some, 10000)
        out.append(f"  {b} over {a}{', beside the model' if m else ''}: {(seen[a, m] - seen[b, m]).mean():+.4f} ({low:+.4f} to {high:+.4f})")
    w = np.array([1 / r['sampled'] for r, _ in some])
    out.append(f'  FIRST with every reading weighed by how many it was drawn from: {(gain * w).sum() / w.sum():+.4f}')
    rng = np.random.default_rng(7)
    mixed = []
    for _ in range(200):
        order = rng.permutation(len(some))
        z = {id(r): gates.topics.shares(some[j][0]['topic'], trained['switches']['heat']) for (r, _), j in zip(some, order)}
        mixed.append((seen['general', False] - gates.loss(foresee(trained, 'switches', some, False, lambda r: z[id(r)]), y)).mean())
    out.append(f'  FIRST with the topics of other sentences: {np.mean(mixed):+.4f} on average, as good as the real ones in {np.mean(np.array(mixed) >= gain.mean()):.0%} of 200')
    top = [gates.NAMES[int(np.argmax(r['topic']))] for r, _ in some]
    for n in gates.NAMES:
        m = np.array([t == n for t in top])
        if m.any():
            out.append(f'  closest to {n}: {m.sum()} readings, {y[m].mean():.0%} right, FIRST {gain[m].mean():+.4f}')
    for q in gates.SIGNS:
        m = np.array([bool(gates.gate.signs(r, w).get(q)) for r, w in some])
        if m.sum() >= 15 and q not in ('many', 'other'):
            out.append(f'  {q}: {m.sum()} readings, {y[m].mean():.0%} right, FIRST {gain[m].mean():+.4f}')
    per = collections.defaultdict(float)
    for g, (r, _) in zip(gain, some):
        per[r['relation']] += g
    best = max(per, key=per.get)
    keep = np.array([r['relation'] != best for r, _ in some])
    out.append(f'  FIRST without the action that gains most ({best}): {gain[keep].mean():+.4f}; {sum(v > 0 for v in per.values())} of {len(per)} actions gain')
    return '\n'.join(out) + '\n'


def score(work, again=False):
    check(work)
    votes = f'{HERE}/run/test_votes.json'
    if subprocess.run(['git', '-C', HERE, 'status', '--porcelain', votes], capture_output=True, text=True).stdout or not os.path.exists(votes):
        raise SystemExit('commit the votes first')
    path = f'{HERE}/run/result.txt'
    if os.path.exists(path) != again:
        raise SystemExit('scored before' if not again else 'not scored yet')
    said = text()
    if again:
        with open(path) as f:
            print('the same' if f.read() == said else 'NOT the same')
    else:
        with open(path, 'x') as f:
            f.write(said)
        print(said)


if __name__ == '__main__':
    {'freeze': freeze, 'check': check, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](sys.argv[2])

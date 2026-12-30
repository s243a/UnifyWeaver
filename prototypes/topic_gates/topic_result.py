#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the topic gates on actions that were never judged before. PLAN.md says what is counted.

    ... python3 topic_result.py freeze WORK_DIR        # frozen.json, before a reader starts
    ... python3 topic_result.py check WORK_DIR         # stops unless code, texts, readings and scores are the frozen ones
    ... python3 topic_result.py score WORK_DIR         # run/result.txt, once
    ... python3 topic_result.py again WORK_DIR         # a repeat, which must give the same text
"""
import collections
import glob
import hashlib
import json
import os
import subprocess
import sys
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402
import gates  # noqa: E402
import harvest  # noqa: E402

FEWEST_RIGHT, FEWEST_ACTIONS = 100, 40
VOTES, FROZEN, RESULT, TRAINED = (f'{HERE}/{n}' for n in ('run/test_votes.json', 'frozen.json', 'run/result.txt', 'run/trained.json'))
# Everything that made the frozen inputs, down to the last helper: whole folders, by the hash that git gives them.
FOLDERS = ('attention_links', 'clause_rules', 'fallback_rules', 'fuller_frames', 'more_frames', 'noun_rules', 'other_party', 'other_wordings', 'related_words', 'rule_gates', 'sentence_structure_test',
           'who_did_what')
PACKAGES = ('numpy', 'spacy', 'en_core_web_md', 'onnxruntime', 'tokenizers', 'torch', 'transformers')
MODELS = {'MNLI_DIR': ('weights.bin', 'vocab.json', 'merges.txt', 'config.json'), 'ENCODER_DIR': ('model.onnx', 'tokenizer.json'), 'WNDB': ('index.sense', 'index.noun', 'index.verb', 'data.noun', 'data.verb'),
          'NAMES': ('',)}


def sha(path):
    done = hashlib.sha256()
    with open(path, 'rb') as f:
        while part := f.read(1 << 24):
            done.update(part)
    return done.hexdigest()


def git(*what, folder=HERE):
    done = subprocess.run(['git', '-C', folder, *what], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f'git {what[0]}: {done.stderr[:300]}')
    return done.stdout.strip()


def around():
    """The other folders, the packages and the models. A folder with a change or a file that isn't committed stops everything."""
    parent = os.path.dirname(HERE)
    if changed := git('status', '--porcelain', '--', *FOLDERS, folder=parent):
        raise SystemExit(f'changed: {changed}')
    trees = dict(reversed(x.split()[2:4]) for x in git('ls-tree', 'HEAD', *FOLDERS, folder=parent).splitlines())
    if set(trees) != set(FOLDERS):
        raise SystemExit('a folder is missing')
    models = {f'{k}/{n}': sha(os.path.join(os.environ[k], n) if n else os.environ[k]) for k, some in MODELS.items() for n in some}
    swipl = subprocess.run(['swipl', '--version'], capture_output=True, text=True).stdout.strip()
    return {'folders': trees, 'packages': {**{p: metadata.version(p) for p in PACKAGES}, 'swipl': swipl}, 'models': models}


def inputs(work):
    mine = sorted(f for f in glob.glob(f'{HERE}/*.*') + glob.glob(f'{HERE}/run/*.json') if os.path.basename(f) not in ('frozen.json', 'README.md', 'test_votes.json'))
    texts = {name: {' '.join(k): hashlib.sha256(t.encode()).hexdigest() for k, t in harvest.texts(work, which).items()} for name, which in (('texts', 'test'), ('practice_texts', 'practice'))}
    return {'files': {os.path.relpath(f, HERE): sha(f) for f in mine}, **texts, **around()}


def whole(work, texts):
    """Every reading has one text, five cosines and two scores, belongs to its pair, and was not judged before under any id."""
    reading, pairs = actions.read(f'{HERE}/run/test_readings.json'), {p['id']: p for p in actions.read(f'{HERE}/test_pairs.json')}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    topic, model = (actions.read(f'{HERE}/run/test_{n}.json') for n in ('topics', 'model'))
    if len(set(keys)) != len(keys) or not set(keys) == set(texts) == set(topic) == set(model):
        raise SystemExit('the readings, texts, topics and scores do not fit together')
    if not all(np.isfinite([*t, *model[k].values()]).all() and len(t) == 5 and set(model[k]) == set(gates.WAYS) for k, t in topic.items()):
        raise SystemExit('a score is missing')
    some, names, kinds = actions.of('test'), actions.anchors(), actions.kinds()
    if any(pairs[r['pair']]['relation'] != r['relation'] or r['relation'] not in some for r in reading):
        raise SystemExit('a reading has another action than its pair, or one that is not of the test')
    if any(p['anchor'] != names[p['x']] or p['x'] not in kinds[some[p['relation']][1]] for p in pairs.values()):
        raise SystemExit('a pair has a name that does not belong there')
    return apart(work, [r['sentence'] for r in reading])


def apart(work, mine):
    text = {s: t for (_, s), t in harvest.texts(work, 'test').items()}
    (ids, digests), before = actions.judged(), harvest.of_practice(work)
    plain = [harvest.plain(text[i]) for i in mine]
    paragraphs = [i.split('#')[0] for i in mine]
    if set(mine) & ids or {actions.digest(text[i]) for i in mine} & digests or set(plain) & before['text'] or set(paragraphs) & before['paragraph']:
        raise SystemExit('a sentence was judged before, or shares its paragraph with practice')
    if len(set(plain)) != len(mine) or len(set(paragraphs)) != len(mine):
        raise SystemExit('two readings of the test share a text or a paragraph')
    return {'test sentences, each once with exactly its reading, topics and scores': len(mine), 'practice sentences, each once with exactly its reading': len(harvest.texts(work, 'practice')),
            'sentences, texts or paragraphs of the test that are in practice or were judged before': 0, 'texts or paragraphs twice in the test': 0,
            'changed or uncommitted files in the helper folders': 0}


def freeze(work):
    for path in (FROZEN, VOTES, RESULT):
        if os.path.exists(path):
            raise SystemExit(f'{os.path.basename(path)} is there already')
    if glob.glob(f'{work}/test_judge/*.ans'):
        raise SystemExit('somebody has read the test')
    if actions.read(TRAINED) != json.loads(json.dumps(gates.trained())):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    out = inputs(work)
    receipt = {**whole(work, out['texts']), 'training repeated and the same': True, 'commit before the freeze': git('rev-parse', 'HEAD')}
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
    """No packet before frozen.json is committed."""
    if not git('ls-files', '--', FROZEN) or git('status', '--porcelain', '--', FROZEN):
        raise SystemExit('commit frozen.json first')


def committed(votes=VOTES, frozen=FROZEN):
    """The commit of the votes. Stops unless they are tracked as they stand, and were first committed after the freeze."""
    folder = os.path.dirname(frozen)
    out = []
    for path in (frozen, votes):
        if not os.path.exists(path) or not git('ls-files', '--', path, folder=folder) or git('status', '--porcelain', '--', path, folder=folder):
            raise SystemExit(f'commit {os.path.basename(path)} first')
        commits = git('log', '--format=%H', '--', path, folder=folder).splitlines()
        if len(commits) != 1:
            raise SystemExit(f'{os.path.basename(path)} was changed after it was committed')
        out += commits
    if out[0] == out[1] or subprocess.run(['git', '-C', folder, 'merge-base', '--is-ancestor', *out]).returncode:
        raise SystemExit('the votes were not committed after the freeze')
    return out[1]


def foresee(trained, arm, some, model, share=None):
    t = trained[f'{arm}{" and model" if model else ""}']
    x, _ = gates.matrix(some, arm, t['heat'], model, share)
    return x @ np.array(t['numbers'])


def verdict(gain, some, right):
    low, high = gates.interval(gain, some, 10000)
    if right < FEWEST_RIGHT or len({r['relation'] for r, _ in some}) < FEWEST_ACTIONS:
        return low, high, 'inconclusive (too few)'
    return low, high, 'they help' if low > 0 else 'they harm' if high < 0 else 'inconclusive'


def text(commit):
    trained, everything = actions.read(TRAINED), gates.rows('test')
    some, out = gates.items(everything), []
    y = np.array([r['label'][w] == 'yes' for r, w in some])
    names = {r['relation'] for r, _ in some}
    unsure = [(r['relation'], w) for r in everything for w in gates.WAYS if r[w] and r['label'][w] == 'unsure']
    out.append(f'Votes: commit {commit[:12]}, sha256 {sha(VOTES)[:16]}.')
    out.append(f'{len(some)} readings of {len(names)} actions in {len(everything)} sentences, {y.sum()} right and {(~y).sum()} wrong. '
               f'{len(unsure)} more are unsure and left out of every arm alike, of {len({a for a, _ in unsure})} actions.')
    seen, questions = {}, (('FIRST: topics over the general gates', False, 'general', 'switches'), ('SECOND: topics and kind over the kind of the parties alone', False, 'kind', 'both'),
                           ('THIRD: topics that move single rules, over a level for each topic', False, 'level', 'switches'),
                           ('FOURTH: topics over the general gates, beside the model', True, 'general', 'switches'))
    for model in (False, True):
        for a in gates.ARMS:
            seen[a, model] = gates.loss(foresee(trained, a, some, model), y)
            out.append(f"  log loss, {a}{' and model' if model else ''}: {seen[a, model].mean():.4f}")
    for name, model, a, b in questions:
        low, high, says = verdict(seen[a, model] - seen[b, model], some, y.sum())
        out.append(f'{name}: lower by {(seen[a, model] - seen[b, model]).mean():+.4f} ({low:+.4f} to {high:+.4f}): {says}')
    gain = seen['general', False] - seen['switches', False]

    def line(name, g, keep=None):
        keep = np.ones(len(some), bool) if keep is None else keep
        part = [s for s, k in zip(some, keep) if k]
        low, high = gates.interval(g[keep], part, 10000)
        out.append(f'  {name}: {g[keep].mean():+.4f} ({low:+.4f} to {high:+.4f}), {len(part)} readings')
    out.append('For description only.')
    for a, b, m in (('general', 'level', False), ('general', 'kind', False), ('kind', 'switches', False), ('general', 'kind', True), ('kind', 'both', True)):
        line(f"{b} over {a}{', beside the model' if m else ''}", seen[a, m] - seen[b, m])
    shared = set(actions.read(f'{HERE}/run/test_shared.json'))
    line('FIRST without the actions that share a word with one of practice', gain, np.array([r['relation'] not in shared for r, _ in some]))
    old = set(actions.of('test')) - set(actions.MORE)
    line('FIRST for the 116 actions of the first list', gain, np.array([r['relation'] in old for r, _ in some]))
    w = np.array([1 / r['sampled'] for r, _ in some])
    out.append(f'  FIRST with every reading weighed by how many it was drawn from: {(gain * w).sum() / w.sum():+.4f}')
    rng, mixed = np.random.default_rng(7), []
    keys = [(r['pair'], r['sentence']) for r in everything]
    for _ in range(100):
        order = rng.permutation(len(keys))
        z = {k: gates.topics.shares(everything[j]['topic'], trained['switches']['heat']) for k, j in zip(keys, order)}
        mixed.append((seen['general', False] - gates.loss(foresee(trained, 'switches', some, False, lambda r: z[r['pair'], r['sentence']]), y)).mean())
    out.append(f'  FIRST with the topics of another sentence, 100 times: {np.mean(mixed):+.4f} on average, {min(mixed):+.4f} to {max(mixed):+.4f}. This looks at the topics and is no p-value')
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
    out.append('  unsure, by action: ' + ', '.join(f'{a} {n}' for a, n in sorted(collections.Counter(a for a, _ in unsure).items())))
    return '\n'.join(out) + '\n'


def score(work, again=False):
    check(work)
    if os.path.exists(RESULT) != again:
        raise SystemExit('scored before' if not again else 'not scored yet')
    said = text(committed())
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
    {'freeze': freeze, 'check': check, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](sys.argv[2])

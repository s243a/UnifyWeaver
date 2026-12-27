# SPDX-License-Identifier: MIT OR Apache-2.0
"""Score the claims step on test/pairs.jsonl, once.

    python3 score_test.py record MNLI_DIR   # write test/inputs.json, before the run
    python3 score_test.py check MNLI_DIR    # inputs and counts, no answers
    python3 score_test.py run MNLI_DIR      # write test/answers.jsonl and test/result.txt
    python3 score_test.py repeat MNLI_DIR   # do today's rules give the same answers?
"""
import collections
import hashlib
import json
import os
import random
import subprocess
import sys

import read

sys.path.insert(0, os.path.join(read.HERE, '..', 'role_voice_scoring'))
import score as first  # noqa: E402  (the scoring of the role and voice pairs)

TEST = os.path.join(read.HERE, 'test')
ARMS = ('always open', 'words', 'roles', 'events', 'claims', 'trained model')
ANSWERS = ('yes', 'no', 'open', 'depends')
KINDS = ('reported', 'thought', 'taken as fact', 'taken as fact, denied', 'settles the action',
         'wished or tried', 'if, might, probably', 'because, after, without', 'what "not" reaches',
         'nobody, never, not true', 'plain')


def inputs(mnli):
    import en_core_web_sm
    near = {'claims.pl': '', 'claim_words.pl': '', 'read.py': '', 'score_test.py': '',
            'test/pairs.jsonl': '', 'test/readings.tsv': '',
            'arms.py': '../role_voice_scoring', 'parse_roles.py': '../sentence_structure_test'}
    out = {f: first.sha(os.path.join(read.HERE, folder, f)) for f, folder in near.items()}
    out |= {f'MNLI/{f}': first.sha(os.path.join(mnli, f))
            for f in ('config.json', 'model.safetensors', 'vocab.json', 'merges.txt')}
    out['en_core_web_sm files'] = first.folder_sha(os.path.dirname(en_core_web_sm.__file__))
    out['swipl'] = subprocess.run(['swipl', '--version'], capture_output=True, text=True,
                                  check=True).stdout.strip()
    return out | {p: first.importlib.metadata.version(p) for p in
                  ('spacy', 'en_core_web_sm', 'torch', 'transformers', 'safetensors')}


def load():
    """Every direction, with the answer that the writer and both blind readers gave."""
    with open(os.path.join(TEST, 'pairs.jsonl')) as f:
        pairs = [json.loads(line) for line in f]
    with open(os.path.join(TEST, 'readings.tsv')) as f:
        read_as = {r[0]: r[1:] for r in (line.rstrip('\n').split('\t') for line in f)}
    families = collections.Counter(p['family'] for p in pairs)
    assert len(pairs) == len({p['id'] for p in pairs}) == 176
    assert set(families.values()) == {4} and len(families) == 44
    assert all(set(read_as[p['id']]) == {f'{p["forward"]}/{p["backward"]}'} for p in pairs)
    return [{'id': p['id'], 'family': p['family'], 'kind': KINDS[p['kind'] - 1], 'way': way,
             'a': a, 'b': b, 'gold': gold} for p in pairs
            for way, a, b, gold in (('forward', p['a'], p['b'], p['forward']),
                                    ('backward', p['b'], p['a'], p['backward']))]


def answers(rows, mnli):
    import spacy
    nlp = spacy.load('en_core_web_sm')
    asked = [(r['a'], r['b']) for r in rows]
    parsed = {s: read.arms.read(nlp(s)) for pair in asked for s in pair}
    said = {'always open': ['open'] * len(rows),
            'words': [read.arms.by_words(parsed[a], parsed[b]) for a, b in asked],
            'roles': [read.arms.with_roles(parsed[a], parsed[b], parsed[a][2], parsed[b][2])
                      for a, b in asked],
            'events': read.ask(nlp, asked, 'main_flat'),
            'claims': read.ask(nlp, asked),
            'trained model': first.trained_model(mnli, asked)}
    assert all(len(v) == len(rows) and set(v) <= set(ANSWERS) for v in said.values())
    return [{k: r[k] for k in ('id', 'family', 'kind', 'way', 'gold')}
            | {arm: said[arm][i] for arm in ARMS} for i, r in enumerate(rows)]


def gain(rows, arm, base):
    """How many more directions arm gets right, with a 95% range over families."""
    by_family = collections.Counter()
    for r in rows:
        by_family[r['family']] += (r[arm] == r['gold']) - (r[base] == r['gold'])
    draw, each = random.Random(0), [by_family[f] for f in sorted({r['family'] for r in rows})]
    sums = sorted(sum(draw.choices(each, k=len(each))) for _ in range(10000))
    return sum(each), sums[249], sums[9749]


def report(rows):
    single = [r for r in rows if r['gold'] != 'depends']
    unsure = [r for r in rows if r['gold'] == 'depends']
    lines = []

    def table(title, parts, count):
        lines.append(f'{title:<36}' + ''.join(f'{a:>15}' for a in ARMS))
        for label, part in parts:
            lines.append(f'  {label + f" ({len(part)})":<34}'
                         + ''.join(f'{count(part, a):>15}' for a in ARMS))
        lines.append('')

    def right(part, arm):
        return sum(r[arm] == r['gold'] for r in part)

    table('Directions right', [('one answer', single), ('"depends"', unsure)], right)
    table('By answer', [(a, [r for r in single if r['gold'] == a]) for a in ANSWERS[:3]], right)
    table('By kind', [(k, [r for r in single if r['kind'] == k]) for k in KINDS], right)
    table('Mistakes', [('said yes, but it is open or no',
                        [r for r in single if r['gold'] != 'yes'])],
          lambda part, arm: sum(r[arm] == 'yes' for r in part))
    table('', [('said no, but it is open or yes', [r for r in single if r['gold'] != 'no'])],
          lambda part, arm: sum(r[arm] == 'no' for r in part))
    lines.append('More directions right than ... (95% range, drawing families)')
    for arm, base in (('claims', 'roles'), ('claims', 'events'), ('events', 'roles'),
                      ('claims', 'trained model')):
        lines.append('  {:<14}than {:<14}{:>5}  ({} to {})'.format(arm, base,
                                                                  *gain(single, arm, base)))
    plain = [r for r in single if r['kind'] == 'plain']
    wrong = {arm: sum(r[arm] in ('yes', 'no') and r[arm] != r['gold'] for r in single)
             for arm in ('roles', 'claims')}
    checks = {'better than events alone, whole range above 0': gain(single, 'claims', 'events')[1] > 0,
              'fewer wrong yes or no than roles': wrong['claims'] < wrong['roles'],
              'at most 2 behind events on the plain pairs':
              right(plain, 'claims') >= right(plain, 'events') - 2}
    lines += [''] + [f'{"pass" if ok else "fail"}: {name}' for name, ok in checks.items()]
    return '\n'.join(lines) + '\n'


def main(mode, mnli):
    path = os.path.join(TEST, 'inputs.json')
    rows, found = load(), inputs(mnli)
    if mode == 'record':
        assert not os.path.exists(os.path.join(TEST, 'result.txt')), 'already scored'
        with open(path, 'w') as f:
            f.write(json.dumps(found, indent=1) + '\n')
    with open(path) as f:
        expected = json.load(f)
    changed = sorted(k for k in found.keys() | expected.keys() if found.get(k) != expected.get(k))
    print('changed since the inputs were recorded:', ', '.join(changed) or 'nothing')
    print(dict(collections.Counter(r['gold'] for r in rows)))
    if mode not in ('run', 'repeat'):
        return
    if mode == 'run' and changed:
        sys.exit('not run')
    out = {'answers.jsonl': None, 'result.txt': None}
    if mode == 'run' and any(os.path.exists(os.path.join(TEST, f)) for f in out):
        sys.exit('already scored')
    rows = answers(rows, mnli)
    out = {'answers.jsonl': ''.join(json.dumps(r) + '\n' for r in rows), 'result.txt': report(rows)}
    if mode == 'repeat':
        for name, body in out.items():
            with open(os.path.join(TEST, name)) as f:
                print(name, 'the same' if f.read() == body else 'NOT the same')
        return
    for name, body in out.items():
        with open(os.path.join(TEST, name), 'x') as f:
            f.write(body)
    print({name: hashlib.sha256(body.encode()).hexdigest()[:16] for name, body in out.items()})
    print(out['result.txt'])


if __name__ == '__main__':
    main(*sys.argv[1:])

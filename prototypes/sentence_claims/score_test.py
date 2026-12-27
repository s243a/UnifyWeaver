# SPDX-License-Identifier: MIT OR Apache-2.0
"""Score the claims step on test/pairs.jsonl, once.

    python3 score_test.py record MNLI_DIR   # write test/inputs.json, before the run
    python3 score_test.py check MNLI_DIR    # inputs and counts, no answers
    python3 score_test.py run MNLI_DIR      # write test/run, or stop if anything changed
    python3 score_test.py repeat MNLI_DIR   # do today's rules give the same answers?
"""
import collections
import datetime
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
RUN = os.path.join(TEST, 'run')
ARMS = ('always open', 'words', 'roles', 'events', 'claims', 'trained model')
ANSWERS = ('yes', 'no', 'open', 'depends')
KINDS = ('reported', 'thought', 'taken as fact', 'taken as fact, denied', 'settles the action',
         'wished or tried', 'if, might, probably', 'because, after, without', 'what "not" reaches',
         'nobody, never, not true', 'plain')


# Frozen at commit 0f57ce53c. "record" may add pins, but not change these.
FROZEN = {'claims.pl': '', 'claim_words.pl': '', 'read.py': '', 'test/pairs.jsonl': '',
          'test/readings.tsv': '', 'arms.py': '../role_voice_scoring',
          'parse_roles.py': '../sentence_structure_test'}
OTHER = {'score_test.py': '', 'test/gemini.tsv': '', 'test/RULES.md': '',
         'test/for_gemini.txt': '', 'score.py': '../role_voice_scoring',
         'report.py': '../role_voice_scoring'}


def inputs(mnli):
    import en_core_web_sm
    out = {f: first.sha(os.path.join(read.HERE, folder, f)) for f, folder in
           (FROZEN | OTHER).items()}
    out |= {f'MNLI/{f}': first.sha(os.path.join(mnli, f))
            for f in ('config.json', 'model.safetensors', 'vocab.json', 'merges.txt')}
    out['en_core_web_sm files'] = first.folder_sha(os.path.dirname(en_core_web_sm.__file__))
    out['swipl'] = subprocess.run(['swipl', '--version'], capture_output=True, text=True,
                                  check=True).stdout.strip()
    return out | {p: first.importlib.metadata.version(p) for p in
                  ('spacy', 'en_core_web_sm', 'numpy', 'tokenizers', 'torch', 'transformers',
                   'safetensors')}


def table(name, columns):
    with open(os.path.join(TEST, name)) as f:
        rows = [line.rstrip('\n').split('\t') for line in f]
    assert rows[0] == ['id'] + columns and all(len(r) == len(rows[0]) for r in rows)
    out = {r[0]: [tuple(x.split('/')) for x in r[1:]] for r in rows[1:]}
    assert len(out) == len(rows) - 1
    assert all(len(x) == 2 and set(x) <= set(ANSWERS) for r in out.values() for x in r)
    return out


def load():
    """Every direction, with the writer's answer and Gemini's."""
    with open(os.path.join(TEST, 'pairs.jsonl')) as f:
        pairs = [json.loads(line) for line in f]
    ids = {p['id'] for p in pairs}
    families = {(p['family'], p['kind']) for p in pairs}
    assert ids == {f'f{f:02}_{n}' for f in range(1, 45) for n in range(1, 5)} and len(pairs) == 176
    assert all(p['id'].startswith(p['family'] + '_') for p in pairs) and len(families) == 44
    assert collections.Counter(k for _, k in families) == dict.fromkeys(range(1, 12), 4)
    claude = table('readings.tsv', ['writer', 'reader_a', 'reader_b'])
    gemini = table('gemini.tsv', ['gemini'])
    assert claude.keys() == gemini.keys() == ids
    assert all(claude[p['id']] == [(p['forward'], p['backward'])] * 3 for p in pairs)
    rows = []
    for p in pairs:
        (there, back), = gemini[p['id']]
        for way, a, b, gold, other in (('forward', p['a'], p['b'], p['forward'], there),
                                       ('backward', p['b'], p['a'], p['backward'], back)):
            rows.append({'id': p['id'], 'family': p['family'], 'kind': KINDS[p['kind'] - 1],
                         'way': way, 'a': a, 'b': b, 'gold': gold, 'gemini': other})
    assert collections.Counter(r['gold'] for r in rows) == {
        'yes': 95, 'no': 92, 'open': 146, 'depends': 19}
    return rows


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
    return [{k: r[k] for k in ('id', 'family', 'kind', 'way', 'gold', 'gemini')}
            | {arm: said[arm][i] for arm in ARMS} for i, r in enumerate(rows)]


def right(part, arm, label='gold'):
    return sum(r[arm] == r[label] for r in part)


def gain(rows, arm, base, label='gold', by_kind=False):
    """How many more directions arm gets right, with a 95% range over families."""
    by_family, kind = collections.Counter(), {}
    for r in rows:
        by_family[r['family']] += (r[arm] == r[label]) - (r[base] == r[label])
        kind[r['family']] = r['kind'] if by_kind else ''
    groups = [[by_family[f] for f in sorted(kind) if kind[f] == k] for k in sorted(set(kind.values()))]
    draw = random.Random(0)
    sums = sorted(sum(sum(draw.choices(g, k=len(g))) for g in groups) for _ in range(10000))
    return sum(by_family.values()), sums[249], sums[9749]


def report(rows):
    single = [r for r in rows if r['gold'] != 'depends']
    unsure = [r for r in rows if r['gold'] == 'depends']
    lines = []

    def show(title, parts, count=right):
        lines.append(f'{title:<36}' + ''.join(f'{a:>15}' for a in ARMS))
        for label, part in parts:
            lines.append(f'  {label + f" ({len(part)})":<34}'
                         + ''.join(f'{count(part, a):>15}' for a in ARMS))
        lines.append('')

    show('Directions right', [('one answer', single), ('"depends"', unsure)])
    show('Right, by answer', [(a, [r for r in single if r['gold'] == a]) for a in ANSWERS[:3]])
    show('Right, by kind', [(k, [r for r in single if r['kind'] == k]) for k in KINDS])
    for said in ('yes', 'no'):
        show(f'Said {said}, wrongly', [(f'not {said}', [r for r in single if r['gold'] != said])],
             lambda part, arm, said=said: sum(r[arm] == said for r in part))
    for said in ('open', 'depends'):
        show(f'Said {said}', [('one answer', single)],
             lambda part, arm, said=said: sum(r[arm] == said for r in part))

    versus = (('claims', 'events'), ('claims', 'roles'), ('events', 'roles'),
              ('claims', 'trained model'))
    lines.append('Fixed and broken, and the gain with a 95% range drawing families; in brackets, '
                 'drawing them within each kind')
    for arm, base in versus:
        fixed = sum(r[arm] == r['gold'] != r[base] for r in single)
        broken = sum(r[base] == r['gold'] != r[arm] for r in single)
        total, low, high = gain(single, arm, base)
        _, low_k, high_k = gain(single, arm, base, by_kind=True)
        lines.append(f'  {arm} against {base:<14}{fixed:>4} fixed {broken:>3} broken'
                     f'{total:>5}  {low} to {high}  ({low_k} to {high_k})')

    # The writer's answers decide. These two only show whether Gemini's would change that.
    agreed = [r for r in single if r['gemini'] == r['gold']]
    theirs = [r for r in rows if r['gemini'] != 'depends']
    lines += ['', f'Gemini gives the same answer on {right(rows, "gemini")} of {len(rows)} directions']
    for label, part, key in (('without the ones it disputes', agreed, 'gold'),
                             ("with Gemini's answers instead", theirs, 'gemini')):
        counts = ', '.join(f'{a} {right(part, a, key)}' for a in ARMS)
        total, low, high = gain(part, 'claims', 'events', key)
        lines.append(f'  {label} ({len(part)}): {counts}; '
                     f'claims against events {total}, {low} to {high}')

    plain = [r for r in single if r['kind'] == 'plain']
    wrong = {arm: sum(r[arm] in ('yes', 'no') and r[arm] != r['gold'] for r in single)
             for arm in ('roles', 'claims')}
    checks = {'better than events, whole range above 0': gain(single, 'claims', 'events')[1] > 0,
              'fewer wrong yes or no than roles': wrong['claims'] < wrong['roles'],
              'at most 2 behind events on the plain pairs':
              right(plain, 'claims') >= right(plain, 'events') - 2}
    lines += [''] + [f'{"pass" if ok else "fail"}: {name}' for name, ok in checks.items()]
    return '\n'.join(lines) + '\n'


def main(mode, mnli):
    path = os.path.join(TEST, 'inputs.json')
    rows, found = load(), inputs(mnli)
    with open(path) as f:
        expected = json.load(f)
    if mode == 'record':
        assert not os.path.exists(RUN), 'already scored'
        moved = [k for k in FROZEN if found[k] != expected[k]]
        assert not moved, f'frozen, but changed: {moved}'
        with open(path, 'w') as f:
            f.write(json.dumps(found, indent=1) + '\n')
        expected = found
    changed = sorted(k for k in found.keys() | expected.keys() if found.get(k) != expected.get(k))
    print('changed since the inputs were recorded:', ', '.join(changed) or 'nothing')
    if mode == 'run':
        if changed:
            sys.exit('not run')
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=read.HERE, check=True,
                                capture_output=True, text=True).stdout.strip()
        os.mkdir(RUN)  # stops here if it was run before
    if mode not in ('run', 'repeat'):
        return
    rows = answers(rows, mnli)
    out = {'answers.jsonl': ''.join(json.dumps(r) + '\n' for r in rows), 'result.txt': report(rows)}
    digests = {name: hashlib.sha256(body.encode()).hexdigest() for name, body in out.items()}
    if mode == 'repeat':
        with open(os.path.join(RUN, 'receipt.json')) as f:
            receipt = json.load(f)
        differ = [n for n in out if not digests[n] == receipt[n] == first.sha(os.path.join(RUN, n))]
        sys.exit(f'not the same as the run: {differ}' if differ else 0)
    receipt = {'commit': commit, 'inputs.json': first.sha(path), **digests,
               'finished': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')}
    for name, body in (out | {'receipt.json': json.dumps(receipt, indent=1) + '\n'}).items():
        with open(os.path.join(RUN, name), 'x') as f:
            f.write(body)
    print(out['result.txt'])


if __name__ == '__main__':
    main(*sys.argv[1:])

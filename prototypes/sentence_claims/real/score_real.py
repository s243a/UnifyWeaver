# SPDX-License-Identifier: MIT OR Apache-2.0
"""Score the frozen claims step on real sentences, once. The plan is PLAN.md.

    python3 score_real.py record MNLI_DIR GUM_DIR   # write inputs.json, before the run
    python3 score_real.py check MNLI_DIR GUM_DIR    # inputs and counts, no answers
    python3 score_real.py run MNLI_DIR GUM_DIR      # write run/, or stop if anything changed
    python3 score_real.py repeat MNLI_DIR GUM_DIR   # do today's rules give the same answers?

The sentences aren't kept here. They are read from GUM_DIR, a clone of the GUM corpus at the
commit named in PLAN.md, and checked against the digests in statements.jsonl.
"""
import collections
import datetime
import glob
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import draw  # noqa: E402  (its reader of GUM's files)
import read  # noqa: E402
import score_test  # noqa: E402  (the scoring of the made-up pairs)

ARMS = score_test.ARMS
RULES = ('claims.pl', 'claim_words.pl', 'read.py', 'arms.py', 'parse_roles.py')
FILES = ('PLAN.md', 'READ.md', 'WRITER.md', 'draw.py', 'drawn.jsonl', 'statements.jsonl', 'answers.tsv',
         'score_real.py')
WANTED = {('ordinary', 'any'): 60} | {
    ('scope', k): 20 for k in ('clause', 'infinitive', 'not', 'if or might')}


def inputs(mnli):
    """The same rules, model and versions as the first test, and this test's own files."""
    now = score_test.inputs(mnli)
    with open(os.path.join(HERE, '..', 'test', 'inputs.json')) as f:
        then = json.load(f)
    same = [k for k in then if k in RULES or k.startswith('MNLI/')
            or not k.endswith(('.py', '.tsv', '.txt', '.md', '.jsonl'))]
    moved = [k for k in same if now[k] != then[k]]
    if moved or not set(RULES) <= set(same):
        sys.exit(f'not what the first test used: {moved}')
    return {k: now[k] for k in same} | {
        f: score_test.first.sha(os.path.join(HERE, f)) for f in FILES}


def sentences(gum, documents):
    return {meta['sent_id']: meta['text'] for doc in documents
            for path in glob.glob(os.path.join(gum, 'dep', f'{doc}.conllu'))
            for meta, _ in draw.sentences(path)}


def load(gum):
    """Every question, with the three readers' answers and the one that counts."""
    with open(os.path.join(HERE, 'statements.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    with open(os.path.join(HERE, 'answers.tsv'), encoding='utf-8') as f:
        head, *lines = [line.rstrip('\n').split('\t') for line in f]
    assert head == ['id', 'reader_a', 'reader_b', 'gemini', 'settled']
    given = {line[0]: dict(zip(head[1:], line[1:], strict=True)) for line in lines}
    assert len(given) == len(lines) and given.keys() == {r['id'] for r in rows}
    assert len({r['id'] for r in rows}) == len(rows) == 420
    drawn = {(r['sent_id'], r['sample'], r['kind']) for r in rows}
    assert collections.Counter((s, k) for _, s, k in drawn) == WANTED
    allowed = set(score_test.ANSWERS)
    text = sentences(gum, {r['doc'] for r in rows})
    for r in rows:
        r |= given[r['id']] | {'sentence': text[r['sent_id']]}
        assert hashlib.sha256(r['sentence'].encode()).hexdigest()[:16] == r['sentence_sha']
        if r['statement'] == '=':  # the writer's statement is the sentence itself
            r['statement'] = r['sentence']
        three = [r[k] for k in ('reader_a', 'reader_b', 'gemini')]
        assert set(three) <= allowed | {'skip'} and r['settled'] in allowed | {'', 'left out', 'skip'}
        r['agreed'] = len(set(three)) == 1
        r['most'] = max(three, key=three.count) if len(set(three)) < 3 else ''
        if three.count('skip') >= 2:
            r['gold'] = 'skip'
        elif r['settled']:
            r['gold'] = r['settled']
        else:
            assert r['agreed'], f'not settled: {r["id"]}'
            r['gold'] = three[0]
    return rows


def answers(rows, mnli):
    import spacy
    nlp = spacy.load('en_core_web_sm')
    asked = [(r['sentence'], r['statement']) for r in rows]
    parsed = {s: read.arms.read(nlp(s)) for pair in asked for s in pair}
    said = {'always open': ['open'] * len(rows),
            'words': [read.arms.by_words(parsed[a], parsed[b]) for a, b in asked],
            'roles': [read.arms.with_roles(parsed[a], parsed[b], parsed[a][2], parsed[b][2])
                      for a, b in asked],
            'events': read.ask(nlp, asked, 'main_flat'),
            'claims': read.ask(nlp, asked),
            'trained model': score_test.first.trained_model(mnli, asked)}
    assert all(len(v) == len(rows) and set(v) <= set(score_test.ANSWERS) for v in said.values())
    keep = ('id', 'doc', 'sample', 'kind', 'type', 'gold', 'agreed', 'most', 'gemini')
    return [{k: r[k] for k in keep} | {arm: said[arm][i] for arm in ARMS}
            for i, r in enumerate(rows)]


def right(part, arm, gold='gold'):
    return sum(r[arm] == r[gold] for r in part)


def firm(part, arm):
    return sum(r[arm] in ('yes', 'no') for r in part)


def found(part, arm, gold='gold'):
    return sum(r[arm] == r[gold] and r[gold] in ('yes', 'no') for r in part)


def wrong(part, arm, gold='gold'):
    return firm(part, arm) - found(part, arm, gold)


def over_documents(part, value, times=10000):
    """95% range of value(sums), drawing whole documents. value takes a Counter of sums."""
    by_doc = collections.defaultdict(collections.Counter)
    for r in part:
        for arm in ('events', 'claims'):
            by_doc[r['doc']].update({
                (arm, 'right'): r[arm] == r['gold'], (arm, 'firm'): firm([r], arm),
                (arm, 'found'): found([r], arm)})
    docs, draw, out = [by_doc[d] for d in sorted(by_doc)], random.Random(0), []
    keys = [(a, k) for a in ('events', 'claims') for k in ('right', 'firm', 'found')]
    table = [[d[k] for k in keys] for d in docs]
    for _ in range(times):
        out.append(value(dict(zip(keys, map(sum, zip(*draw.choices(table, k=len(table))))))))
    out.sort()
    return out[int(times * .025) - 1], out[int(times * .975) - 1]


def fewer_wrong(s):
    return sum(sign * (s[arm, 'firm'] - s[arm, 'found'])
               for arm, sign in (('claims', 1), ('events', -1)))


def precision(s):
    return s['claims', 'found'] / max(1, s['claims', 'firm'])


def recall_ratio(s):
    return s['claims', 'found'] / max(1, s['events', 'found'])


def share(a, b):
    return f'{a}/{b} {100 * a / b:.0f}%' if b else '0/0'


def report(rows):
    counted = [r for r in rows if r['gold'] in ('yes', 'no', 'open')]
    samples = {s: [r for r in counted if r['sample'] == s] for s in ('scope', 'ordinary')}
    lines = [', '.join(f'{s}: {len({r["doc"] for r in p})} documents' for s, p in samples.items()),
             f'{len(rows)} questions, {len(counted)} with one answer; not counted: ' + ', '.join(
        f'{a} {sum(r["gold"] == a for r in rows)}' for a in ('depends', 'left out', 'skip'))]

    def show(title, parts, count):
        lines.extend(['', f'{title:<30}' + ''.join(f'{a:>15}' for a in ARMS)])
        for label, part in parts:
            lines.append(f'  {label:<28}' + ''.join(f'{count(part, a)!s:>15}' for a in ARMS))

    named = [(f'{s} ({len(p)})', p) for s, p in samples.items()]
    show('Right', named, right)
    for gold in ('yes', 'no', 'open'):
        show(f'Right, where it is {gold}', [
            (f'{s} ({sum(r["gold"] == gold for r in p)})', [r for r in p if r['gold'] == gold])
            for s, p in samples.items()], right)
    show('Says yes or no, wrongly', named, wrong)
    show('Of its yes and no, right', named, lambda p, a: share(found(p, a), firm(p, a)))
    show('Of all yes and no, found', named, lambda p, a: share(
        found(p, a), sum(r['gold'] != 'open' for r in p)))
    show('Answers yes or no at all', named, lambda p, a: share(firm(p, a), len(p)))
    for key in ('kind', 'type'):
        show(f'Right, by {key}', [
            (f'{v} ({len(p)})', p) for v in sorted({r[key] for r in counted})
            for p in [[r for r in counted if r[key] == v]]], right)
        show(f'Wrong yes or no, by {key}', [
            (f'{v} ({len(p)})', p) for v in sorted({r[key] for r in counted})
            for p in [[r for r in counted if r[key] == v]]], wrong)
    unsure = [r for r in rows if r['gold'] == 'depends']
    show('Says depends', [(f'it is ({len(unsure)})', unsure), (f"it isn't ({len(counted)})", counted)],
         lambda p, a: sum(r[a] == 'depends' for r in p))

    lines += ['', 'Claims against events']
    for s, p in samples.items():
        fixed = sum(r['claims'] == r['gold'] != r['events'] for r in p)
        broken = sum(r['events'] == r['gold'] != r['claims'] for r in p)
        lo, hi = over_documents(p, lambda t: t['claims', 'right'] - t['events', 'right'])
        lines.append(f'  {s}: {fixed} fixed, {broken} broken, {fixed - broken:+} right ({lo} to {hi})')

    lines += ['', 'With other answers: right claims/events, wrong yes or no claims/events']
    patched = [r | {'gold': r['most'] if r['gold'] == 'left out' else r['gold']} for r in rows]
    for sample in samples:
        for label, part, gold in (
                ('only where all three readers agree', [r for r in counted if r['agreed']], 'gold'),
                ('two of three where left out', patched, 'gold'),
                ("Gemini's answers alone", rows, 'gemini')):
            part = [r for r in part if r['sample'] == sample and r[gold] in ('yes', 'no', 'open')]
            lines.append(f'  {sample}, {label} ({len(part)}): ' + ', '.join(
                f'{f(part, "claims", gold)}/{f(part, "events", gold)}' for f in (right, wrong)))

    scope = samples['scope']
    lo, hi = over_documents(scope, lambda t: 100 * fewer_wrong(t) / len(scope))
    marks = [(hi < 0, (f'safer: {wrong(scope, "claims")} wrong yes or no against '
                      f'{wrong(scope, "events")} on scope, difference per 100 {lo:.1f} to {hi:.1f}'))]
    for s, p in samples.items():
        c, e, f = found(p, 'claims'), found(p, 'events'), firm(p, 'claims')
        (p_lo, p_hi), (r_lo, r_hi) = over_documents(p, precision), over_documents(p, recall_ratio)
        marks += [(f and c >= .9 * f, f'reliable, {s}: right {share(c, f)} ({p_lo:.0%} to {p_hi:.0%})'),
                  (f and c >= .9 * e, (f'not just silent, {s}: finds {c} against {e}, '
                                      f'{c / max(1, e):.0%} ({r_lo:.0%} to {r_hi:.0%})'))]
    lines += [''] + [f'{"pass" if ok else "fail"}: {what}' for ok, what in marks]
    return '\n'.join(lines) + '\n'


def main(mode, mnli, gum):
    path, run = os.path.join(HERE, 'inputs.json'), os.path.join(HERE, 'run')
    rows, now = load(gum), inputs(mnli)
    print(collections.Counter((r['sample'], r['gold']) for r in rows))
    if mode == 'record':
        assert not os.path.exists(run), 'already scored'
        with open(path, 'w') as f:
            f.write(json.dumps(now, indent=1) + '\n')
    with open(path) as f:
        expected = json.load(f)
    changed = sorted(k for k in now.keys() | expected.keys() if now.get(k) != expected.get(k))
    print('changed since the inputs were recorded:', ', '.join(changed) or 'nothing')
    if mode == 'run':
        if changed:
            sys.exit('not run')
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, check=True,
                                capture_output=True, text=True).stdout.strip()
        os.mkdir(run)  # stops here if it was run before
    if mode not in ('run', 'repeat'):
        return
    rows = answers(rows, mnli)
    out = {'answers.jsonl': ''.join(json.dumps(r) + '\n' for r in rows), 'result.txt': report(rows)}
    if mode == 'run':
        for name, body in out.items():
            with open(os.path.join(run, name), 'w') as f:
                f.write(body)
        receipt = {'commit': commit, 'at': datetime.datetime.now(datetime.UTC).isoformat()} | {
            name: hashlib.sha256(body.encode()).hexdigest() for name, body in out.items()}
        with open(os.path.join(run, 'receipt.json'), 'w') as f:
            f.write(json.dumps(receipt, indent=1) + '\n')
        print(out['result.txt'])
        return
    with open(os.path.join(run, 'receipt.json')) as f:
        receipt = json.load(f)
    differ = []
    for name, body in out.items():
        with open(os.path.join(run, name)) as f:
            if f.read() != body or hashlib.sha256(body.encode()).hexdigest() != receipt[name]:
                differ.append(name)
    if differ:
        sys.exit(f'not the same: {differ}')
    print('the same answers and report as the run')


if __name__ == '__main__':
    main(*sys.argv[1:])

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
FILES = ('PLAN.md', 'READ.md', 'WRITER.md', 'draw.py', 'drawn.jsonl', 'rejected.tsv',
         'statements.jsonl', 'answers.tsv', 'score_real.py', '../score_test.py',
         '../../role_voice_scoring/score.py', '../../role_voice_scoring/report.py')
GUM = '1d999e5a0327ecb83015007774f6a9be23ecbc41'
CONTROLS = 7  # agreed ones that John answered, of 10 in his list
JOHN = ('john', 'john_context', 'john_first')
READERS = ('reader_a', 'reader_b', 'gemini')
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
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=gum, check=True,
                            capture_output=True, text=True).stdout.strip()
    assert commit == GUM, f'GUM is at {commit}, not {GUM}'
    return {meta['sent_id']: meta['text'] for doc in documents
            for path in glob.glob(os.path.join(gum, 'dep', f'{doc}.conllu'))
            for meta, _ in draw.sentences(path)}


def lines_of(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return [line.rstrip('\n') for line in f]


def check_draw(rows):
    """The statements are about the sentences that the draw says, and of the types it says."""
    drawn = [json.loads(line) for line in lines_of('drawn.jsonl')]
    rejected = {line.split('\t')[0] for line in lines_of('rejected.tsv')}
    assert len({d['sent_id'] for d in drawn}) == len(drawn) and all(
        d['wanted'] == WANTED[d['sample'], d['kind']] for d in drawn)
    used = {}
    for (sample, kind), n in WANTED.items():
        usable = sorted((d for d in drawn if (d['sample'], d['kind']) == (sample, kind)
                         and d['sent_id'] not in rejected), key=lambda d: d['rank'])
        used |= {d['sent_id']: d for d in usable[:n]}
        assert rejected.isdisjoint(d['sent_id'] for d in usable[:n])
    assert rejected <= {d['sent_id'] for d in drawn} and len(used) == sum(WANTED.values())
    per_doc = collections.Counter((d['sample'], d['doc']) for d in used.values())
    assert all(n <= draw.A_DOCUMENT[sample] for (sample, _), n in per_doc.items())
    types = collections.defaultdict(list)
    for r in rows:
        d = used[r['sent_id']]
        assert all(r[k] == d[k] for k in ('sample', 'kind', 'doc', 'url', 'sentence_sha'))
        types[r['sent_id']].append(r['type'])
    assert types.keys() == used.keys() and all(
        sorted(t) == sorted(['plain', 'denied', used[i]['third']]) for i, t in types.items())


def load(gum):
    """Every question, with the three readers' answers and the one that counts."""
    rows = [json.loads(line) for line in lines_of('statements.jsonl')]
    head, *lines = [line.split('\t') for line in lines_of('answers.tsv')]
    assert head == ['id', *READERS, *JOHN]
    given = {line[0]: dict(zip(head[1:], line[1:], strict=True)) for line in lines}
    assert len(given) == len(lines) and given.keys() == {r['id'] for r in rows}
    assert len({r['id'] for r in rows}) == len(rows) == 420
    check_draw(rows)
    allowed = {*score_test.ANSWERS, 'skip'}
    text = sentences(gum, {r['doc'] for r in rows})
    for r in rows:
        r |= given[r['id']] | {'sentence': text[r['sent_id']]}
        assert hashlib.sha256(r['sentence'].encode()).hexdigest()[:16] == r['sentence_sha']
        r['identical'] = r['statement'] == '='  # the sentence itself, but for case or marks
        if r['identical']:
            r['statement'] = r['sentence']
            for old, new in r.get('changes', []):
                r['statement'] = r['statement'].replace(old, new)
        three = [r[k] for k in READERS]
        assert set(three) <= allowed and r['john'] in allowed | {'', 'left out'}
        his = [r[k] for k in JOHN]
        assert his in (['', '', ''], ['left out', '', '']) or set(his) <= allowed
        r['agreed'] = len(set(three)) == 1
        r['most'] = max(three, key=three.count) if len(set(three)) < 3 else ''
        if r['agreed'] or r['most'] == 'skip':  # John's answer to an agreed one is only a check
            r['gold'] = r['most']
        else:
            assert r['john'], f'not settled: {r["id"]}'
            r['gold'] = r['john']
        settled = r['gold'] == r['john'] and not r['agreed'] and r['john_context']
        r['context'] = r['john_context'] if settled else r['gold']
        r['first'] = r['john_first'] if settled else r['gold']
    assert sum(r['agreed'] and r['john'] != '' for r in rows) == CONTROLS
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
    keep = ('id', 'doc', 'sample', 'kind', 'type', 'identical', 'gold', 'agreed', 'most', 'gemini',
            'john', 'context', 'first')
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
    """95% range of value(sums), drawing whole documents, or None if a draw leaves it undefined."""
    by_doc = collections.defaultdict(collections.Counter)
    for r in part:
        by_doc[r['doc']]['questions'] += 1
        for arm in ('events', 'claims'):
            by_doc[r['doc']].update({
                (arm, 'right'): r[arm] == r['gold'], (arm, 'firm'): firm([r], arm),
                (arm, 'found'): found([r], arm)})
    keys = ['questions'] + [(a, k) for a in ('events', 'claims')
                            for k in ('right', 'firm', 'found')]
    table = [[by_doc[d][k] for k in keys] for d in sorted(by_doc)]
    draws, out = random.Random(0), []
    for _ in range(times if table else 0):
        out.append(value(dict(zip(keys, map(sum, zip(*draws.choices(table, k=len(table))))))))
    if not out or None in out:
        return None
    out.sort()
    return out[int(times * .025) - 1], out[int(times * .975) - 1]


def fewer_wrong(s):
    """Wrong yes or no answers of claims less those of events, per 100 questions."""
    more = sum(sign * (s[arm, 'firm'] - s[arm, 'found'])
               for arm, sign in (('claims', 1), ('events', -1)))
    return 100 * more / s['questions'] if s['questions'] else None


def precision(s):
    return s['claims', 'found'] / s['claims', 'firm'] if s['claims', 'firm'] else None


def coverage(s):
    return s['claims', 'found'] / s['events', 'found'] if s['events', 'found'] else None


def between(ends, form):
    return 'no range' if ends is None else f'{ends[0]:{form}} to {ends[1]:{form}}'


def verdict(ok, defined):
    return ('pass' if ok else 'fail') if defined else 'inconclusive'


def marks(samples):
    """The three pass marks of PLAN.md."""
    scope, out = samples['scope'], []
    ends = over_documents(scope, fewer_wrong)
    now = fewer_wrong({'questions': len(scope)} | {
        (a, k): f(scope, a) for a in ('claims', 'events')
        for k, f in (('firm', firm), ('found', found))})
    out.append((verdict(ends and ends[1] < 0, ends is not None),
                f'safer, scope: {wrong(scope, "claims")} wrong yes or no against '
                f'{wrong(scope, "events")} in {len(scope)}, '
                + ('' if now is None else f'{now:+.1f} per 100 ') + f'({between(ends, "+.1f")})'))
    for s, p in samples.items():
        c, e, f = found(p, 'claims'), found(p, 'events'), firm(p, 'claims')
        ends = over_documents(p, precision)
        out.append((verdict(f and c >= .9 * f, p and (ends or not f)),  # no yes or no is a fail
                    f'reliable, {s}: right {share(c, f)} ({between(ends, ".0%")})'))
        ends = over_documents(p, coverage)
        out.append((verdict(c >= .9 * e, e and ends),
                    f'not just silent, {s}: finds {share(c, e)} as many ({between(ends, ".0%")})'))
    return out


def share(a, b):
    return f'{a}/{b} {100 * a / b:.0f}%' if b else '0/0'


def other_answers(rows):
    """The questions that count, under each other way of settling the answers."""
    def using(key):
        return [r | {'gold': r[key]} for r in rows]
    ways = {
        'Only where all three readers agree': [r for r in rows if r['agreed']],
        'Two of three where left out': [
            r | {'gold': r['most'] if r['gold'] == 'left out' else r['gold']} for r in rows],
        "Gemini's answers alone": using('gemini'),
        "John's context answers": using('context'),
        "John's first answers": using('first'),
        'Without statements identical to their sentence': [r for r in rows if not r['identical']]}
    return {k: [r for r in v if r['gold'] in ('yes', 'no', 'open')] for k, v in ways.items()}


def report(rows):
    counted = [r for r in rows if r['gold'] in ('yes', 'no', 'open')]
    samples = {s: [r for r in counted if r['sample'] == s] for s in ('scope', 'ordinary')}
    lines = []
    for s, p in samples.items():
        every = [r for r in rows if r['sample'] == s]
        lines.append(f'{s}: {len({r["doc"] for r in p})} documents, {len(every)} questions, '
                     f'{len(p)} counted; ' + ', '.join(
                         f'{a} {sum(r["gold"] == a for r in every)}'
                         for a in ('depends', 'left out', 'skip')))

    def show(title, parts, count):
        lines.extend(['', f'{title:<38}' + ''.join(f'{a:>15}' for a in ARMS)])
        for label, part in parts:
            lines.append(f'  {label:<36}' + ''.join(f'{count(part, a)!s:>15}' for a in ARMS))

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
    for s, sample in samples.items():
        for key in ('kind', 'type'):
            parts = [(f'{v} ({len(p)})', p) for v in sorted({r[key] for r in sample})
                     for p in [[r for r in sample if r[key] == v]]]
            show(f'Right, {s}, by {key}', parts, right)
            show(f'Wrong yes or no, {s}, by {key}', parts, wrong)
    unsure = [r for r in rows if r['gold'] == 'depends']
    show('Says depends', [(f'it is ({len(unsure)})', unsure),
                          (f"it isn't ({len(counted)})", counted)],
         lambda p, a: sum(r[a] == 'depends' for r in p))

    lines += ['', 'Claims against events']
    for s, p in samples.items():
        fixed = sum(r['claims'] == r['gold'] != r['events'] for r in p)
        broken = sum(r['events'] == r['gold'] != r['claims'] for r in p)
        ends = over_documents(p, lambda t: t['claims', 'right'] - t['events', 'right'])
        lines.append(f'  {s}: {fixed} fixed, {broken} broken, {fixed - broken:+} right '
                     f'({between(ends, "")})')

    checks = [r for r in rows if r['agreed'] and r['john']]
    same = sum(r['john'] == r['gold'] for r in checks)
    lines += ['', f'John agrees with the three readers on {same} of the {len(checks)} agreed '
                  'ones he was shown', '']
    lines += [f'{result}: {what}' for result, what in marks(samples)]
    lines += ['', 'The same marks with other answers. None of these decides.']
    for label, others in other_answers(rows).items():
        parts = {s: [r for r in others if r['sample'] == s] for s in samples}
        lines += ['', f'{label}: ' + ', '.join(
            f'{s} {len(p)}, right claims {right(p, "claims")}, events {right(p, "events")}'
            for s, p in parts.items())]
        lines += [f'  {result}: {what}' for result, what in marks(parts)]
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
    if changed and mode != 'check':
        sys.exit('stopped')
    if mode == 'run':
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=HERE, check=True,
                               capture_output=True, text=True).stdout
        if dirty:
            sys.exit(f'not a clean checkout:\n{dirty}')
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

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the related words on new searches. PLAN.md says what is counted.

    ... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    ... python3 result.py packets CAND_DIR OUT_DIR SIZE     # these three are ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py third CAND_DIR ANSWER_DIR OUT_DIR
    ... python3 result.py labels CAND_DIR ANSWER_DIR
    ... python3 result.py score CAND_DIR                    # run/result.txt
    ... python3 result.py again CAND_DIR                    # a repeat

... stands for NAMES=names.json WNDB=wordnet MNLI_DIR=roberta-mnli ENCODER_DIR=minilm QUICK_DIR=minilm-int8.
The locks and the bootstrap are those of ../rule_gates/result.py, which isn't changed.
"""
import collections
import importlib.util
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)
import known  # noqa: E402
import related  # noqa: E402

spec = importlib.util.spec_from_file_location('gate_result', f'{HERE}/../rule_gates/result.py')
older = importlib.util.module_from_spec(spec)
spec.loader.exec_module(older)
import gate  # noqa: E402
import judge  # noqa: E402
import relations  # noqa: E402

relations.PRACTICE, relations.TEST = {}, seek.NEW
WAYS, OTHER, PAIRS, EACH = gate.WAYS, gate.OTHER, 150, 30
MINE = ('PLAN.md', 'seek.py', 'frames.pl', 'frames.py', 'closeness.py', 'related.py', 'related.pl', 'related_gates.pl', 'known.py', 'readings.py', 'controls.py', 'result.py',
        'pairs.json', 'anchors.json', 'counts.json', 'run/practice.json', 'run/practice_closeness.json', 'run/trained.json', 'run/controls.json',
        'run/readings.json', 'run/frames.json', 'run/closeness.json', 'run/model.json')
CODE = tuple(dict.fromkeys(MINE + tuple(n if n.startswith('../') else f'../rule_gates/{n}' for n in older.CODE + ('frozen.json', 'run/votes.json')) + known.SOURCES))
older.HERE, older.CODE = HERE, CODE                                      # its checks and hashes work on this folder
load, once, sha, number, compare, verdict, interval, labelled, unpack = (
    older.load, older.once, older.sha, older.number, older.compare, older.verdict, older.interval, older.labelled, older.unpack)


def good_frame(x):
    return set(x) == {'frame', 'side', 'careful', 'guess', 'word', 'grip', 'exact'} and x['side'] in ('a', 'b') and isinstance(x['exact'], bool) \
        and isinstance(x['frame'], str) and x['careful'] in ('right', 'wrong', 'unknown', 'same', 'unresolved')


def rows(frozen):
    """The frozen sentences with everything that the arms use. Stops unless each stands there exactly once and is well formed."""
    model, reading, found, table = load('run/model.json'), load('run/readings.json'), load('run/frames.json'), load('run/closeness.json')
    action, frames = {p['id']: p['relation'] for p in load('pairs.json')}, {f'{p} {s}': x for p, s, x in found}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    if len(set(keys)) != len(keys) or len(frames) != len(found) or not set(keys) == set(model) == set(frames) == set(frozen['texts']):
        raise SystemExit('the readings, the frames or the scores are not those of the frozen sentences')
    out = []
    for k, r in zip(keys, reading, strict=True):
        if r['relation'] != action[r['pair']] or not all(older.well_read(x) for w in WAYS for x in r[w]) or not all(map(good_frame, frames[k])):
            raise SystemExit(f'{k}: wrong action, or a reading or a frame that is none')
        if set(model[k]) != set(WAYS) or not all(map(number, model[k].values())):
            raise SystemExit(f'{k}: no finite score')
        out.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': frozen['texts'][k][0], 'model': model[k], 'by': r['by'], 'to': r['to'],
                    'related': related.closest(frames[k], table.get(r['relation'], {}))})
    if not all(number(v) for t in table.values() for both in t.values() for v in both):
        raise SystemExit('a closeness that is no number')
    return out


def independent(texts):
    """Stops when an action or a sentence was seen before. Says how often a sentence or an article comes back inside the test."""
    pairs, old = load('pairs.json'), load('run/practice.json')
    actions = {p['relation'] for p in pairs}
    if actions & (set(seek.others()) | {r['relation'] for r in old}):
        raise SystemExit('an action was judged before')
    if {k.split(' ')[1] for k in texts} & ({r['sentence'] for r in old} | seek.judged()):
        raise SystemExit('a sentence was judged before')
    if not len(pairs) == len({p['id'] for p in pairs}) == len({(p['relation'], p['x']) for p in pairs}) == PAIRS or len(texts) != PAIRS * EACH:
        raise SystemExit(f'not {PAIRS} different pairs with {EACH} sentences each')
    action, of = {p['id']: p['relation'] for p in pairs}, {'sentences': collections.defaultdict(set), 'paragraphs': collections.defaultdict(set)}
    for k in texts:
        pair, sentence = k.split(' ')
        of['sentences'][sentence].add(action[pair])
        of['paragraphs'][sentence.split('#')[0]].add(action[pair])
    return f'{len(actions)} actions, ' + ', '.join(f'{len(d)} {n}, {sum(len(v) > 1 for v in d.values())} under more than one action' for n, d in of.items())


def freeze(cand):
    out = older.inputs(cand)
    counts = independent(out['texts'])
    rows(out)
    known.check()
    if load('run/trained.json') != json.loads(json.dumps(related.trained(load('run/practice.json')))):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    once(f'{HERE}/frozen.json', json.dumps(out, indent=0, sort_keys=True))
    print(len(out['texts']), 'sentences frozen.', counts)


def measures(some, arms):
    """{arm: {measure: {(pair, way): value}}} for the searches with a right sentence."""
    groups, out = collections.defaultdict(list), {n: collections.defaultdict(dict) for n in arms}
    for r in some:
        groups[r['pair']].append(r)
    for pair, g in groups.items():
        for w in WAYS:
            if not any(r['counts'][w] for r in g):
                continue
            for name, arm in arms.items():
                made = sorted(g, key=lambda r: (-related.score(arm, r, w), -r['cosine'], r['sentence']))
                right = [r['counts'][w] for r in made]
                out[name]['average precision'][pair, w] = gate.average_precision(right)
                out[name]['first is right'][pair, w] = float(right[0])
                out[name]['reversed in top 5'][pair, w] = float(sum(r['counts'][OTHER[w]] and not r['counts'][w] for r in made[:5]))
    return out


def new_lines(some, foresee, action):
    """The second planned question: of the readings that only a related word gives, does its gate foresee which are right?"""
    settled = [(r, w, r['label'][w] == 'yes') for r in some for w in WAYS if r['label'][w] != 'unsure']
    new = [(r, w, y) for r, w, y in settled if related.new_reading(r, w)]
    right = sum(y for *_, y in new)
    out = [f"The searched word: {sum(y for r, w, y in settled if r[w])} right and {sum(not y for r, w, y in settled if r[w])} wrong readings. "
           f"{sum(y for r, w, y in settled if not r[w])} right directions not read",
           f"Related words: {right} newly right, {len(new) - right} newly wrong, {len({r['relation'] for r, *_ in new})} actions. "
           f"{sum(y for r, w, y in settled if not r[w] and not related.new_reading(r, w))} right directions still not read, which is no error"]
    if not new:
        return out + ['SECOND: inconclusive: no reading']
    out += ['   closeness ' + ', '.join(f'{a} to {b}: {sum(y for y in q)} right of {len(q)}' for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 9))
                                      for q in [[y for r, w, y in new if a < related.new_reading(r, w)[0] <= b]])]
    lost = {n: {(r['pair'], r['sentence'], w): related.loss(f, r, w, y) for r, w, y in new} for n, f in foresee.items()}
    for n, d in lost.items():
        sure = [y for r, w, y in new if related.odds(foresee[n], r, w) > 0]
        out.append(f'   {n:28}log loss {statistics.mean(d.values()):.3f}, says yes to {len(sure)}, {sum(sure)} of them right')
    few = min(right, len(new) - right) < older.LEAST_EACH or len({r['relation'] for r, *_ in new}) < older.LEAST_ACTIONS
    for a, b, tag in (('model and related', 'model', 'SECOND'), ('model, cosine and related', 'model, cosine', 'also'), ('related', 'one rate for all', 'also')):
        gains = {k: v - lost[a][k] for k, v in lost[b].items()}
        if len({action[p] for p, *_ in gains}) < 2:
            out.append(f'{tag}: inconclusive: too few actions')
            continue
        low, high = interval(gains, action)
        says = 'inconclusive: too few' if few else 'the gates help' if low > 0 else 'the gates harm' if high < 0 else 'inconclusive'
        out.append(f"{tag}: {a} over {b}, log loss lower by {statistics.mean(gains.values()):+.3f} ({low:+.3f} to {high:+.3f})" + (f' -> {says}' if tag == 'SECOND' else ''))
    return out


def report(some, votes, trained, action, name):
    arms = {n: (a['gates'], a['slopes'], a['weights']) for n, a in trained['arms'].items()}
    settled = judge.settled(*votes)
    base = labelled(some, settled)
    m = measures(base, arms)
    have = set(m['model']['average precision'])
    if not have:
        return '\n'.join(['no search has a right sentence', 'PRIMARY: inconclusive: too few searches or actions'] + new_lines(base, trained['errors'], action))
    turned = {(p, w) for p, w in have if any(r['pair'] == p and r['counts'][OTHER[w]] and not r['counts'][w] for r in base)}
    out = [f"{2 * len({r['pair'] for r in some})} searches, {len(have)} with a right sentence, {len(turned)} of them with a reversed one too; "
           f"{len({action[p] for p, _ in have})} actions, {len({name[p] for p, _ in have})} names",
           f"{'':10}" + ''.join(f'{n:>20}' for n in ('average precision', 'first is right', 'reversed in top 5'))]
    out += [f'{n:10}' + ''.join(f'{statistics.mean(d.values()):>20.3f}' for d in v.values()) for n, v in m.items()]
    for tag, a, b in (('PRIMARY', 'related', 'gate'), ('THIRD', 'related', 'model')):
        got, line = compare(m, a, b, action)
        out += [f'{tag}: {line} -> {verdict(got)}', '   drawn by name: ' + compare(m, a, b, name)[1]]
    out += ['also: ' + compare(m, 'gate', 'model', action)[1], 'also, with a reversed sentence in the list: ' + compare(m, 'related', 'gate', action, turned)[1]]
    for who, v, unsure in (('unsure counted as right', settled, 'yes'), ('reader A alone', votes[0], 'no'), ('reader B alone', votes[1], 'no')):
        got, line = compare(measures(labelled(some, v, unsure), arms), 'related', 'gate', action)
        out += [f'   {who}: {line} -> {verdict(got)}']
    return '\n'.join(out + [''] + new_lines(base, trained['errors'], action))


# score, again, packets, third and labels are the older ones, with these rows, this report and this folder.
older.rows, older.report = rows, report

if __name__ == '__main__':
    {'freeze': freeze, 'score': older.score, 'again': older.again, **{w: older.reading(w) for w in ('packets', 'third', 'labels')}}[sys.argv[1]](*sys.argv[2:])

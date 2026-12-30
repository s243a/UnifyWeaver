#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the added frames on new searches. PLAN.md says what is counted.

    ... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    ... python3 result.py packets CAND_DIR OUT_DIR SIZE     # these three are ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py third CAND_DIR ANSWER_DIR OUT_DIR
    ... python3 result.py labels CAND_DIR ANSWER_DIR
    ... python3 result.py score CAND_DIR                    # run/result.txt
    ... python3 result.py again CAND_DIR                    # a repeat

... stands for NAMES=names.json WNDB=wordnet MNLI_DIR=roberta-mnli ENCODER_DIR=minilm QUICK_DIR=minilm-int8.
The locks, the pins and the measures are those of ../fuller_frames/result.py, which isn't changed.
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
import arms  # noqa: E402
import closer  # noqa: E402
import used  # noqa: E402

spec = importlib.util.spec_from_file_location('fuller_result', f'{HERE}/../fuller_frames/result.py')
last = importlib.util.module_from_spec(spec)                             # it finds this folder's seek, and so these actions
spec.loader.exec_module(last)
older, judge, system, WAYS, RULES = last.older, last.judge, arms.system, last.WAYS, closer.RULES
SAME = .002                                                              # two runs of the model can round differently
OFF = {'most': None}                                                     # by how much they did, at most
MINE = ('PLAN.md', 'seek.py', 'more.pl', 'more.py', 'closer.py', 'arms.py', 'used.py', 'readings.py', 'controls.py', 'result.py', 'pairs.json', 'anchors.json', 'counts.json', 'families.json',
        'run/practice.json', 'run/practice_added.json', 'run/trained.json', 'run/controls.json', 'run/seen_texts.json', 'run/readings.json', 'run/frames.json', 'run/bare.json',
        'run/own.json', 'run/model.json', 'run/scored.json', 'run/old_frames.json', 'run/old_bare.json', 'run/old_own.json')
BEFORE = tuple(n if n.startswith('../') else f'../fuller_frames/{n}' for n in last.CODE + ('frozen.json', 'run/votes.json'))
CODE = tuple(dict.fromkeys(MINE + BEFORE + used.SOURCES))
for each in (last, older):
    each.HERE, each.CODE = HERE, CODE                                    # their checks and hashes work on this folder
last.PAIRS, last.ACTIONS = 225, 55
load, once, number, compare, verdict, interval, labelled = last.load, last.once, last.number, last.compare, last.verdict, last.interval, last.labelled


def as_before(frames, bare, own, action):
    """Stops unless ../fuller_frames, run by its own scripts and scored anew, reads and scores the same in every sentence, also where it reads nothing."""
    was, a, b = (load(f'run/{n}.json') for n in ('old_frames', 'old_bare', 'old_own'))
    old, most = {f'{p} {s}': x for p, s, x in was}, 0.
    if len(old) != len(was) or set(old) != set(frames):
        raise SystemExit('the older frames are not those of these sentences')
    last.whole(was, a, b, action)
    for k, some in frames.items():
        if sorted(map(str, old[k])) != sorted(str(f[:4]) for f in some if f[4] is None):
            raise SystemExit(f'{k}: not the frames that ../fuller_frames finds')
        act = action[k.split(' ')[0]]
        now, then = closer.closest(some, bare.get(act, {}), own.get(act, {})), closer.meaning.closest(old[k], a.get(act, {}), b.get(act, {}))
        for kind in ('bare', 'fuller'):
            if set(now[kind]) != set(then[kind]) or any(now[kind][w][1] != then[kind][w][1] or abs(now[kind][w][0] - then[kind][w][0]) > SAME for w in now[kind]):
                raise SystemExit(f'{k}: not the closeness of ../fuller_frames')
            most = max([most, *(abs(now[kind][w][0] - then[kind][w][0]) for w in now[kind])])
    return most


def rows(frozen):
    """The frozen sentences with everything that the arms use. Stops unless each stands there exactly once and is well formed."""
    model, reading, found, bare, own = (load(f'run/{n}.json') for n in ('model', 'readings', 'frames', 'bare', 'own'))
    action, frames = {p['id']: p['relation'] for p in load('pairs.json')}, {f'{p} {s}': x for p, s, x in found}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    if len(set(keys)) != len(keys) or len(frames) != len(found) or not set(keys) == set(model) == set(frames) == set(frozen['texts']):
        raise SystemExit('the readings, the frames or the scores are not those of the frozen sentences')
    closer.well_formed(found, bare, own, action, (None, *RULES))
    OFF['most'] = as_before(frames, bare, own, action)
    out = []
    for k, r in zip(keys, reading, strict=True):
        if r['relation'] != action[r['pair']] or not all(older.well_read(x) for w in WAYS for x in r[w]):
            raise SystemExit(f'{k}: wrong action, or a reading that is none')
        if set(model[k]) != set(WAYS) or not all(map(number, model[k].values())):
            raise SystemExit(f'{k}: no finite score')
        a, b = bare.get(r['relation'], {}), own.get(r['relation'], {})
        out.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': frozen['texts'][k][0], 'model': model[k], 'by': r['by'], 'to': r['to'],
                    **closer.closest(frames[k], a, b), 'rules': {n: closer.closest([f for f in frames[k] if f[4] == n], a, b)['more'] for n in RULES}})
    return out


def freeze(cand):
    out = last.inputs(cand)
    counts = last.independent(out['texts'], out['seen'])
    rows(out)
    used.check()
    if load('run/trained.json') != json.loads(json.dumps(arms.trained(load('run/practice.json')))):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    once(f'{HERE}/frozen.json', json.dumps(out, indent=0, sort_keys=True))
    print(len(out['texts']), 'sentences frozen.', counts, '. The older arm differs from its own scripts by at most', OFF['most'])


def foreseen(new, foresee, action, a='more', b='fuller'):
    line, says = last.foreseen(new, foresee, action, a, b)
    return line, says.replace('fuller frames', 'the added frames')


def of_rules(some, names):
    """The rows as if only these kinds of added frames were there, beside the older ones."""
    out = []
    for r in some:
        more = r['fuller']
        for n in names:
            more = closer.better(more, r['rules'][n])
        out.append({**r, 'more': more})
    return out


def conflicts(base):
    """Where an added frame reads one way and something else reads the other way. Such a sentence gives evidence for both, and both can't be independent."""
    new = [(r, w) for r in base for w in WAYS if not r[w] and w in r['more'] and r['more'][w] != r['fuller'].get(w)]
    out = [f'   {len(new)} directions get their evidence from an added frame. The other direction of the same sentence is read']
    for says, there in (('by the searched word', lambda r, v: bool(r[v])), ('by a fuller frame', lambda r, v: not r[v] and v in r['fuller']), ('by an added frame too', lambda r, v: not r[v] and v not in r['fuller'] and v in r['more'])):
        some = [(r['label'][w], r['label'][last.OTHER[w]]) for r, w in new if there(r, last.OTHER[w])]
        out.append(f"      {says}: {len(some)}; right is only the added {sum(x == ('yes', 'no') for x in some)}, only the other {sum(x == ('no', 'yes') for x in some)}, both {sum(x == ('yes', 'yes') for x in some)}, "
                   f"neither {sum(x == ('no', 'no') for x in some)}, and {sum('unsure' in x for x in some)} unsure")
    return out


def reading_lines(some, votes, foresee, action, name, family):
    """The first planned question: do the added frames make Prolog's evidence tell better which directions are right?"""
    base = labelled(some, judge.settled(*votes))
    settled, new = [(r, w, r['label'][w] == 'yes') for r in base for w in WAYS if r['label'][w] != 'unsure'], last.asked(base)
    out = [f"The searched word: {sum(y for r, w, y in settled if r[w])} right and {sum(not y for r, w, y in settled if r[w])} wrong readings. "
           f"{sum(y for *_, y in new)} right directions of {len(new)} not read by it, of {len({r['relation'] for r, _, y in new if y})} actions, "
           f"{len({family[r['pair']] for r, _, y in new if y})} families and {len({name[r['pair']] for r, _, y in new if y})} names"]
    if not new:
        return ['FIRST: inconclusive: nothing to read'] + out
    for kind in arms.KINDS:
        read = [y for r, w, y in new if w in r[kind]]
        out += [f'   {kind}: frames read {len(read)} of these, {sum(read)} of them right', last.bins(new, kind)]
    only = [y for r, w, y in new if w in r['more'] and w not in r['fuller']]
    closer_now = [y for r, w, y in new if w in r['fuller'] and r['more'][w] != r['fuller'][w]]
    out.append(f'   read by the added frames only: {len(only)}, {sum(only)} of them right. Read before, and closer now: {len(closer_now)}, {sum(closer_now)} of them right')
    for n in RULES:
        read = [(y, r['rules'][n][w][0], r['relation']) for r, w, y in new if w in r['rules'][n]]
        out.append(f"   {n:14}{len(read):>4} read, {sum(y for y, *_ in read)} right, of {len({a for y, _, a in read if y})} actions; above 4: {sum(c > 4 for _, c, _ in read)}, {sum(y for y, c, _ in read if c > 4)} right")
    out += conflicts(base)
    out += [f'   {n:18}log loss {statistics.mean(system.loss(f, r, w, y) for r, w, y in new):.4f}' for n, f in foresee.items()]
    out.insert(0, 'FIRST: ' + ' -> '.join(foreseen(new, foresee, action)))
    out += [f'   drawn by {n}: ' + foreseen(new, foresee, by)[0] for n, by in (('name', name), ('family of actions', family))]
    out += [f'also, with {n} alone added, by the same weights: ' + foreseen(last.asked(of_rules(base, some_rules)), foresee, action)[0]
            for n, some_rules in (('the frames with the searched word', RULES[:1]), ('the new rules', RULES[1:]))]
    out += ['also, where either reads: ' + foreseen([x for x in new if x[1] in x[0]['more']], foresee, action)[0],
            'also, against no evidence at all: ' + foreseen(new, foresee, action, 'more', 'nothing')[0], 'also: ' + foreseen(new, foresee, action, 'model and more', 'model and fuller')[0]]
    for who, v, unsure in (('unsure counted as right', None, 'yes'), ('unsure counted as wrong', None, 'no'), ('reader A alone', votes[0], None), ('reader B alone', votes[1], None)):
        out.append(f'   {who}: ' + ' -> '.join(foreseen(last.asked(base if v is None else labelled(some, v), unsure), foresee, action)))
    return out


def before():
    """The system exactly as it was trained for ../fuller_frames."""
    trained = load('../fuller_frames/run/trained.json')['arms']
    return {f'earlier {n}': trained[n] for n in ('model', 'gate', 'fuller')}


def earlier_test():
    """The test of ../fuller_frames once more from its locked files: its rows with what counts as right."""
    mine = {(r['pair'], r['sentence']) for r in used.read(used.LAST + 'run/readings.json')}
    return [{**r, 'counts': {w: v == 'yes' for w, v in r['label'].items()}} for r in used.before(everything=True) if (r['pair'], r['sentence']) in mine]


def repeat_lines(m, action):
    """The earlier system, unchanged, on the new searches, and together with its own test."""
    was, out = earlier_test(), [f"The weights of ../fuller_frames unchanged, average precision. The closeness here differs from the one that its own scripts give by at most {OFF['most']}:"]
    old, theirs = last.measures(was, before()), {r['pair']: r['relation'] for r in was}
    if set(theirs) & set(action) or set(theirs.values()) & set(action.values()):
        raise SystemExit('the two tests share a pair or an action')
    for b in ('gate', 'model'):
        gains = [{k: v - x[f'earlier {b}']['average precision'][k] for k, v in x['earlier fuller']['average precision'].items()} for x in (m, old)]
        for who, g in (('new searches alone', gains[0]), ('its own test', gains[1]), ('both together, for description', gains[0] | gains[1])):
            low, high = interval(g, {**theirs, **action})
            out.append(f'   over the {b}, {who}: {statistics.mean(g.values()):+.3f} ({low:+.3f} to {high:+.3f}), {len(g)} searches')
    return out


def report(some, votes, trained, action, name, families=None):
    systems, families = {**trained['arms'], **before()}, families or load('families.json')
    family, settled = {p: families[a][0] for p, a in action.items()}, judge.settled(*votes)
    base = labelled(some, settled)
    m, first = last.measures(base, systems), reading_lines(some, votes, trained['foresee'], action, name, family)
    have = set(m['model']['average precision'])
    if not have:
        return '\n'.join(first + ['no search has a right sentence', 'SECOND: inconclusive: too few searches or actions'])
    out = first + ['', f"{2 * len({r['pair'] for r in some})} searches, {len(have)} with a right sentence and the others not in the averages; {len({action[p] for p, _ in have})} actions, {len({name[p] for p, _ in have})} names",
                   f"{'':16}" + ''.join(f'{n:>20}' for n in ('average precision', 'first is right', 'reversed in top 5'))]
    out += [f'{n:16}' + ''.join(f'{statistics.mean(d.values()):>20.3f}' for d in v.values()) for n, v in m.items()]
    for tag, a, b in (('SECOND', 'more', 'fuller'), ('THIRD', 'more', 'model')):
        got, line = compare(m, a, b, action)
        out += [f'{tag}: {line} -> {verdict(got)}', '   drawn by name: ' + compare(m, a, b, name)[1], '   drawn by family of actions: ' + compare(m, a, b, family)[1]]
        per = collections.defaultdict(list)
        for k, v in m[a]['average precision'].items():
            per[action[k[0]]].append(v - m[b]['average precision'][k])
        top = max(per, key=lambda x: (sum(per[x]), x))
        out += [f'   without {top}, the action that gains most: ' + compare(m, a, b, action, {k for k in have if action[k[0]] != top})[1]]
    out += ['also: ' + compare(m, a, b, action)[1] for a, b in (('more', 'gate'), ('fuller', 'gate'), ('gate', 'model'))]
    few = {a for a, v in families.items() if v[1] is None}
    out += [f'also, {len(few)} actions with no earlier relative: ' + compare(m, 'more', 'model', action, {(p, w) for p, w in have if action[p] in few})[1]]
    for who, v, unsure in (('unsure counted as right', settled, 'yes'), ('reader A alone', votes[0], 'no'), ('reader B alone', votes[1], 'no')):
        again = last.measures(labelled(some, v, unsure), systems)
        out += [f'   {who}: ' + '; '.join(f'{line} -> {verdict(got)}' for got, line in (compare(again, 'more', b, action) for b in ('fuller', 'model')))]
    return '\n'.join(out + [''] + repeat_lines(m, action))


# score, again, packets, third and labels are the older ones, with these rows, this report and this folder.
older.rows, older.report, older.inputs = rows, report, last.inputs

if __name__ == '__main__':
    {'freeze': freeze, 'score': older.score, 'again': older.again, **{w: older.reading(w) for w in ('packets', 'third', 'labels')}}[sys.argv[1]](*sys.argv[2:])

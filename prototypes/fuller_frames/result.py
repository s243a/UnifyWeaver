#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the fuller frames on new searches. PLAN.md says what is counted.

    ... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    ... python3 result.py packets CAND_DIR OUT_DIR SIZE     # these three are ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py third CAND_DIR ANSWER_DIR OUT_DIR
    ... python3 result.py labels CAND_DIR ANSWER_DIR
    ... python3 result.py score CAND_DIR                    # run/result.txt
    ... python3 result.py again CAND_DIR                    # a repeat

... stands for NAMES=names.json WNDB=wordnet MNLI_DIR=roberta-mnli ENCODER_DIR=minilm QUICK_DIR=minilm-int8.
The locks and the bootstrap are those of ../rule_gates/result.py, and the pins those of ../related_words/result.py. Neither is changed.
"""
import collections
import glob
import hashlib
import importlib.metadata as versions
import importlib.util
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

sys.path.insert(0, HERE)                                                 # that put older folders in front, and some have files of the same name
import meaning  # noqa: E402

sys.path.insert(0, HERE)
import spent  # noqa: E402
import system  # noqa: E402


def other(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/{path}')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


last = other('related_result', '../related_words/result.py')              # with its own copy of the locks, which works on that folder
older = other('fuller_locks', '../rule_gates/result.py')
import gate  # noqa: E402
import judge  # noqa: E402
import relations  # noqa: E402

relations.PRACTICE, relations.TEST = {}, seek.NEW
WAYS, OTHER, PAIRS, ACTIONS, EACH = gate.WAYS, gate.OTHER, 225, 53, seek.DEPTH
MINE = ('PLAN.md', 'seek.py', 'fuller.py', 'meaning.py', 'system.py', 'spent.py', 'readings.py', 'controls.py', 'result.py', 'pairs.json', 'anchors.json', 'counts.json',
        'families.json', 'run/practice.json', 'run/practice_frames.json', 'run/practice_own.json', 'run/trained.json', 'run/controls.json', 'run/seen_texts.json',
        'run/readings.json', 'run/frames.json', 'run/old_frames.json', 'run/bare.json', 'run/own.json', 'run/model.json')
BEFORE = tuple(n if n.startswith('../') else f'../related_words/{n}' for n in last.CODE + ('frozen.json', 'run/votes.json'))
CODE = tuple(dict.fromkeys(MINE + BEFORE + spent.SOURCES))
older.HERE, older.CODE = HERE, CODE                                      # its checks and hashes work on this folder
load, once, sha, number, compare, verdict, interval, labelled, unpack = (
    older.load, older.once, older.sha, older.number, older.compare, older.verdict, older.interval, older.labelled, older.unpack)
PINNED = ('spacy', 'en_core_web_md', 'torch', 'transformers', 'tokenizers', 'onnxruntime', 'numpy')


def inputs(cand):
    """Everything that a repeat needs to be the same: code, data, models, word lists, versions and the sentences."""
    parser = importlib.util.find_spec('en_core_web_md').submodule_search_locations[0]
    out, texts, seen = {n: sha(f'{HERE}/{n}') for n in CODE}, {}, set(load('run/seen_texts.json'))
    out['names.json'] = sha(os.environ['NAMES'])
    for name, folder, files in (('mnli', 'MNLI_DIR', ('weights.bin', 'vocab.json', 'merges.txt', 'config.json')), ('encoder', 'ENCODER_DIR', ('model.onnx', 'tokenizer.json')),
                                ('quick encoder', 'QUICK_DIR', ('model.onnx', 'tokenizer.json'))):
        out |= {f'{name} {n}': sha(f'{os.environ[folder]}/{n}') for n in files}
    for name, folder in (('WordNet', os.environ['WNDB']), ('en_core_web_md', parser)):
        for path in sorted(p for p in glob.glob(f'{folder}/**', recursive=True) if os.path.isfile(p) and not p.endswith('.pyc')):
            out[f'{name} {os.path.relpath(path, folder)}'] = sha(path)
    again = []
    for p in load('pairs.json'):
        top = meaning.read(f"{cand}/{p['id']}.json")['top']
        if not len(top) == len({r['id'] for r in top}) == EACH:
            raise SystemExit(f"{p['id']} hasn't {EACH} sentences")
        if [r['id'] for r in top] != [r['id'] for r in sorted(top, key=lambda r: (-r['cosine'], r['id']))]:
            raise SystemExit(f"{p['id']}: not in the order of the encoder")
        for r in top:
            if not number(r['cosine']) or not -1.001 <= r['cosine'] <= 1.001:
                raise SystemExit(f"{p['id']} {r['id']}: no cosine")
            texts[f"{p['id']} {r['id']}"] = [r['cosine'], hashlib.sha256(r['text'].encode()).hexdigest()]
            again += [f"{p['id']} {r['id']}"] * (seek.last.digest(r['text']) in seen)
    used = {n: versions.version(n) for n in PINNED} | {'swipl': subprocess.run(['swipl', '--version'], capture_output=True, text=True, check=True).stdout.strip()}
    return {'files': out, 'versions': used, 'texts': texts, 'seen': sorted(again)}


def whole(found, bare, own, action):
    """Stops unless every kept frame is well formed and has its two scores, and no score is left over."""
    want = [{(action[p], f[i]) for p, _, some in found for f in some if len(f) == 4 and f[i] is not None} for i in (0, 3)]
    for f in (f for *_, some in found for f in some):
        if not (isinstance(f, list) and len(f) == 4 and isinstance(f[0], str) and f[1] in ('a', 'b') and f[2] in system.related.LEVELS and (f[3] is None or isinstance(f[3], str) and len(f[3]) == 16)):
            raise SystemExit('a frame that is none')
    for table, some in ((bare, want[0]), (own, want[1])):
        if {(a, f) for a, t in table.items() for f in t} != some:
            raise SystemExit('the closeness is not that of the frames')
        if not all(isinstance(both, list) and len(both) == 2 and all(map(number, both)) for t in table.values() for both in t.values()):
            raise SystemExit('a closeness that is no pair of numbers')


def as_before(action, frames, bare):
    """Stops unless the older scripts, on the bare frames that they find themselves, give the same closeness and level in every direction."""
    found, related = load('run/old_frames.json'), system.related
    old = {f'{p} {s}': x for p, s, x in found}
    if len(old) != len(found) or set(old) != set(frames):
        raise SystemExit('the older frames are not those of these sentences')
    for k, some in old.items():
        table = bare.get(action[k.split(' ')[0]], {})
        if {(f['frame'], f['side'], related.level(f)) for f in some if related.eligible(f)} != {tuple(f[:3]) for f in frames[k]}:
            raise SystemExit(f'{k}: not the frames that ../related_words finds')
        if {w: [round(c, 4), level] for w, (c, level, _) in related.closest(some, table).items()} != meaning.closest(frames[k], table, collections.defaultdict(lambda: [0., 0.]))['bare']:
            raise SystemExit(f'{k}: not the closeness of ../related_words')


def rows(frozen):
    """The frozen sentences with everything that the arms use. Stops unless each stands there exactly once and is well formed."""
    model, reading, found, bare, own = (load(f'run/{n}.json') for n in ('model', 'readings', 'frames', 'bare', 'own'))
    action, frames = {p['id']: p['relation'] for p in load('pairs.json')}, {f'{p} {s}': x for p, s, x in found}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    if len(set(keys)) != len(keys) or len(frames) != len(found) or not set(keys) == set(model) == set(frames) == set(frozen['texts']):
        raise SystemExit('the readings, the frames or the scores are not those of the frozen sentences')
    whole(found, bare, own, action)
    as_before(action, {f'{p} {s}': x for p, s, x in found}, bare)
    out = []
    for k, r in zip(keys, reading, strict=True):
        if r['relation'] != action[r['pair']] or not all(older.well_read(x) for w in WAYS for x in r[w]):
            raise SystemExit(f'{k}: wrong action, or a reading that is none')
        if set(model[k]) != set(WAYS) or not all(map(number, model[k].values())):
            raise SystemExit(f'{k}: no finite score')
        out.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': frozen['texts'][k][0], 'model': model[k], 'by': r['by'], 'to': r['to'],
                    **meaning.closest(frames[k], bare.get(r['relation'], {}), own.get(r['relation'], {}))})
    return out


def independent(texts, seen=()):
    """Stops when an action, a sentence or a text was seen before. Says how often a sentence or an article comes back inside the test."""
    pairs, old = load('pairs.json'), load('run/practice.json')
    actions = {p['relation'] for p in pairs}
    if actions & (seek.others() | {r['relation'] for r in old}):
        raise SystemExit('an action was judged before')
    if {k.split(' ')[1] for k in texts} & ({r['sentence'] for r in old} | seek.judged()):
        raise SystemExit('a sentence was judged before')
    if seen:
        raise SystemExit(f'{len(seen)} texts were judged before under another id')
    per, families = collections.Counter(k.split(' ')[0] for k in texts), load('families.json')
    if not len(pairs) == len({p['id'] for p in pairs}) == len({(p['relation'], p['x']) for p in pairs}) == PAIRS or len(actions) != ACTIONS \
            or per != {p['id']: EACH for p in pairs}:
        raise SystemExit(f'not {PAIRS} different pairs of {ACTIONS} actions with {EACH} sentences each')
    if set(families) != actions or not {v[1] for v in families.values() if v[1]} <= seek.others():
        raise SystemExit('families.json is not about these actions')
    action, of = {p['id']: p['relation'] for p in pairs}, {'sentences': collections.defaultdict(set), 'paragraphs': collections.defaultdict(set)}
    for k in texts:
        pair, sentence = k.split(' ')
        of['sentences'][sentence].add(action[pair])
        of['paragraphs'][sentence.split('#')[0]].add(action[pair])
    return f'{len(actions)} actions, ' + ', '.join(f'{len(d)} {n}, {sum(len(v) > 1 for v in d.values())} under more than one action' for n, d in of.items())


def freeze(cand):
    out = inputs(cand)
    counts = independent(out['texts'], out['seen'])
    rows(out)
    spent.check()
    if load('run/trained.json') != json.loads(json.dumps(system.trained(load('run/practice.json')))):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    once(f'{HERE}/frozen.json', json.dumps(out, indent=0, sort_keys=True))
    print(len(out['texts']), 'sentences frozen.', counts)


def before():
    """The gate and the bare frames exactly as they were trained for ../related_words."""
    arms = load('../related_words/run/trained.json')['arms']
    return {f'earlier {name}': {**arms[a], 'kind': 'bare'} for name, a in (('gate', 'gate'), ('bare', 'related'))}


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
                made = sorted(g, key=lambda r: (-system.score(arm, r, w), -r['cosine'], r['sentence']))
                right = [r['counts'][w] for r in made]
                out[name]['average precision'][pair, w] = gate.average_precision(right)
                out[name]['first is right'][pair, w] = float(right[0])
                out[name]['reversed in top 5'][pair, w] = float(sum(r['counts'][OTHER[w]] and not r['counts'][w] for r in made[:5]))
    return out


def asked(some, unsure=None):
    """The directions that the searched word doesn't read. unsure: None leaves such a one out, yes or no counts it as that."""
    return [(r, w, (unsure if r['label'][w] == 'unsure' else r['label'][w]) == 'yes') for r in some for w in WAYS if not r[w] and (unsure or r['label'][w] != 'unsure')]


def foreseen(new, foresee, action, a, b):
    """How much lower is the log loss of a than of b?"""
    right, acts = sum(y for *_, y in new), len({r['relation'] for r, *_ in new})
    if acts < 2:
        return f'{a} over {b}: too few actions to compare', 'inconclusive: too few'
    gains = {(r['pair'], r['sentence'], w): system.loss(foresee[b], r, w, y) - system.loss(foresee[a], r, w, y) for r, w, y in new}
    low, high = interval(gains, action)
    few = min(right, len(new) - right) < older.LEAST_EACH or acts < older.LEAST_ACTIONS
    says = 'inconclusive: too few' if few else 'fuller frames help' if low > 0 else 'fuller frames harm' if high < 0 else 'inconclusive'
    return f'{a} over {b}, log loss lower by {statistics.mean(gains.values()):+.4f} ({low:+.4f} to {high:+.4f}), {right} right of {len(new)}', says


def bins(new, kind):
    """How many are right at each closeness. The last one is open."""
    out = []
    for low, high in ((0, 1), (1, 2), (2, 3), (3, 4), (4, None)):
        some = [y for r, w, y in new if w in r[kind] and r[kind][w][0] > low and (high is None or r[kind][w][0] <= high)]
        out.append(f"{'above ' + str(low) if high is None else f'{low} to {high}'}: {sum(some)} of {len(some)}")
    return f'   right by closeness, {kind}: ' + ', '.join(out)


def reading_lines(some, votes, foresee, action, name, family):
    """The first planned question: do the words around the parties make the evidence of the frames tell better which directions are right?"""
    base = labelled(some, judge.settled(*votes))
    settled = [(r, w, r['label'][w] == 'yes') for r in base for w in WAYS if r['label'][w] != 'unsure']
    new = asked(base)
    out = [f"The searched word: {sum(y for r, w, y in settled if r[w])} right and {sum(not y for r, w, y in settled if r[w])} wrong readings. "
           f"{sum(y for *_, y in new)} right directions of {len(new)} not read by it, {len({r['relation'] for r, *_ in new})} actions. "
           f"The right ones are of {len({r['relation'] for r, _, y in new if y})} actions, {len({family[r['pair']] for r, _, y in new if y})} families and {len({name[r['pair']] for r, _, y in new if y})} names"]
    for kind in system.KINDS:
        read = [y for r, w, y in new if w in r[kind]]
        out.append(f'   {kind} frames read {len(read)} of these, {sum(read)} of them right')
    only = {a: [y for r, w, y in new if w in r[a] and w not in r[b]] for a, b in (system.KINDS, system.KINDS[::-1])}
    out.append('   read by only one of the two: ' + ', '.join(f'{a} {len(v)}, {sum(v)} of them right' for a, v in only.items()))
    if not new:
        return ['FIRST: inconclusive: nothing to read'] + out
    out += [bins(new, kind) for kind in system.KINDS]
    out += [f'   {n:18}log loss {statistics.mean(system.loss(f, r, w, y) for r, w, y in new):.4f}' for n, f in foresee.items()]
    out.insert(0, 'FIRST: ' + ' -> '.join(foreseen(new, foresee, action, 'fuller', 'bare')))
    out += [f'   drawn by {n}: ' + foreseen(new, foresee, by, 'fuller', 'bare')[0] for n, by in (('name', name), ('family of actions', family))]
    out += ['also, where at least one of the two reads: ' + foreseen([x for x in new if x[1] in x[0]['bare'] or x[1] in x[0]['fuller']], foresee, action, 'fuller', 'bare')[0]]
    out += ['also, against no evidence at all: ' + foreseen(new, foresee, action, kind, 'nothing')[0] for kind in system.KINDS]
    out += ['also: ' + foreseen(new, foresee, action, 'model and fuller', 'model and bare')[0]]
    for who, v, unsure in (('unsure counted as right', None, 'yes'), ('unsure counted as wrong', None, 'no'), ('reader A alone', votes[0], None), ('reader B alone', votes[1], None)):
        out.append(f'   {who}: ' + ' -> '.join(foreseen(asked(base if v is None else labelled(some, v), unsure), foresee, action, 'fuller', 'bare')))
    return out


def earlier_test(depth=None):
    """What the bare frames gained over the gate in the test of ../related_words, search by search, from its locked files. depth: only the closest so many."""
    some = last.labelled(last.rows(last.load('frozen.json')), judge.settled(*last.unpack(last.load('run/votes.json'))))
    place = collections.defaultdict(list)
    for r in sorted(some, key=lambda r: (-r['cosine'], r['sentence'])):
        place[r['pair']].append(r)
    some = [r for g in place.values() for r in g[:depth]]
    arms = {n: (a['gates'], a['slopes'], a['weights']) for n, a in last.load('run/trained.json')['arms'].items()}
    m = last.measures(some, arms)
    return {k: v - m['gate']['average precision'][k] for k, v in m['related']['average precision'].items()}, {r['pair']: r['relation'] for r in some}


def repeat_lines(m, action):
    """The earlier system, unchanged, on the new searches, and together with its first test."""
    new = {k: v - m['earlier gate']['average precision'][k] for k, v in m['earlier bare']['average precision'].items()}
    (old, theirs), (short, _), out = earlier_test(), earlier_test(EACH), []
    if set(old) & set(new) or set(short) & set(new) or set(theirs) & set(action) or set(theirs.values()) & set(action.values()):
        raise SystemExit('the two tests share a pair or an action')
    for who, gains in ((f'new searches alone, {EACH} sentences each', new), ('its first test, 30 sentences each', old), (f'its first test, the closest {EACH} of these', short),
                       (f'both together, {EACH} sentences each, for description', {**short, **new})):
        low, high = interval(gains, {**theirs, **action})
        out.append(f'   {who}: {statistics.mean(gains.values()):+.3f} ({low:+.3f} to {high:+.3f}), {len(gains)} searches')
    return ['The system of ../related_words unchanged, related words over the gate for the searched word:'] + out


def report(some, votes, trained, action, name, families=None):
    arms = {**trained['arms'], **before()}
    families = families or load('families.json')
    family, settled = {p: families[a][0] for p, a in action.items()}, judge.settled(*votes)
    base = labelled(some, settled)
    m, first = measures(base, arms), reading_lines(some, votes, trained['foresee'], action, name, family)
    have = set(m['model']['average precision'])
    if not have:
        return '\n'.join(first + ['no search has a right sentence', 'SECOND: inconclusive: too few searches or actions'])
    turned = {(p, w) for p, w in have if any(r['pair'] == p and r['counts'][OTHER[w]] and not r['counts'][w] for r in base)}
    out = first + ['', f"{2 * len({r['pair'] for r in some})} searches, {len(have)} with a right sentence and the others not in the averages, {len(turned)} of them with a reversed one too; "
                       f"{len({action[p] for p, _ in have})} actions, {len({name[p] for p, _ in have})} names",
                   f"{'':14}" + ''.join(f'{n:>20}' for n in ('average precision', 'first is right', 'reversed in top 5'))]
    out += [f'{n:14}' + ''.join(f'{statistics.mean(d.values()):>20.3f}' for d in v.values()) for n, v in m.items()]
    for tag, a, b in (('SECOND', 'fuller', 'gate'), ('THIRD', 'fuller', 'model')):
        got, line = compare(m, a, b, action)
        out += [f'{tag}: {line} -> {verdict(got)}', '   drawn by name: ' + compare(m, a, b, name)[1], '   drawn by family of actions: ' + compare(m, a, b, family)[1]]
    out += ['also: ' + compare(m, a, b, action)[1] for a, b in (('fuller', 'bare'), ('bare', 'gate'), ('gate', 'model'))]
    for text, few in (('families with no earlier relative', last.new_families(families)), ('actions with no direct earlier relative', {a for a, v in families.items() if v[1] is None})):
        part = {(p, w) for p, w in have if action[p] in few}
        out += [f"also, {text} ({len({p for p, a in action.items() if a in few})} pairs, {len({p for p, _ in part})} with a right sentence, {len({action[p] for p, _ in part})} actions): "
                + compare(m, 'fuller', 'gate', action, part)[1]]
    out += ['also, with a reversed sentence in the list: ' + compare(m, 'fuller', 'gate', action, turned)[1]]
    for who, v, unsure in (('unsure counted as right', settled, 'yes'), ('reader A alone', votes[0], 'no'), ('reader B alone', votes[1], 'no')):
        got, line = compare(measures(labelled(some, v, unsure), arms), 'fuller', 'gate', action)
        out += [f'   {who}: {line} -> {verdict(got)}']
    return '\n'.join(out + [''] + repeat_lines(m, action))


# score, again, packets, third and labels are the older ones, with these rows, this report and this folder.
older.rows, older.report, older.inputs = rows, report, inputs

if __name__ == '__main__':
    {'freeze': freeze, 'score': older.score, 'again': older.again, **{w: older.reading(w) for w in ('packets', 'third', 'labels')}}[sys.argv[1]](*sys.argv[2:])

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the gate on new searches. PLAN.md says what is counted.

    ... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    ... python3 result.py packets CAND_DIR OUT_DIR SIZE     # these three are ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py third CAND_DIR ANSWER_DIR OUT_DIR
    ... python3 result.py labels CAND_DIR ANSWER_DIR
    ... python3 result.py score CAND_DIR

... stands for NAMES=names.json WNDB=wordnet MNLI_DIR=roberta-mnli.
"""
import collections
import hashlib
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import gate  # noqa: E402
import judge  # noqa: E402
import relations  # noqa: E402
import searches  # noqa: E402

relations.PRACTICE, relations.TEST = {}, searches.NEW
WAYS, OTHER, DRAWS, SEED, SIZE = gate.WAYS, gate.OTHER, 10000, 20261230, .02
LEAST_SEARCHES, LEAST_ACTIONS, LEAST_EACH = 40, 15, 30
CODE = ('PLAN.md', 'searches.py', 'readings.py', 'gate.py', 'evidence.pl', 'result.py', 'pairs.json', 'anchors.json', 'counts.json', 'run/practice.json', 'run/trained.json',
        'run/readings.json', 'run/model.json', '../other_party/party.pl', '../other_party/kinds.py', '../other_party/look.py', '../other_party/names.py', '../other_party/anchors.json',
        '../noun_rules/rules.pl', '../noun_rules/check.py', '../fallback_rules/defaults.pl', '../fallback_rules/from_spacy.py', '../fallback_rules/word_types.py',
        '../who_did_what/codebook.md', '../who_did_what/judge.py', '../who_did_what/read.py', '../who_did_what/relations.py', '../who_did_what/gather.py', '../other_wordings/wording.py')


def load(name):
    """json.load keeps the last of two equal keys. This stops instead."""
    def once(rows):
        out = dict(rows)
        if len(out) != len(rows):
            raise SystemExit(f'{name}: a key stands there twice')
        return out

    def no(x):
        raise SystemExit(f'{name}: {x} is no number')
    with open(f'{HERE}/{name}') as f:
        return json.load(f, object_pairs_hook=once, parse_constant=no)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inputs(cand):
    import importlib.metadata as versions
    out = {n: sha(f'{HERE}/{n}') for n in CODE}
    out['names.json'], out['WordNet index.sense'] = sha(os.environ['NAMES']), sha(f"{os.environ['WNDB']}/index.sense")
    out |= {f'mnli {n}': sha(f"{os.environ['MNLI_DIR']}/{n}") for n in ('weights.bin', 'vocab.json', 'merges.txt', 'config.json')}
    texts = {}
    for p in load('pairs.json'):
        with open(f"{cand}/{p['id']}.json") as f:
            top = json.load(f)['top']
        if len(top) != 30 or len({r['id'] for r in top}) != 30:
            raise SystemExit(f"{p['id']} hasn't 30 sentences")
        for r in top:
            texts[f"{p['id']} {r['id']}"] = [round(r['cosine'], 6), hashlib.sha256(r['text'].encode()).hexdigest()[:16]]
    return {'files': out, 'versions': {n: versions.version(n) for n in ('spacy', 'en_core_web_md', 'torch', 'transformers')}, 'texts': texts}


def rows(frozen):
    """The frozen sentences with the model's scores and Prolog's readings. Stops unless each stands there exactly once."""
    model, reading, action = load('run/model.json'), load('run/readings.json'), {p['id']: p['relation'] for p in load('pairs.json')}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    if len(set(keys)) != len(keys) or not set(keys) == set(model) == set(frozen['texts']):
        raise SystemExit('the readings or the scores are not those of the frozen sentences')
    for k, r in zip(keys, reading):
        if r['relation'] != action[r['pair']] or set(model[k]) != set(WAYS) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in model[k].values()):
            raise SystemExit(f'{k}: wrong action or no finite score')
    return [{'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': frozen['texts'][k][0], 'model': model[k], 'by': r['by'], 'to': r['to'], 'old': r['old']}
            for k, r in zip(keys, reading)]


def freeze(cand):
    if set(searches.NEW) & set(searches.others()) or {k.split(' ')[1] for k in inputs(cand)['texts']} & searches.judged():
        raise SystemExit('an action or a sentence was judged before')
    out = inputs(cand)
    rows(out)
    if load('run/trained.json') != json.loads(json.dumps(gate.trained(load('run/practice.json')))):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    with open(f'{HERE}/frozen.json', 'w') as f:
        json.dump(out, f, indent=0, sort_keys=True)
    print(len(out['texts']), 'sentences frozen')


def frozen(cand):
    was, now = load('frozen.json'), json.loads(json.dumps(inputs(cand)))
    if was != now:
        raise SystemExit('not what was frozen: ' + ', '.join([k for k in was['files'] if was['files'][k] != now['files'].get(k)] or ['texts or versions']))
    return was


def said(vote, way):
    """A settled vote holds both ways. A single reader's is one word of the codebook."""
    if isinstance(vote, dict):
        return vote[way]
    return 'unsure' if vote == 'unsure' else 'yes' if vote in (way, 'both') else 'no'


def labelled(some, votes, unsure='no'):
    """unsure: what a direction that nobody could settle counts as in an order."""
    out = []
    for r in some:
        label = {w: said(votes[r['pair'], r['sentence']], w) for w in WAYS}
        out.append({**r, 'label': label, 'counts': {w: (unsure if v == 'unsure' else v) == 'yes' for w, v in label.items()}})
    return out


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
                made = sorted(g, key=lambda r: (-gate.score(arm, r, w), -r['cosine'], r['sentence']))
                right = [r['counts'][w] for r in made]
                out[name]['average precision'][pair, w] = gate.average_precision(right)
                out[name]['first is right'][pair, w] = float(right[0])
                out[name]['reversed in top 5'][pair, w] = float(sum(r['counts'][OTHER[w]] and not r['counts'][w] for r in made[:5]))
    return out


def interval(gains, group):
    """95% bootstrap over whole actions."""
    return gate.interval(gains, group, DRAWS, SEED)


def compare(m, a, b, action, only=None):
    gains = {k: v - m[b]['average precision'][k] for k, v in m[a]['average precision'].items() if only is None or k in only}
    if len({action[p] for p, _ in gains}) < 2:
        return None, f'{a} over {b}: too few searches to compare'
    low, high = interval(gains, action)
    mean = statistics.mean(gains.values())
    return (low, mean, high, len(gains), len({action[p] for p, _ in gains})), (
        f'{a} over {b}: {mean:+.3f} ({low:+.3f} to {high:+.3f}), better on {sum(g > 1e-9 for g in gains.values())}, worse on {sum(g < -1e-9 for g in gains.values())}, '
        f'same on {sum(abs(g) <= 1e-9 for g in gains.values())}')


def verdict(got):
    if got is None or got[3] < LEAST_SEARCHES or got[4] < LEAST_ACTIONS:
        return 'inconclusive: too few searches or actions'
    low, mean, high, *_ = got
    return 'no useful gain' if high < SIZE else 'gain' if low > 0 and mean >= SIZE else 'inconclusive'


def errors(some, foresee):
    """{predictor: {(pair, sentence, way): log loss}} on every direction that Prolog read and the readers settled."""
    return {name: {(r['pair'], r['sentence'], w): -math.log(p if y else 1 - p) for r, w, y in gate.items(some) if r[w] for p in [gate.chance(f, r, w)]} for name, f in foresee.items()}


def error_lines(some, foresee, action):
    """The second planned question: does the gate foresee a wrong reading better than the model's score does?"""
    y = [y for r, w, y in gate.items(some) if r[w]]
    out = [f'{len(y)} directions read, {sum(y)} right ({sum(y) / max(1, len(y)):.0%}), {len(y) - sum(y)} wrong; '
           f'{sum(yes for r, w, yes in gate.items(some) if not r[w])} right ones not read, which is no error']
    loss = errors(some, foresee)
    if not y:
        return out + ['SECOND: no reading']
    out += [f"   {n:18}log loss {statistics.mean(d.values()):.3f}, foresees {1 - statistics.mean(gate.chance(foresee[n], r, w) for r, w, _ in gate.items(some) if r[w]):.0%} wrong" for n, d in loss.items()]
    for a, b, tag in (('model and gate', 'model', 'SECOND'), ('gate', 'one rate for all', 'also')):
        gains = {k: v - loss[a][k] for k, v in loss[b].items()}
        if len({action[p] for p, *_ in gains}) < 2:
            return out + [f'{tag}: too few actions']
        low, high = interval(gains, action)
        few = min(sum(y), len(y) - sum(y)) < LEAST_EACH or len({action[p] for p, *_ in gains}) < LEAST_ACTIONS
        out.append(f"{tag}: {a} over {b}, log loss lower by {statistics.mean(gains.values()):+.3f} ({low:+.3f} to {high:+.3f})"
                   + ('' if tag == 'also' else ' -> ' + ('inconclusive: too few' if few else 'the gate helps' if low > 0 else 'the gate harms' if high < 0 else 'inconclusive')))
    return out


def report(some, votes, trained, action):
    arms = {n: (a['gates'], a['weights']) for n, a in trained['arms'].items()}
    settled = judge.settled(*votes)
    base = labelled(some, settled)
    m = measures(base, arms)
    have = set(m['model']['average precision'])
    turned = {(p, w) for p, w in have if any(r['pair'] == p and r['counts'][OTHER[w]] and not r['counts'][w] for r in base)}
    out = [f"{2 * len({r['pair'] for r in some})} searches, {len(have)} with a right sentence, {len(turned)} of them with a reversed one too",
           f"{'':10}" + ''.join(f'{n:>20}' for n in ('average precision', 'first is right', 'reversed in top 5'))]
    out += [f'{n:10}' + ''.join(f'{statistics.mean(d.values()) if d else math.nan:>20.3f}' for d in v.values()) for n, v in m.items()]
    got, line = compare(m, 'gate', 'model', action)
    out += ['PRIMARY: ' + line + ' -> ' + verdict(got)]
    out += ['also: ' + compare(m, a, b, action)[1] for a, b in (('starts', 'model'), ('gate', 'starts'))]
    out += ['also, with a reversed sentence in the list: ' + compare(m, 'gate', 'model', action, turned)[1]]
    for name, v, unsure in (('unsure counted as right', settled, 'yes'), ('reader A alone', votes[0], 'no'), ('reader B alone', votes[1], 'no')):
        got, line = compare(measures(labelled(some, v, unsure), arms), 'gate', 'model', action)
        out += [f'   {name}: {line} -> {verdict(got)}']
    return '\n'.join(out + [''] + error_lines(base, trained['errors'], action))


def unpack(votes):
    return [{tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC']


def score(cand):
    was = frozen(cand)
    if sha(f'{HERE}/run/votes.json') != open(f'{HERE}/run/votes.sha256').read().strip():
        raise SystemExit('the votes are not the locked ones')
    votes, some = unpack(load('run/votes.json')), rows(was)
    if {(r['pair'], r['sentence']) for r in some} != set(votes[0]):
        raise SystemExit('the votes are not on the frozen sentences')
    print(report(some, votes, load('run/trained.json'), {p['id']: p['relation'] for p in load('pairs.json')}))


def reading(what):
    def run(cand, *rest):
        frozen(cand)
        if what == 'labels':
            judge.labels(f'{HERE}/pairs.json', cand, rest[0], f'{HERE}/run/votes.json')
            with open(f'{HERE}/run/votes.sha256', 'w') as f:
                f.write(sha(f'{HERE}/run/votes.json') + '\n')
        else:
            getattr(judge, what)(f'{HERE}/pairs.json', cand, *rest)
    return run


if __name__ == '__main__':
    {'freeze': freeze, 'score': score, **{w: reading(w) for w in ('packets', 'third', 'labels')}}[sys.argv[1]](*sys.argv[2:])

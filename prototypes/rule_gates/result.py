#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test of the gate on new searches. PLAN.md says what is counted.

    ... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    ... python3 result.py packets CAND_DIR OUT_DIR SIZE     # these three are ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py third CAND_DIR ANSWER_DIR OUT_DIR
    ... python3 result.py labels CAND_DIR ANSWER_DIR
    ... python3 result.py score CAND_DIR                    # run/result.txt
    ... python3 result.py again CAND_DIR                    # a repeat
    ... python3 result.py stress CAND_DIR                   # afterwards, on sentences drawn by chance

... stands for NAMES=names.json WNDB=wordnet MNLI_DIR=roberta-mnli ENCODER_DIR=minilm QUICK_DIR=minilm-int8.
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
import practice  # noqa: E402
import relations  # noqa: E402
import searches  # noqa: E402

relations.PRACTICE, relations.TEST = {}, searches.NEW
WAYS, OTHER, DRAWS, SEED, SIZE = gate.WAYS, gate.OTHER, 10000, 20261230, .02
LEAST_SEARCHES, LEAST_ACTIONS, LEAST_EACH, OLD = 40, 15, 30, '../other_party'
CODE = ('PLAN.md', 'searches.py', 'readings.py', 'gate.py', 'evidence.pl', 'result.py', 'pairs.json', 'anchors.json', 'counts.json', 'run/practice.json', 'run/trained.json',
        'run/readings.json', 'run/model.json', 'gates.pl', 'practice.py', '../other_party/party.pl', '../other_party/kinds.py', '../other_party/look.py', '../other_party/names.py', '../other_party/anchors.json',
        '../noun_rules/rules.pl', '../noun_rules/check.py', '../fallback_rules/defaults.pl', '../fallback_rules/from_spacy.py', '../fallback_rules/word_types.py',
        '../who_did_what/codebook.md', '../who_did_what/judge.py', '../who_did_what/read.py', '../who_did_what/relations.py', '../who_did_what/gather.py', '../who_did_what/pick_pairs.py',
        '../other_wordings/wording.py', '../other_wordings/candidates.py', '../sentence_structure_test/retrieve.py', *practice.SOURCES,
        *(f'{OLD}/{n}' for n in ('run/read.json', 'run/model.json', 'run/votes.json', 'selection.json')))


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


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def once(path, text):
    """Writes a lock or a result. One that is there already is never overwritten."""
    try:
        with open(path, 'x') as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f'{os.path.basename(path)} is there already and is not overwritten') from None


def inputs(cand):
    """Everything that a repeat needs to be the same."""
    import importlib.metadata as versions
    out = {n: sha(f'{HERE}/{n}') for n in CODE}
    out['names.json'], out['WordNet index.sense'] = sha(os.environ['NAMES']), sha(f"{os.environ['WNDB']}/index.sense")
    for name, folder, files in (('mnli', 'MNLI_DIR', ('weights.bin', 'vocab.json', 'merges.txt', 'config.json')), ('encoder', 'ENCODER_DIR', ('model.onnx', 'tokenizer.json')),
                                ('quick encoder', 'QUICK_DIR', ('model.onnx', 'tokenizer.json'))):
        out |= {f'{name} {n}': sha(f'{os.environ[folder]}/{n}') for n in files}
    texts = {}
    for p in load('pairs.json'):
        with open(f"{cand}/{p['id']}.json") as f:
            top = json.load(f)['top']
        if len(top) != 30 or len({r['id'] for r in top}) != 30:
            raise SystemExit(f"{p['id']} hasn't 30 sentences")
        for r in top:
            if not number(r['cosine']) or not -1.001 <= r['cosine'] <= 1.001:
                raise SystemExit(f"{p['id']} {r['id']}: no cosine")
            texts[f"{p['id']} {r['id']}"] = [r['cosine'], hashlib.sha256(r['text'].encode()).hexdigest()]
    return {'files': out, 'versions': {n: versions.version(n) for n in ('spacy', 'en_core_web_md', 'torch', 'transformers', 'tokenizers', 'onnxruntime', 'numpy')}, 'texts': texts}


def well_read(reading):
    """[rule, other rule, careful, guess, the word, the kind guessed]"""
    trust = {'right', 'wrong', 'unknown', 'same', 'unresolved'}
    return isinstance(reading, list) and len(reading) == 6 and set(reading[:2]) <= set(gate.RULES) and set(reading[2:4]) <= trust and isinstance(reading[4], str) \
        and (reading[5] is None or isinstance(reading[5], str))


def rows(frozen):
    """The frozen sentences with the model's scores and Prolog's readings. Stops unless each stands there exactly once and is well formed."""
    model, reading, action = load('run/model.json'), load('run/readings.json'), {p['id']: p['relation'] for p in load('pairs.json')}
    keys = [f"{r['pair']} {r['sentence']}" for r in reading]
    if len(set(keys)) != len(keys) or not set(keys) == set(model) == set(frozen['texts']):
        raise SystemExit('the readings or the scores are not those of the frozen sentences')
    for k, r in zip(keys, reading, strict=True):
        if r['relation'] != action[r['pair']] or not all(well_read(x) for w in WAYS for x in r[w]):
            raise SystemExit(f'{k}: wrong action or a reading that is none')
        if set(model[k]) != set(WAYS) or not all(map(number, model[k].values())):
            raise SystemExit(f'{k}: no finite score')
    return [{'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': frozen['texts'][k][0], 'model': model[k], 'by': r['by'], 'to': r['to']}
            for k, r in zip(keys, reading, strict=True)]


def independent(texts):
    """Stops when an action or a sentence was seen before. Says how often a sentence or an article comes back inside the test."""
    pairs, seen = load('pairs.json'), {r['sentence'] for r in load('run/practice.json')} | searches.judged()
    actions = {p['relation'] for p in pairs}
    if actions & (set(searches.others()) | {r['relation'] for r in load('run/practice.json')}):
        raise SystemExit('an action was judged before')
    if {k.split(' ')[1] for k in texts} & seen:
        raise SystemExit('a sentence was judged before')
    if len({p['id'] for p in pairs}) != 120 or len({(p['relation'], p['x']) for p in pairs}) != 120 or len(actions) != 48 or len(texts) != 3600:
        raise SystemExit('not 120 different pairs of 48 actions with 30 sentences each')
    action, of = {p['id']: p['relation'] for p in pairs}, {'sentences': collections.defaultdict(set), 'paragraphs': collections.defaultdict(set)}
    for k in texts:
        pair, sentence = k.split(' ')
        of['sentences'][sentence].add(action[pair])
        of['paragraphs'][sentence.split('#')[0]].add(action[pair])
    return ', '.join(f'{len(d)} {n}, {sum(len(v) > 1 for v in d.values())} under more than one action' for n, d in of.items())


def freeze(cand):
    out = inputs(cand)
    counts = independent(out['texts'])
    rows(out)
    practice.check()
    if load('run/trained.json') != json.loads(json.dumps(gate.trained(load('run/practice.json')))):
        raise SystemExit('run/trained.json is not what the practice sentences give')
    once(f'{HERE}/frozen.json', json.dumps(out, indent=0, sort_keys=True))
    print(len(out['texts']), 'sentences frozen.', counts)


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


def error_lines(some, foresee, action, only=None):
    """The second planned question: does the gate foresee a wrong reading better than the model's score does?

    only: {(pair, sentence): the one direction that counts}"""
    asked = [(r, w) for r in some for w in WAYS if only is None or only[r['pair'], r['sentence']] == w]
    settled = [(r, w, r['label'][w] == 'yes') for r, w in asked if r['label'][w] != 'unsure']
    read = [(r, w, y) for r, w, y in settled if r[w]]
    right = sum(y for *_, y in read)
    out = [f"{sum(bool(r[w]) for r, w in asked)} directions read: {right} right, {len(read) - right} wrong, "
           f"{sum(bool(r[w]) and r['label'][w] == 'unsure' for r, w in asked)} unsure and left out, {len({r['relation'] for r, *_ in read})} actions. "
           f"{sum(y for r, w, y in settled if not r[w])} right ones not read, which is no error"]
    if not read:
        return out + ['SECOND: inconclusive: no reading']
    lost = {n: {(r['pair'], r['sentence'], w): gate.loss(f, r, w, y) for r, w, y in read} for n, f in foresee.items()}
    out += [f"   {n:24}log loss {statistics.mean(d.values()):.3f}, foresees {1 - statistics.mean(gate.chance(foresee[n], r, w) for r, w, _ in read):.0%} wrong" for n, d in lost.items()]
    few = min(right, len(read) - right) < LEAST_EACH or len({r['relation'] for r, *_ in read}) < LEAST_ACTIONS
    for a, b, tag in (('model and gate', 'model', 'SECOND'), ('model, cosine and gate', 'model, cosine', 'also'), ('gate', 'one rate for all', 'also')):
        if a not in lost or b not in lost:
            continue
        gains = {k: v - lost[a][k] for k, v in lost[b].items()}
        if len({action[p] for p, *_ in gains}) < 2:
            out.append(f'{tag}: inconclusive: too few actions')
            continue
        low, high = interval(gains, action)
        says = 'inconclusive: too few' if few else 'the gate helps' if low > 0 else 'the gate harms' if high < 0 else 'inconclusive'
        out.append(f"{tag}: {a} over {b}, log loss lower by {statistics.mean(gains.values()):+.3f} ({low:+.3f} to {high:+.3f})" + (f' -> {says}' if tag == 'SECOND' else ''))
    return out


def report(some, votes, trained, action, name):
    arms = {n: (a['gates'], a['weights']) for n, a in trained['arms'].items()}
    settled = judge.settled(*votes)
    base = labelled(some, settled)
    m = measures(base, arms)
    have = set(m['model']['average precision'])
    if not have:
        return '\n'.join(['no search has a right sentence', 'PRIMARY: inconclusive: too few searches or actions'] + error_lines(base, trained['errors'], action))
    turned = {(p, w) for p, w in have if any(r['pair'] == p and r['counts'][OTHER[w]] and not r['counts'][w] for r in base)}
    out = [f"{2 * len({r['pair'] for r in some})} searches, {len(have)} with a right sentence, {len(turned)} of them with a reversed one too; "
           f"{len({action[p] for p, _ in have})} actions, {len({name[p] for p, _ in have})} names",
           f"{'':10}" + ''.join(f'{n:>20}' for n in ('average precision', 'first is right', 'reversed in top 5'))]
    out += [f'{n:10}' + ''.join(f'{statistics.mean(d.values()):>20.3f}' for d in v.values()) for n, v in m.items()]
    got, line = compare(m, 'gate', 'model', action)
    out += ['PRIMARY: ' + line + ' -> ' + verdict(got)]
    out += ['   drawn by name: ' + compare(m, 'gate', 'model', name)[1]]
    out += ['also: ' + compare(m, a, b, action)[1] for a, b in (('starts', 'model'), ('gate', 'starts'))]
    out += ['also, with a reversed sentence in the list: ' + compare(m, 'gate', 'model', action, turned)[1]]
    for name, v, unsure in (('unsure counted as right', settled, 'yes'), ('reader A alone', votes[0], 'no'), ('reader B alone', votes[1], 'no')):
        got, line = compare(measures(labelled(some, v, unsure), arms), 'gate', 'model', action)
        out += [f'   {name}: {line} -> {verdict(got)}']
    return '\n'.join(out + [''] + error_lines(base, trained['errors'], action))


def unpack(votes):
    if set(votes) != set('ABC') or not all(a in judge.SAYS for n in votes for a in votes[n].values()):
        raise SystemExit('not the votes of A, B and C in the words of the codebook')
    return [{tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC']


def made(cand):
    was = frozen(cand)
    if sha(f'{HERE}/run/votes.json') != open(f'{HERE}/run/votes.sha256').read().strip():
        raise SystemExit('the votes are not the locked ones')
    votes, some = unpack(load('run/votes.json')), rows(was)
    if {(r['pair'], r['sentence']) for r in some} != set(votes[0]):
        raise SystemExit('the votes are not on the frozen sentences')
    pairs = load('pairs.json')
    return report(some, votes, load('run/trained.json'), {p['id']: p['relation'] for p in pairs}, {p['id']: p['x'] for p in pairs}) + '\n'


def score(cand):
    """The one run. It writes the result and a receipt of what it was made from."""
    text = made(cand)
    once(f'{HERE}/run/result.txt', text)
    once(f'{HERE}/run/receipt.json', json.dumps({n: sha(f'{HERE}/{n}') for n in ('frozen.json', 'run/votes.json', 'run/result.txt')}, indent=0))
    print(text, end='')


def again(cand):
    """A repeat: the same files have to give the same result."""
    if {n: sha(f'{HERE}/{n}') for n in load('run/receipt.json')} != load('run/receipt.json') or made(cand) != open(f'{HERE}/run/result.txt').read():
        raise SystemExit('not the same result')
    print('the same result')


def stressed():
    """The lifts of ../other_party in the direction that was lifted. Its decoys are left out, and so are the predictors with a cosine, which it hasn't kept."""
    model, votes, lifts = load(f'{OLD}/run/model.json'), unpack(load(f'{OLD}/run/votes.json')), load(f'{OLD}/selection.json')['lifts']
    some = [{**r, 'model': model[f"{r['pair']} {r['sentence']}"]} for r in load(f'{OLD}/run/read.json') if f"{r['pair']} {r['sentence']}" in lifts]
    if len(some) != len(lifts):
        raise SystemExit('not every lift is there once')
    foresee = {n: f for n, f in load('run/trained.json')['errors'].items() if f['model'] != 'both and the cosine'}
    lines = error_lines(labelled(some, judge.settled(*votes)), foresee, {r['pair']: r['relation'] for r in some}, {tuple(k.split(' ')): w for k, w in lifts.items()})
    return '\n'.join(['A spent set, for description only. No cosine was kept for it.'] + [x.split(' -> ')[0].replace('SECOND: ', '') for x in lines]) + '\n'


def stress(cand):
    """After the test is scored: the frozen predictors on lifts drawn by chance, which are used up as a test."""
    frozen(cand)
    if not os.path.exists(f'{HERE}/run/result.txt'):
        raise SystemExit('score the test first')
    text = stressed()
    once(f'{HERE}/run/stress.txt', text)
    print(text, end='')


def reading(what):
    def run(cand, *rest):
        frozen(cand)
        if what == 'labels':
            if os.path.exists(f'{HERE}/run/votes.json') or os.path.exists(f'{HERE}/run/votes.sha256'):
                raise SystemExit('the votes are locked already and are not overwritten')
            judge.labels(f'{HERE}/pairs.json', cand, rest[0], f'{HERE}/run/votes.json')
            once(f'{HERE}/run/votes.sha256', sha(f'{HERE}/run/votes.json') + '\n')
        else:
            getattr(judge, what)(f'{HERE}/pairs.json', cand, *rest)
    return run


if __name__ == '__main__':
    {'freeze': freeze, 'score': score, 'again': again, 'stress': stress, **{w: reading(w) for w in ('packets', 'third', 'labels')}}[sys.argv[1]](*sys.argv[2:])

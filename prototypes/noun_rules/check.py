#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The old and the new rules on the same new sentences, against blind readers.

    python3 check.py freeze CAND_DIR                               # writes frozen.json, before a reader starts
    python3 check.py packets|third|labels ...                      # as ../who_did_what/judge.py, with ../who_did_what/codebook.md
    python3 check.py score CAND_DIR votes.json answers.json

The new rules are rules.pl beside this file, a copy of ../fallback_rules/rules.pl with the noun rules in it. Nothing else uses it.

What is counted, fixed before the readers start. A sentence that states one direction is
  read right   the rules hold for that direction only,
  read wrong   they hold for the other direction only, and
  unread       otherwise.
A sentence that states neither is lifted when the rules hold for one direction only. As in ../who_did_what, a direction
holds on "match", or on "partial" when only the kind of the other side differs. Noun sentences are those where spaCy
tags every action word as a noun or a name; the new rules are for these. It is one look at sentences nobody wrote the
rules from, and not a comparison of rankings.
"""
import collections
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../other_wordings']
import pairs as P  # noqa: E402  (puts the new actions in place of the old ones)
import judge  # noqa: E402

OLD = f'{HERE}/../fallback_rules'


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def inputs(cand):
    texts = {p['id']: {r['id']: hashlib.sha256(r['text'].encode()).hexdigest()[:16] for r in json.load(open(f"{cand}/{p['id']}.json"))['top']}
             for p in json.load(open(f'{HERE}/pairs.json'))}
    return {'files': {'old rules.pl': sha(f'{OLD}/rules.pl'), 'new rules.pl': sha(f'{HERE}/rules.pl'), 'defaults.pl': sha(f'{OLD}/defaults.pl'),
                      'from_spacy.py': sha(f'{OLD}/from_spacy.py'), 'pairs.py': sha(f'{HERE}/pairs.py'), 'check.py': sha(f'{HERE}/check.py'),
                      'pairs.json': sha(f'{HERE}/pairs.json'), 'codebook.md': sha(f'{HERE}/../who_did_what/codebook.md')}, 'texts': texts}


def freeze(cand):
    json.dump(inputs(cand), open(f'{HERE}/frozen.json', 'w'), indent=0)


def with_nations(facts, parse):
    """from_spacy.facts, and nation(S, I) for each word that spaCy calls a nationality or a party, such as "Iraqi"."""
    def more(nlp, words, cand, points):
        lines, rows, links = facts(nlp, words, cand, points)
        texts = {(e, r['id']): r['text'] for e in words for r in json.load(open(f'{cand}/{e}.json'))['top']}
        lines += [f'nation({s}, {t.i}).' for s, (e, sid, *_) in enumerate(rows) for t in parse(texts[e, sid]) if t.ent_type_ == 'NORP']
        return sorted(set(lines)), rows, links
    return more


def told(cand):
    """{(pair, sentence): {rules: 1 by, -1 to, 0 neither or both}}, and which are noun sentences."""
    import wording  # noqa: F401  (puts the neighbouring prototypes on the path)
    import from_spacy
    import read
    import spacy
    from_spacy.suggest.partners = lambda *a: ([], None)      # attention's suggestions don't touch the answer
    nlp, cache = spacy.load('en_core_web_md'), {}

    def parse(text):
        if text not in cache:
            cache[text] = nlp(text)
        return cache[text]
    pairs, out, why = json.load(open(f'{HERE}/pairs.json')), collections.defaultdict(dict), {}
    from result import direction
    plain = from_spacy.facts
    for name in ('old', 'new'):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(f"{OLD if name == 'old' else HERE}/rules.pl", d)
            shutil.copy(f'{OLD}/defaults.pl', d)
            from_spacy.HERE, from_spacy.facts = d, plain if name == 'old' else with_nations(plain, parse)
            got = read.prolog(parse, pairs, cand)
        for p in pairs:
            for r in json.load(open(f"{cand}/{p['id']}.json"))['top']:
                ways = {w: got.get((p['id'], w, r['id']), ['no words', '']) for w in ('by', 'to')}
                out[p['id'], r['id']][name] = direction({'prolog': ways}, 'by')
                why[name, p['id'], r['id']] = ways
    nouns = {}
    for p in pairs:
        for r in json.load(open(f"{cand}/{p['id']}.json"))['top']:
            doc = cache.get(r['text']) or nlp(r['text'])
            spots = [doc.char_span(m.start(), m.end(), alignment_mode='expand').root.pos_ for m in P.re.finditer(
                r'\b(?:' + P.NEW[p['relation']][0] + ')', r['text'], P.re.I)]
            nouns[p['id'], r['id']] = all(s in ('NOUN', 'PROPN') for s in spots)
    return out, nouns, why


RUN = ('run/votes.json', 'run/answers.json', 'run/result.txt')


def receipt():
    """Hashes of what a repeat reads and has to give, with the two files that changed after the freeze (README.md)."""
    return {n: sha(f'{HERE}/{n}') for n in ('check.py', '../fallback_rules/from_spacy.py', 'frozen.json', *RUN)}


def same(now, then):
    """Everything is as frozen, and check.py, from_spacy.py and the recorded run are as in receipt.json."""
    return now['texts'] == then['texts'] and all(now['files'][n] == then['files'][n] for n in then['files'] if n not in ('check.py', 'from_spacy.py')) \
        and receipt() == json.load(open(f'{HERE}/receipt.json'))


def recorded(name, data):
    """Stops unless these bytes are the recorded run's."""
    if hashlib.sha256(data).hexdigest() != json.load(open(f'{HERE}/receipt.json'))[f'run/{name}']:
        raise SystemExit(f'not the recorded {name}')
    return data


def score(cand, votes, target):
    votes = recorded('votes.json', open(votes, 'rb').read())
    if not same(inputs(cand), json.load(open(f'{HERE}/frozen.json'))):
        raise SystemExit('the rules, the sentences or the recorded run are not the frozen ones')
    v = {n: {tuple(k.split(' ')): a for k, a in x.items()} for n, x in json.loads(votes).items()}
    settled = judge.settled(v['A'], v['B'], v['C'])
    got, nouns, why = told(cand)
    if set(got) != set(settled):
        raise SystemExit('the votes are not on the frozen sentences')
    pair = {p['id']: p for p in json.load(open(f'{HERE}/pairs.json'))}
    rows = []
    for k, s in settled.items():
        says = (1 if s['by'] == 'yes' else 0) - (1 if s['to'] == 'yes' else 0)
        label = 'unsure' if 'unsure' in s.values() else 'both' if s['by'] == s['to'] == 'yes' else 'one' if says else 'neither'
        rows.append({'pair': k[0], 'sentence': k[1], 'action': pair[k[0]]['relation'], 'label': label, 'way': says, 'noun': nouns[k],
                     **got[k], 'why': {n: why[(n, *k)] for n in ('old', 'new')}})
    text = recorded('answers.json', json.dumps(rows, indent=0).encode())
    with open(target, 'wb') as f:
        f.write(text)
    for name, some in (('all sentences', rows), ('noun sentences', [r for r in rows if r['noun']]), ('verb sentences', [r for r in rows if not r['noun']])):
        one, rest = [r for r in some if r['label'] == 'one'], [r for r in some if r['label'] == 'neither']
        print(f"\n{name}: {len(one)} state one direction, {len(rest)} neither, {sum(r['label'] == 'both' for r in some)} both, {sum(r['label'] == 'unsure' for r in some)} unsure")
        for n in ('old', 'new'):
            print(f"  {n} rules: read right {sum(r[n] == r['way'] for r in one)}, read wrong {sum(r[n] == -r['way'] for r in one)}, "
                  f"unread {sum(r[n] == 0 for r in one)}; lifted though neither {sum(r[n] != 0 for r in rest)}")
        groups, rng = collections.defaultdict(list), random.Random(1)
        for r in one:
            groups[r['action']].append((r['new'] == r['way']) - (r['old'] == r['way']))
        keys = sorted(groups)
        if keys:
            drawn = sorted(sum(map(sum, x)) / sum(map(len, x)) for x in ([groups[k] for k in rng.choices(keys, k=len(keys))] for _ in range(10000)))
            print(f"  gain in the share read right: {sum(map(sum, groups.values())) / len(one):+.1%} ({drawn[250]:+.1%} to {drawn[9749]:+.1%}, drawn by action)")


if __name__ == '__main__':
    {'freeze': freeze, 'score': score, 'packets': judge.packets, 'third': judge.third, 'labels': judge.labels}[sys.argv[1]](*sys.argv[2:])

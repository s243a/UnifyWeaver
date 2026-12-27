#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Every reading that Prolog finds, with the rules that gave it and the kind of the other party. No label is read.

    NAMES=names.json WNDB=... BERT_DIR=... python3 look.py PAIRS.json CAND_DIR OUT.json

{pair, relation, sentence, kind_somewhere, by: [[rule, other rule, right|wrong|unknown|nobody|same, the word, its kind, from where]], to: [...], old: [by, to]}
"by" asks what X did, "to" what was done to X. old says whether ../noun_rules/rules.pl alone holds for that direction, and
kind_somewhere whether any phrase but X is of the right kind, whatever its place in the sentence.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../noun_rules', f'{HERE}/../who_did_what', f'{HERE}/../other_wordings']
import relations  # noqa: E402
OLD_ACTIONS = {**relations.PRACTICE, **relations.TEST}
import pairs as noun_pairs  # noqa: E402  (its actions replace those in relations)
NOUN_ACTIONS = dict(noun_pairs.NEW)
relations.TEST, relations.PRACTICE = OLD_ACTIONS, {}
import fresh  # noqa: E402
ACTIONS = {**OLD_ACTIONS, **NOUN_ACTIONS, **fresh.NEW}
relations.TEST, relations.PRACTICE = ACTIONS, {}
import check  # noqa: E402  (../noun_rules)
import read  # noqa: E402  (../who_did_what)
import kinds  # noqa: E402

GOAL = ("forall(asks(S, _), ((fallback_rules:answer(S, A, W) -> true), "
        "(( A == match ; A == partial, W = other_kind(_) ) -> H = 1 ; H = 0), format('old\\t~w\\t~w~n', [S, H]))), "
        "forall((asks(S, _), party:reading(S, _, R, Y, O, K)), format('reading\\t~w\\t~w\\t~w\\t~w\\t~w~n', [S, R, O, K, Y]))")


def prolog(lines):
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(':- encoding(utf8).\n:- discontiguous word/5, link/4, type/3, action/3, hit/3, asks/2, wants/4, kind/2, suggests/4, points/2, unsure/2, nation/2, party/3.\n'
                    + '\n'.join(lines))
        done = subprocess.run(['swipl', '-q', '-g', GOAL, '-t', 'halt', f'{HERE}/../noun_rules/rules.pl', f'{HERE}/../fallback_rules/defaults.pl', f'{HERE}/party.pl',
                               f'{d}/facts.pl'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=100)
    if done.returncode or done.stderr:
        sys.exit(done.stderr[:2000])
    return [x.split('\t') for x in done.stdout.splitlines()]


def main(pairs, cand, target):
    import from_spacy
    import spacy
    from_spacy.suggest.partners = lambda *a: ([], None)          # attention's suggestions don't touch the answer
    nlp, cache = spacy.load('en_core_web_md'), {}

    def parse(text):
        if text not in cache:
            cache[text] = nlp(text)
        return cache[text]
    pairs = json.load(open(pairs))
    asked = {f"{p['id']}.{w}": read.words(p, w) for p in pairs for w in read.WAYS}
    kind = {p['id']: ACTIONS[p['relation']][1] for p in pairs}
    anchor = {p['id']: p['anchor'] for p in pairs}
    action = {p['id']: p['relation'] for p in pairs}
    texts = {p['id']: {r['id']: r['text'] for r in json.load(open(f"{cand}/{p['id']}.json"))['top']} for p in pairs}
    with tempfile.TemporaryDirectory() as d:
        for key in asked:
            i = key.split('.')[0]
            with open(f'{d}/{key}.json', 'w') as f:
                json.dump({'query': f'{kind[i].capitalize()} did it.', 'top': json.load(open(f'{cand}/{i}.json'))['top']}, f)
        lines, found, _ = check.with_nations(from_spacy.facts, parse)(parse, asked, d, {})
    where, somewhere = {}, set()
    for s, (key, sid, *_) in enumerate(found):
        i = key.split('.')[0]
        doc = parse(texts[i][sid])
        mine = {t.i for m in re.finditer(rf"\b(?:{anchor[i]})", doc.text, re.I) for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')}
        for t in doc:
            if t.pos_ in ('NOUN', 'PROPN', 'ADJ', 'NUM', 'SYM'):
                fit, got, source = kinds.fits(t, kind[i])
                where[s, t.i] = [t.text, got, source]
                if fit == 'right' and t.i not in mine and not any(c.i in mine for c in t.children if c.dep_ == 'compound') and (t.pos_ != 'PROPN' or t.dep_ != 'compound'):
                    somewhere.add((i, sid))
                lines.append(f'party({s}, {t.i}, {fit}).')
    out = {(p, s): {'pair': p, 'relation': action[p], 'sentence': s, 'kind_somewhere': False, 'by': [], 'to': [], 'old': [0, 0]} for p in texts for s in texts[p]}
    for k in somewhere:
        out[k]['kind_somewhere'] = True
    for what, s, *rest in prolog(sorted(lines)):
        key, sid = found[int(s)][:2]
        i, way = key.split('.')
        if what == 'old':
            out[i, sid]['old'][read.WAYS.index(way)] = int(rest[0])
        else:
            rule, other, fit, y = rest
            one = [rule, other, fit, *where.get((int(s), int(y)), ['', None, ''])]
            if one not in out[i, sid][way]:
                out[i, sid][way].append(one)
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in out.values()) + '\n]\n')
    print(len(out), 'sentences,', sum(bool(r['by'] or r['to']) for r in out.values()), 'with a reading')


if __name__ == '__main__':
    main(*sys.argv[1:])

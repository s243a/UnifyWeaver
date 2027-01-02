#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Every "who did it to whom" that today's rules find in used sentences, before one answer is picked, with the mark of the event.

    NAMES=... WNDB=... python3 roles.py SET CAND_DIR PART.json K N

SET is direction_check, kind_check or topic_gates. One line for each finding: pair, sentence, way, the two rules, the status that noun_rules/rules.pl gives
the event, what kind of word the event is, and its mark. The label isn't read here. No sentence text is written."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
UP = f'{HERE}/../..'
sys.path[:0] = [HERE, f'{UP}/kind_check', f'{UP}/other_party']
import kind_actions  # noqa: E402  (first of all: it notes the older actions before anything replaces them)
import look  # noqa: E402
import marks  # noqa: E402

PAIRS = {'direction_check': 'direction_check/run/pairs.json', 'kind_check': 'kind_check/run/kind_pairs.json', 'topic_gates': 'topic_gates/test_pairs.json'}
look.ACTIONS = {**kind_actions.OLD, **kind_actions.NEW}
look.relations.TEST, look.relations.PRACTICE = look.ACTIONS, {}
look.GOAL = ("forall((asks(S, Q), action(S, E, Row), fallback_rules:connected(S, Q, Row, E, X, R), fallback_rules:other_side(S, Q, Row, E, X, Y, O), fallback_rules:named(S, Y), "
             "fallback_rules:status(S, E, St)), format('~w\\t~w\\t~w\\t~w\\t~w\\t~w~n', [S, E, R, O, Y, St]))")


def main(name, cand, target, k, n):
    import from_spacy
    import spacy
    from_spacy.suggest.partners = lambda *a: ([], None)
    nlp, cache = spacy.load('en_core_web_md'), {}
    pairs = json.load(open(f'{UP}/{PAIRS[name]}'))[int(k)::int(n)]
    top = {p['id']: [{'cosine': 0, **r} for r in json.load(open(f"{cand}/{p['id']}.json"))['top']] for p in pairs}
    texts = sorted({r['text'] for t in top.values() for r in t})
    cache.update(zip(texts, nlp.pipe(texts)))
    asked, kind = {f"{p['id']}.{w}": look.read.words(p, w) for p in pairs for w in look.read.WAYS}, {p['id']: look.ACTIONS[p['relation']][1] for p in pairs}
    with tempfile.TemporaryDirectory() as d:
        for key in asked:
            i = key.split('.')[0]
            with open(f'{d}/{key}.json', 'w') as f:
                json.dump({'query': f'{kind[i].capitalize()} did it.', 'top': top[i]}, f)
        lines, found, _ = look.check.with_nations(from_spacy.facts, cache.get)(Parse(nlp, cache), asked, d, {})
    text = {(i, r['id']): r['text'] for i, t in top.items() for r in t}
    rows = [(int(s), int(e), *rest) for s, e, *rest in look.prolog(sorted(lines))]
    place = {t: j for j, t in enumerate(texts)}
    events = sorted({(place[text[found[s][0].split('.')[0], found[s][1]]], e) for s, e, *_ in rows})
    used = sorted({j for j, _ in events})
    got = dict(zip(events, marks.marks([cache[texts[j]] for j in used], [(used.index(j), e) for j, e in events])))
    out = []
    for s, e, rule, other, y, status in rows:
        (i, way), sid = found[s][0].split('.'), found[s][1]
        doc = cache[text[i, sid]]
        out.append([i, sid, way, e, rule, other, int(y), status, doc[e].pos_, *got[place[doc.text], e]])
    with open(target, 'w') as f:
        json.dump(sorted(set(map(tuple, out))), f)
    print(len(text), 'sentences,', len({(r[0], r[1]) for r in out}), 'with a finding,', len(out), 'findings')


class Parse:
    """spaCy, each sentence once."""
    def __init__(self, nlp, cache):
        self.nlp, self.cache = nlp, cache

    def __call__(self, text):
        if text not in self.cache:
            self.cache[text] = self.nlp(text)
        return self.cache[text]


if __name__ == '__main__':
    main(*sys.argv[1:])

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Which grammar rules does the bounded grammar need first to read Wikipedia?

python count.py sentences.json > run/result.txt      # about 30 seconds

spaCy parses each sentence. Each word is put down to the rule that would read it, with every word taken as known to
the word table. A sentence is opened once every rule it needs is there. The order is chosen on half of the sentences
and the coverage is counted on the other half.
"""
import collections
import json
import sys

RULES = {                                                   # rule: example
    'names': 'Tom Hanks; the Naha office',
    'a phrase on a noun': 'the coast of Peru',
    'a phrase on a verb': 'lived in Milan',
    'numbers and dates': '14 clinics; May 5, 2010',
    'is and was': 'the clock is old; it was a gift',
    'passive without by': 'the clock was removed',
    'pronouns': 'she, it, them',
    'other determiners': 'his honour; this law; Peru\'s coast',
    'lists of nouns': 'cats and dogs',
    'two predicates or sentences': 'ran and won; he won and she lost',
    'adverbs': 'also, formally',
    'present tense': 'the cat chases the dog',
    'verbs without an object': 'the cat slept',
    'helper verbs': 'has chased, will chase, was chasing',
    'who, which, that clauses': 'the cat that ran',
    'short clauses on a noun': 'a scheme based in Milan',
    'a second name after a comma': 'Lima, the capital',
    'subordinate clauses': 'when he left; leaving the store',
    'verb with a verb': 'began to run; wants to buy',
    'said that': 'he said that it ran',
    'not': 'did not chase',
    'time without a preposition': 'last year; two years later',
    'brackets': '(born 1972)',
    'verb with a particle': 'gave up',
    'verb with two objects': 'gave the dog milk',
    'more than 2 adjectives': 'the big old gray cat',
    'there is': 'there are two clocks',
    'anything else': '',
}
MOTION = {'go', 'run', 'walk'}


def needs(doc):
    """The rules that a sentence needs and the grammar lacks."""
    out, depth = set(), 0
    for t in doc:
        d, h = t.dep_, t.head
        if t.text in '([':
            out.add('brackets')
            depth += 1
        elif t.text in ')]':
            depth -= 1
        if d == 'punct' or t.is_space:
            continue
        verb = h.pos_ in ('VERB', 'AUX')
        # The word itself.
        if t.pos_ == 'PROPN' or d == 'compound':
            out.add('names')
        if t.pos_ == 'PRON' and d in ('nsubj', 'nsubjpass', 'dobj', 'pobj', 'attr', 'conj', 'dative', 'appos') and t.tag_ not in ('WDT', 'WP'):
            out.add('pronouns')
        if t.pos_ == 'NUM' or d in ('nummod', 'quantmod'):
            out.add('numbers and dates')
        # A verb: its form and what follows it.
        if t.pos_ == 'VERB' and d not in ('amod', 'compound'):
            kids = {c.dep_ for c in t.children}
            if t.tag_ in ('VBZ', 'VBP'):
                out.add('present tense')
            if 'auxpass' in kids and 'agent' not in kids:
                out.add('passive without by')
            if not kids & {'dobj', 'auxpass', 'agent', 'ccomp', 'xcomp', 'attr', 'acomp', 'oprd', 'dative'} and d not in ('acl', 'relcl', 'pcomp'):
                if not (t.lemma_ in MOTION and any(c.dep_ == 'prep' and c.lower_ == 'to' for c in t.children)):
                    out.add('verbs without an object')
        # How it hangs on its head.
        if d in ('ROOT', 'nsubj', 'nsubjpass', 'dobj', 'pobj', 'agent', 'cc', 'mark', 'compound', 'nummod', 'quantmod', 'case', 'preconj'):
            if d == 'nsubj' and h.pos_ not in ('VERB', 'AUX'):
                out.add('anything else')
        elif d == 'prep':
            if not (h.lemma_ in MOTION and t.lower_ == 'to'):
                out.add('a phrase on a verb' if verb else 'a phrase on a noun')
        elif d == 'pcomp':
            out.add('subordinate clauses')
        elif d in ('attr', 'acomp'):
            out.add('is and was')
        elif d in ('det', 'poss', 'predet'):
            if t.lower_ not in ('the', 'a', 'an', 'some'):
                out.add('other determiners')
        elif d == 'amod':
            if sum(c.dep_ == 'amod' for c in h.children) > 2:
                out.add('more than 2 adjectives')
        elif d == 'nmod':
            out.add('names')
        elif d == 'appos':
            out.add('a second name after a comma')
        elif d == 'conj':
            out.add('two predicates or sentences' if t.pos_ in ('VERB', 'AUX') else 'lists of nouns')
        elif d in ('aux', 'auxpass'):
            if t.tag_ == 'TO':
                pass                                        # counted at its verb
            elif d == 'aux':
                out.add('helper verbs')
        elif d == 'advmod':
            out.add('adverbs')
        elif d == 'npadvmod':
            out.add('time without a preposition')
        elif d == 'relcl':
            out.add('who, which, that clauses')
        elif d == 'acl':
            out.add('short clauses on a noun')
        elif d == 'advcl':
            # "went to the store to buy milk" is read already.
            if not (h.lemma_ in MOTION and any(c.tag_ == 'TO' for c in t.children)):
                out.add('subordinate clauses')
        elif d in ('xcomp', 'oprd'):
            out.add('verb with a verb')
        elif d in ('ccomp', 'parataxis', 'csubj', 'csubjpass'):
            out.add('said that')
        elif d == 'neg':
            out.add('not')
        elif d == 'prt':
            out.add('verb with a particle')
        elif d == 'dative':
            out.add('verb with two objects')
        elif d == 'expl':
            out.add('there is')
        else:
            out.add('anything else')
    return frozenset(out)


def is_sentence(doc):
    roots = [t for t in doc if t.dep_ == 'ROOT']
    return len(roots) == 1 and roots[0].pos_ in ('VERB', 'AUX') and any(c.dep_ in ('nsubj', 'nsubjpass', 'expl', 'csubj') for c in roots[0].children)


def order(sets):
    """Take away, one at a time, the rule whose loss closes the fewest sentences. The last ones left come first."""
    left, out = set(RULES), []
    while left:
        open_ = [s for s in sets if s <= left]
        lost = collections.Counter(r for s in open_ for r in s)
        use = collections.Counter(r for s in sets for r in s)
        worst = min(sorted(left), key=lambda r: (lost[r], use[r]))
        out.append(worst)
        left.remove(worst)
    return out[::-1]


def load(path):
    import spacy
    nlp = spacy.load('en_core_web_md')
    rows = json.load(open(path))
    docs = list(nlp.pipe((r['text'] for r in rows), batch_size=64))
    return [(r, d) for r, d in zip(rows, docs) if is_sentence(d)]


def main():
    D = load(sys.argv[1])
    N = [needs(d) for _, d in D]
    fit, test = N[::2], N[1::2]
    print(len(D), 'sentences with a subject and a verb;', sum(len([t for t in d if not t.is_punct]) <= 16 for _, d in D), 'have 16 words or fewer')
    print('read today, if every word were known:', sum(not s for s in N))
    print('rules needed per sentence:', dict(sorted(collections.Counter(len(s) for s in N).items())))
    use = collections.Counter(r for s in N for r in s)
    have, ranked = set(), order(fit)
    print(f"\n{'rule':32}{'sentences that need it':>24}{'read once added (other half)':>32}")
    for r in ranked:
        have.add(r)
        print(f'{r:32}{use[r]:>17} {use[r] / len(N):>5.0%}{sum(s <= have for s in test):>25} {sum(s <= have for s in test) / len(test):>5.0%}')


if __name__ == '__main__':
    main()

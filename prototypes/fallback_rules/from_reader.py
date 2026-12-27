#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What ../one_model reads, written in the form that rules.pl takes from spaCy's parse.

BERT_DIR=... WNDB=... python from_reader.py WORDS.json CAND_DIR JUDGE_KEY.json LABELS.jsonl OUT.jsonl [CONTEXT.json]

The reader gives the actions, their subjects and objects, and the nouns. The rest is put together here by fixed rules:
which words belong to a noun, what a preposition goes with, and which nouns are joined by "and". Where a preposition
could go with the verb or with the noun before it, both are written, so rules.pl can try both.
CONTEXT.json: {sentence id: the text before it}. Then a pronoun stands for the noun that the reader links it to.
"""
import collections
import json
import os
import re
import sys

import from_spacy
from from_spacy import HERE, arms, q, roles

sys.path.insert(0, f'{HERE}/../one_model')
import reader  # noqa: E402
import words as table  # noqa: E402

TRUST = .5                                                                 # a pronoun's noun has to be more likely than not
POS = {'noun': 'NOUN', 'name': 'PROPN', 'adj': 'ADJ', 'adv': 'ADV', 'prep': 'ADP', 'det': 'DET', 'pron': 'PRON', 'num': 'NUM', 'modal': 'AUX', 'conj': 'CCONJ'}
HELPS = ('modal', 'not', 'adv', 'have', 'be', 'do', 'to')


def lemma(w, pos):
    """The commonest WordNet lemma that has this form."""
    count, _ = table.wordnet()
    some = [(count[x]['verb' if pos in ('VERB', 'AUX') else 'noun'], x) for x, f in table.lemmas(w) if (f == 'noun') == (pos not in ('VERB', 'AUX'))]
    return max(some)[1] if some else w


class Sentence:
    """Links between the words of one text, named as spaCy names them."""

    def __init__(self, t, acts, pronouns):
        self.t, self.doc, self.links, self.types, self.unsure = t, t.doc, set(), {}, set()
        self.use = [dict(u) for line in t.lines() for _, u in line]
        self.start = {w.i: s.start for s in t.sentences for w in s}
        self.heads = {h for some in t.nouns for h, kind, _ in some if kind == 'noun'}
        self.verbs = {a[1]: a for a in sorted(acts, key=lambda a: a[4])}
        self.stands = {i: n for i, (n, p) in pronouns.items() if p >= TRUST}
        self.pos = [self.part(w) for w in self.doc]
        self.first = {}                                                    # the first word of each noun's phrase
        for h in sorted(self.heads):
            self.phrase(h)
        for v in self.verbs:
            self.clause(v)
        self.joined()
        for p in range(len(self.doc)):
            self.preposition(p)
        # A word whose preposition has two possible heads, and a pronoun's noun, may help a match but never speak against one.
        heads = collections.Counter(c for c, n, _ in self.links if n in ('prep', 'agent'))
        self.unsure = {c for c, n, p in self.links if n == 'pobj' and heads[p] > 1} | set(self.stands.values())
        for i, w in enumerate(self.doc):
            if re.fullmatch(r'(1\d|20)\d\d', w.text) or w.lower_ in table.MONTHS and w.text[0].isupper():
                self.types[i] = 'time'

    def has(self, i, *some):
        return any(k.split('(')[0] in some for k in self.use[i])

    def part(self, w):
        if w.i in self.verbs:
            return 'AUX' if self.has(w.i, 'be') else 'VERB'
        u = self.use[w.i]
        if w.i in self.heads:
            return 'PROPN' if u.get('name', 0) >= .5 else 'NOUN'
        best = max(u, key=u.get).split('(')[0]
        return 'VERB' if best == 'verb' else 'AUX' if best in ('be', 'have', 'do') else POS.get(best, 'X')

    def link(self, child, name, head):
        if child != head:
            self.links.add((child, name, head))

    def phrase(self, h):
        """Take in the words before a noun, back to where its phrase starts."""
        i = h
        while i > self.start[h]:
            j = i - 1
            if self.doc[j].lower_ in ("'s", "'", '’s', '’') and j > self.start[h] and self.pos[j - 1] in ('NOUN', 'PROPN'):
                self.link(j - 1, 'poss', h)
                self.first[h] = i
                if j - 1 not in self.first:
                    self.phrase(j - 1)
                self.first[h] = self.first[j - 1]
                return
            if j in self.verbs or j in self.heads or self.pos[j] not in ('NOUN', 'PROPN', 'ADJ', 'NUM', 'DET') and not self.has(j, 'hyphen', 'quote', 'det'):
                break
            name = {'NOUN': 'compound', 'PROPN': 'compound', 'ADJ': 'amod', 'NUM': 'nummod'}.get(self.pos[j])
            if name:
                self.link(j, name, h)
            i = j
            if self.has(j, 'det'):
                break
        self.first[h] = i

    def passive(self, v):
        rule = self.verbs[v][0]
        if 'passive' in rule or rule == 'opening':
            return True
        i = v - 1
        while i >= self.start[v] and self.has(i, 'adv', 'not') and not self.has(i, 'be'):
            i -= 1
        return i >= self.start[v] and self.has(i, 'be') and any(k == 'verb(part)' for k in self.use[v])

    def meant(self, i):
        return self.stands.get(i, i)

    def by(self, o):
        """The "by" in front of the phrase of o."""
        p = self.first.get(o, o) - 1
        return p if p >= 0 and self.doc[p].lower_ == 'by' else None

    def clause(self, v):
        rule, _, s, o, _, _ = self.verbs[v]
        passive = self.passive(v)
        if s is not None:
            self.link(self.meant(s), 'nsubjpass' if passive else 'nsubj', v)
        if o is not None:
            if passive and self.by(o) is not None:
                self.link(self.by(o), 'agent', v)
                self.link(self.meant(o), 'pobj', self.by(o))
            elif self.pos[v] == 'AUX':
                self.link(self.meant(o), 'attr', v)
            else:
                self.link(self.meant(o), 'dobj', v)
        i = v - 1
        while i >= self.start[v] and self.has(i, *HELPS):
            if self.has(i, 'not'):
                self.link(i, 'neg', v)
            elif self.has(i, 'modal', 'be', 'have', 'do', 'to'):
                self.link(i, 'aux', v)
            i -= 1
        if rule.startswith('to_'):
            older = [x for x in self.verbs if self.start[v] <= x < v]
            if older:
                self.link(v, 'xcomp', max(older))
            if i in self.heads:
                self.link(v, 'acl', i)

    def joined(self):
        """"Drugs, vaccines and tests": each goes with the one before, unless it starts a clause of its own. "Or", "nor" and "but" don't say both."""
        subjects = {a[2] for a in self.verbs.values()}
        order = sorted(self.heads)
        for a, b in zip(order, order[1:]):
            between = range(a + 1, self.first[b])
            if self.start[a] == self.start[b] and between and all(self.has(i, 'comma') or self.doc[i].lower_ in ('and', '&') for i in between):
                if b not in subjects:
                    self.link(b, 'conj', a)
                elif not any(self.start[a] <= v < a for v in self.verbs) and self.has(between[-1], 'conj'):
                    self.link(a, 'conj', b)                                # "Nike and Gatorade hold": both are the subject

    def preposition(self, p):
        if self.has(p, 'to') and p + 1 < len(self.doc) and p + 1 in self.verbs or not self.has(p, 'prep', 'to') or p in self.verbs:
            return
        ends = [h for h in self.heads if self.first[h] <= p + 1 <= h]
        x = max(ends) if ends else p + 1 if p + 1 < len(self.doc) and (self.pos[p + 1] in ('NUM', 'PRON')) else None
        if x is None or self.start[x] != self.start[p]:
            return
        self.link(self.meant(x), 'pobj', p)
        if any(c == p and n == 'agent' for c, n, _ in self.links):
            return
        if p - 1 in self.heads:
            self.link(p, 'prep', p - 1)
            # "Exports from Peru to Germany": the second preposition can go with the noun before the first.
            self.links |= {(p, 'prep', h) for c, n, h in list(self.links) if n == 'prep' and h in self.heads and (p - 1, 'pobj', c) in self.links}
        verb = max((v for v in self.verbs if self.start[p] <= v < p), default=None)
        if verb is not None and self.doc[p].lower_ != 'of':
            self.link(p, 'agent' if self.doc[p].lower_ == 'by' and self.passive(verb) else 'prep', verb)


def facts(w, t, acts, pronouns, s, event, begin, seen):
    """The Prolog facts for sentence number s, which starts at character `begin` of the text that was read."""
    x, doc, out = Sentence(t, acts, pronouns), t.doc, [f'asks({s}, {q(event)}).']
    for i, word in enumerate(doc):
        out.append(f'word({s}, {i}, {q(word.lower_)}, {q(lemma(word.lower_, x.pos[i]))}, {q(x.pos[i])}).')
    out += [f'link({s}, {c}, {q(n)}, {h}).' for c, n, h in x.links]
    out += [f'type({s}, {i}, {k}).' for i, k in x.types.items()]
    out += [f'unsure({s}, {i}).' for i in x.unsure]
    text = doc.text[begin:]
    for a, b, *slots in arms.occurrences(w, text):
        span = doc.char_span(begin + a, begin + b, alignment_mode='expand')
        spot = next((i.i for i in span if i.i in x.verbs), span[-1].i)
        out.append(f'action({s}, {spot}, {seen[tuple(slots)]}).')
    here = {i.i for i in doc if i.idx >= begin}
    for n in x.stands.values():                                            # and what the pronouns stand for
        here |= set(range(x.first.get(n, n), n + 1))
    for name, pattern in (('side', w['anchor']), ('thing', w['thing'])):
        for m in arms.re.finditer(rf'\b(?:{pattern})', doc.text, arms.re.I) if pattern else ():
            span = doc.char_span(m.start(), m.end(), alignment_mode='expand')
            out += [f'hit({s}, {name}, {i.i}).' for i in span if i.i in here]
    return out


def main():
    import spacy
    import torch
    words, cand, key, labels, out = sys.argv[1:6]
    before = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else {}
    words = json.load(open(words))
    nlp = spacy.load('en_core_web_md')                                     # only for the search's own words, as in from_spacy.py
    lines, rows = [], []
    for event, w in words.items():
        if not os.path.exists(f'{cand}/{event}.json'):
            continue
        with open(f'{cand}/{event}.json') as f:
            top = json.load(f)
        lines.append(f"kind({q(event)}, [{', '.join(map(q, from_spacy.search_kinds(nlp, top['query'])))}]).")
        seen = {}
        for _, side, thing, other in w['actions']:
            seen.setdefault((tuple(side), tuple(thing), tuple(other)), len(seen))
        for some, row in seen.items():
            lines += [f'wants({q(event)}, {row}, {name}, {roles(x)}).' for name, x in zip(('side', 'thing', 'other'), some)]
        rows += [(event, r, seen) for r in top['top'] if arms.has_words(w, r['text'])]
    texts = [(before[r['id']] + ' ' if before.get(r['id']) else '') + r['text'] for _, r, _ in rows]
    with torch.inference_mode():
        read = reader.Reader.load()(texts, together=8)
    for s, ((event, r, seen), text, got) in enumerate(zip(rows, texts, read)):
        lines += facts(words[event], *got, s, event, len(text) - len(r['text']), seen)
    lines = sorted(set(lines))
    new = from_spacy.run(lines)
    label = from_spacy.labelled(key, labels)
    answers = [{'query': e, 'sentence': r['id'], 'label': label.get((e, r['id']), 'not judged'), 'answer': new[s][0], 'why': new[s][1], 'cosine': r['cosine']}
               for s, (e, r, _) in enumerate(rows)]
    with open(out, 'w') as f:
        f.writelines(json.dumps(a) + '\n' for a in answers)
    from_spacy.show('the reader', collections.Counter((a['answer'], a['label']) for a in answers))


if __name__ == '__main__':
    main()

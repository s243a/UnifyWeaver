#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Who did what to whom, from our reader and from spaCy, against sentences that people parsed.

BERT_DIR=... WNDB=... python check_treebank.py en_pud-ud-test.conllu [--genres bio,news] [--part 0 2] [--show]

The treebank is in Universal Dependencies with enhanced links, so "ran and won" has a subject for both. Left out: verbs after "there",
adjectives made from verbs, and "is". A name and its title count as one phrase, for both readers.
"""
import collections
import re
import sys

OFF = ('amod', 'compound', 'case', 'mark', 'fixed')
ONE_PHRASE = ('flat', 'fixed', 'compound', 'goeswith', 'nummod', 'det', 'appos')


def load(path, genres=None):
    """[(text, {place: (start, word, tag, relation)}, [(head, relation, place)])], with the places of the treebank."""
    for block in open(path, encoding='utf-8').read().strip().split('\n\n'):
        about = dict(re.findall(r'^# ([\w ]+?) = (.*)$', block, re.M))
        text, words, links, at, two = about['text'], {}, [], 0, None
        if genres and about['sent_id'].split('_')[1] not in genres:
            continue
        for r in (line.split('\t') for line in block.split('\n') if line[0] != '#'):
            if '-' in r[0]:                                                # "don't" is two words in one
                two = [*map(int, r[0].split('-')), text.find(r[1], at)]
                at = end = two[2] + len(r[1])
                continue
            if '.' in r[0]:
                continue
            i = int(r[0])
            if two and two[0] <= i <= two[1]:
                words[i] = min(two[2], end - 1), r[1], r[3], r[7]
                two[2] += len(r[1])
            else:
                words[i] = text.find(r[1], at), r[1], r[3], r[7]
                at = words[i][0] + len(r[1])
            links += [(x.split(':', 1)[0], x.split(':', 1)[1], i) for x in r[8].split('|') if r[8] != '_']
        if all(w[0] >= 0 for w in words.values()):
            yield text, words, [(int(h) if h.isdigit() else None, d, i) for h, d, i in links]


def gold(words, links):
    """{verb: (its subjects, its objects, who did it in a passive)}"""
    there = {h for h, d, _ in links if d == 'expl'}
    out = {i: (set(), set(), set()) for i, w in words.items() if w[2] == 'VERB' and w[3] not in OFF and i not in there}
    for h, d, i in links:
        k = 0 if d.startswith('nsubj') else 1 if d == 'obj' else 2 if d in ('obl:agent', 'obl:by') else None
        if h in out and k is not None:
            out[h][k].add(i)
    return out


def same_phrase(i, want, links):
    def one(d):
        return d.split(':')[0] in ONE_PHRASE or d == 'nmod:desc'
    return i in want or any(one(d) and (j == i and h in want or h == i and j in want and d.split(':')[0] in ('flat', 'appos')) for h, d, j in links)


def score(words, links, said):
    """said: {verb: (subject, object)}, in characters of the text. None is nobody."""
    def place(c):
        return next((i for i, w in words.items() if c is not None and w[0] <= c < w[0] + len(w[1])), None)
    said, c, wrong = {place(v): (place(s), place(o)) for v, (s, o) in said.items()}, collections.Counter(), []
    for v, (who, what, by) in gold(words, links).items():
        c['verbs'] += 1
        c['missed'] += v not in said
        s, o = said.get(v, (None, None))
        for name, got, want in (('subject', s, who), ('object', None if o in by else o, what)):           # "by the city" is right, and no object
            c[f'{name} there'] += bool(want)
            c[f'{name} said'] += got is not None and (bool(want) or name == 'object')        # a subject that the treebank doesn't give isn't judged
            right = got is not None and bool(want) and same_phrase(got, want, links)
            c[f'{name} right'] += right
            if want and not right or got is not None and not want and name == 'object':
                wrong.append((name, words[v][1], [words[i][1] for i in want], words[got][1] if got else None if v in said else 'missed'))
    return c, wrong


def tell(name, c):
    print(f"{name:10} verbs missed {c['missed']} of {c['verbs']}" + ''.join(
        f" | {x}s: found {c[f'{x} right'] / c[f'{x} there']:.1%} of {c[f'{x} there']}, right when said {c[f'{x} right'] / c[f'{x} said']:.1%}" for x in ('subject', 'object')))


def main():
    import spacy
    import torch

    from reader import Reader                                              # it knows where joined.py is
    import joined
    args = sys.argv[1:]
    genres = args[args.index('--genres') + 1].split(',') if '--genres' in args else None
    k, n = map(int, args[args.index('--part') + 1:args.index('--part') + 3]) if '--part' in args else (0, 1)
    rows = [r for r in load(args[0], genres) if gold(*r[1:])][k::n]
    net, nlp, total = Reader.load(), spacy.load('en_core_web_md'), collections.defaultdict(collections.Counter)
    for a in range(0, len(rows), 16):
        some = rows[a:a + 16]
        with torch.inference_mode():
            read = net([r[0] for r in some], 8)
        for (text, words, links), (t, acts, _), d in zip(some, read, nlp.pipe([r[0] for r in some]), strict=True):
            def at(doc, i):
                return doc[i].idx if isinstance(i, int) else None
            ours = {at(t.doc, v): (at(t.doc, s), at(t.doc, o)) for _, v, s, o, _, _ in acts}
            theirs = {at(d, v): (at(d, s), at(d, o)) for v, (s, o, _) in joined.truth(d).items()}
            for name, said in (('ours', ours), ('spaCy', theirs)):
                c, wrong = score(words, links, said)
                total[name] += c
                if name == 'ours' and '--show' in args:
                    print(*wrong, text, sep='\n   ')
    for name, c in total.items():
        tell(name, c)


if __name__ == '__main__':
    main()

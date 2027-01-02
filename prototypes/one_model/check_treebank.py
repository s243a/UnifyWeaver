#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Who did what to whom, from our reader and from spaCy, against sentences that people parsed.

BERT_DIR=... WNDB=... python check_treebank.py en_pud-ud-test.conllu [--genres bio,news] [--part 0 2] [--counts out.json] [--show]
python check_treebank.py --add out0.json out1.json

The treebank is in Universal Dependencies with enhanced links, so "ran and won" has a subject for both. Left out: verbs after "there",
adjectives made from verbs, and "is". The shares are over the treebank's verbs, so they don't show what a reader says about other
words: `tell` counts that on a line of its own. The words of one name count as one phrase, for both readers; `strict` wants the head itself.
"""
import collections
import hashlib
import json
import re
import sys

OFF = ('amod', 'compound', 'case', 'mark', 'fixed')
ONE_NAME = ('flat', 'goeswith', 'nmod:desc')                               # "Jean Monnet", "President Monnet"


def load(path, genres=None, dropped=None):
    """[(text, {place: (start, word, tag, relation)}, [(head, relation, place)])], with the places of the treebank.
    dropped: a list for the sentences whose words aren't found in their text."""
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
        elif dropped is not None:
            dropped.append(about['sent_id'])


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
    return i in want or any(d in ONE_NAME or d.split(':')[0] in ONE_NAME for h, d, j in links if j == i and h in want or h == i and j in want)


def score(words, links, said):
    """said: [(verb, subject, object)], in characters of the text. None is nobody."""
    def place(c):
        return next((i for i, w in words.items() if c is not None and w[0] <= c < w[0] + len(w[1])), None)
    want, c, by_verb, wrong = gold(words, links), collections.Counter(), {}, []
    for v, s, o in said:
        p = place(v)
        kind = 'nowhere' if p is None else 'twice' if p in by_verb else 'matched' if p in want else 'left out' if words[p][2] in ('VERB', 'AUX') else 'no verb'
        c[kind] += 1
        c['unplaced'] += sum(x is not None and place(x) is None for x in (s, o))                         # counts as said, and as wrong
        by_verb.setdefault(p, (s, o))
    for v, (who, what, by) in want.items():
        c['verbs'] += 1
        c['missed'] += v not in by_verb
        s, o = by_verb.get(v, (None, None))
        agent = o is not None and same_phrase(place(o), by, links) and bool(by)
        c['agent there'] += bool(by)
        c['agent right'] += agent
        c['subject, none there'] += s is not None and not who                                            # can't be judged
        for name, got, ok in (('subject', s, who), ('object', None if agent else o, what)):              # "by the city" is right, and no object
            c[f'{name} there'] += bool(ok)
            c[f'{name} said'] += got is not None and (bool(ok) or name == 'object')
            right = got is not None and bool(ok) and same_phrase(place(got), ok, links)
            c[f'{name} right'] += right
            c[f'{name} strict'] += got is not None and place(got) in ok
            if ok and not right or got is not None and not ok and name == 'object':
                wrong.append((name, words[v][1], [words[i][1] for i in ok], words[place(got)][1] if place(got) else None if v in by_verb else 'missed'))
    return c, wrong


def tell(name, c):
    print(f"{name:10} verbs missed {c['missed']} of {c['verbs']}" + ''.join(
        f" | {x}s: found {c[f'{x} right'] / c[f'{x} there']:.1%} of {c[f'{x} there']} (strict {c[f'{x} strict'] / c[f'{x} there']:.1%}), right when said {c[f'{x} right'] / c[f'{x} said']:.1%}"
        f" of {c[f'{x} said']}" for x in ('subject', 'object')))
    print(f"{'':10} actions said: {c['matched']} on these verbs, {c['left out']} on verbs left out, {c['no verb']} on no verb, {c['twice']} twice, {c['nowhere']} nowhere"
          f" | names nowhere {c['unplaced']} | a subject where the treebank has none {c['subject, none there']} | \"by\" found {c['agent right']} of {c['agent there']}")


def main():
    if sys.argv[1] == '--add':                                             # the --counts of the parts
        total = collections.defaultdict(collections.Counter)
        for p in sys.argv[2:]:
            for name, c in json.load(open(p)).items():
                total[name].update(c)
        return [tell(name, c) for name, c in total.items()]
    import spacy
    import torch

    from reader import Reader                                              # it knows where joined.py is
    import joined
    args = sys.argv[1:]
    genres = args[args.index('--genres') + 1].split(',') if '--genres' in args else None
    k, n = map(int, args[args.index('--part') + 1:args.index('--part') + 3]) if '--part' in args else (0, 1)
    dropped = []
    every = list(load(args[0], genres, dropped))
    rows = [r for r in every if gold(*r[1:])]
    print(f"{hashlib.sha256(open(args[0], 'rb').read()).hexdigest()} {args[0].split('/')[-1]}: {len(every) + len(dropped)} sentences, {len(dropped)} left out because"
          f" their words aren't in the text {dropped or ''}, {len(every) - len(rows)} because they have no verb that counts, {len(rows)} used, part {k} of {n}", flush=True)
    rows = rows[k::n]
    net, nlp, total = Reader.load(), spacy.load('en_core_web_md'), collections.defaultdict(collections.Counter)
    for a in range(0, len(rows), 16):
        some = rows[a:a + 16]
        with torch.inference_mode():
            read = net([r[0] for r in some], 8)
        for (text, words, links), (t, acts, _), d in zip(some, read, nlp.pipe([r[0] for r in some]), strict=True):
            def at(doc, i):
                return doc[i].idx if isinstance(i, int) else None
            ours = [(at(t.doc, v), at(t.doc, s), at(t.doc, o)) for _, v, s, o, _, _ in acts]
            theirs = [(at(d, v), at(d, s), at(d, o)) for v, (s, o, _) in joined.truth(d).items()]
            for name, said in (('ours', ours), ('spaCy', theirs)):
                c, wrong = score(words, links, said)
                total[name] += c
                if name == 'ours' and '--show' in args:
                    print(*wrong, text, sep='\n   ')
    if '--counts' in args:                                                 # to add up the parts
        json.dump(total, open(args[args.index('--counts') + 1], 'w'))
    for name, c in total.items():
        tell(name, c)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What a pronoun means, with the nouns from our rules or from spaCy's parser. BERT and the heads are the same.

python check_pronouns.py RELEVER_DIR [pronouns.json] [--show]      # no file: the 300 that the heads were trained and tested on
"""
import sys

import torch

from reader import Reader, fill                                             # first: it finds the folders
import features
import links


def load(relever, path):
    if path:
        return [r | {'text': r['text'][:int(r['chars'])]} for r in links.sample(relever, path)]
    return [r | {'text': r['text'][:int(r.get('chars', 9999))]} for r in features.items(relever)]


@torch.inference_mode()
def main():
    import spacy
    args = [a for a in sys.argv[1:] if a != '--show']
    rows = load(args[0], args[1] if len(args) > 1 else None)
    net, nlp = Reader.load(), spacy.load('en_core_web_md')
    seen = [net.look(r['text']) for r in rows]
    fill(seen)
    score = {'spaCy': [], 'our rules': []}
    size = {k: 0 for k in score}
    for r, t in zip(rows, seen):
        i, right = int(r['pronoun']), set(r['right'].split())
        d = nlp(r['text'])
        assert [w.text for w in d] == [w.text for w in t.doc], r['title']
        found = {'spaCy': [w.i for w in features.nouns_before(d, t.pieces, i)], 'our rules': net.nouns_before(t, i)}
        said = {}
        for name, n in found.items():
            q = net.pronoun_scores(t, i, n).softmax(0) if n else torch.zeros(0)
            good = torch.tensor([features.name(t.doc[x]) in right for x in n], dtype=torch.bool)
            best = int(q.argmax()) if n else None
            score[name].append((bool(n) and bool(good[best]), bool(good.any()), float(q[good].sum()), float(q[best]) if n else 0))
            size[name] += len(n)
            said[name] = t.doc[n[best]].text if n else None
        if '--show' in sys.argv and not (score['spaCy'][-1][0] and score['our rules'][-1][0]):
            print(f"{r['title']} | {t.doc[i].text} | right: {r['right']} | {said} | {t.doc[max(0, i - 40):i + 4].text}")
    for name, s in score.items():
        ok = [x for x in s if x[1]]
        loss = -sum(torch.tensor(x[2]).clamp(min=1e-6).log().item() for x in ok) / len(ok)
        print(f'{name:10} right {sum(x[0] for x in s)} of {len(s)} | right noun in the table {len(ok)} | {size[name] / len(s):.1f} nouns each | log loss where it is there {loss:.3f}')
        for lo, hi in ((0, .5), (.5, .8), (.8, 1.01)):
            x = [y[0] for y in s if lo <= y[3] < hi]
            print(f'    trust {lo} to {min(hi, 1)}: {sum(x)} of {len(x)}')


if __name__ == '__main__':
    main()

"""The five content words that go with each action, by BERT's attention and by plain nearness.

Attention is the mean over heads of layer 5, both ways. That layer told grammar partners apart best
in ../attention_links/related.py, and was fixed before this look.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../attention_links'))
import bert  # noqa: E402

CONTENT = {'NOUN', 'PROPN', 'VERB', 'ADJ'}
LAYER, TOP = 5, 5


def pieces(doc):
    """BERT's encoding of the sentence, and the pieces of each spaCy word."""
    e = bert.tokenizer().encode(doc.text)
    if len(e.ids) > 512:
        e.truncate(512)
    of = [[] for _ in doc]
    word = {c: t.i for t in doc for c in range(t.idx, t.idx + len(t))}
    for k, ((a, b), special) in enumerate(zip(e.offsets, e.special_tokens_mask)):
        if not special and a in word:
            of[word[a]].append(k)
    return e, of


def partners(doc, actions, side):
    """[(way, action, word)], and how strongly the searched name goes with an action in each way."""
    e, of = pieces(doc)
    a = bert.run([e.ids])[1][LAYER - 1][0].mean(0)

    def attention(i, j):
        if not of[i] or not of[j]:
            return 0.0
        one = lambda x, y: float(a[of[x]][:, of[y]].sum(1).mean())
        return (one(i, j) + one(j, i)) / 2
    ways = {'attention': attention, 'nearness': lambda i, j: 1 / abs(i - j)}
    out, link = [], {}
    for way, score in ways.items():
        link[way] = max((score(i, j) for i in actions for j in side if i != j), default=0.0)
        for i in set(actions):
            others = [t.i for t in doc if t.pos_ in CONTENT and t.i != i]
            out += [(way, i, j) for j in sorted(others, key=lambda j: (-score(i, j), j))[:TOP]]
    return out, link

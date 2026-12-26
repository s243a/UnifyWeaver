#!/usr/bin/env python3
"""How well does each way of scoring two words tell grammar partners from other words the same distance apart?

    BERT_DIR=... python3 related.py RELEVER_DIR OUT.json      # about 4 minutes on 4 cores

Exploratory. Content words only, in one sentence. A true pair is one word governing the other in spaCy's parse. It is
compared with the other pairs of the same sentence and the same distance, so closeness alone can't win. The figure is
the chance that the true pair scores higher (0.5 is a coin toss). Triples are subject, verb and object against the same
subject and verb with another noun of the sentence, scored by the mean of the three pairs.
"""
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import links

CONTENT = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}


def cosine(x):
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    return x @ x.swapaxes(-1, -2)


def scores(doc, encoding, words, hidden, attention):
    """name -> (layer, word, word), symmetric. Layer 0 is the input before any attention."""
    import torch

    import bert
    net = bert.model().bert.encoder.layer
    size, n = len(encoding.ids), len(words)
    mean = np.zeros((n, size))
    for i, w in enumerate(words):
        if w:
            mean[i, w] = 1 / len(w)
    both = lambda a: (a + a.swapaxes(-1, -2)) / 2
    out = collections.defaultdict(list)
    for layer, a in enumerate(attention):
        a = a[0]
        with torch.inference_mode():
            v = net[layer].attention.self.value(torch.tensor(hidden[layer][0])).numpy()
        v = v.reshape(size, 12, 64).transpose(1, 0, 2)
        out['attention'].append(both(links.by_word(a.mean(0), words)[:, :-1]))
        moved = (a * np.linalg.norm(v, axis=-1)[:, None]).mean(0)      # attention times the size of what it moves
        out['attention x value size'].append(both(links.by_word(moved, words)[:, :-1]))
        out['cosine of head outputs'].append(cosine(mean @ (a @ v)).mean(0))
    for h in hidden:
        out['cosine of word states'].append(cosine(mean @ h[0]))
    mask = bert.tokenizer().token_to_id('[MASK]')
    change = np.zeros((13, n, n))
    usable = [i for i, w in enumerate(words) if w and doc[i].pos_ in CONTENT]
    for start in range(0, len(usable), 16):
        part = usable[start:start + 16]
        ids = np.array([encoding.ids] * len(part))
        for row, j in enumerate(part):
            ids[row, words[j]] = mask
        for layer, h in enumerate(bert.run(ids)[0]):
            shift = np.linalg.norm(h - hidden[layer], axis=-1)         # (masked word, piece)
            change[layer][:, part] = mean @ shift.T
    out['sensitivity to masking'] = [both(c) for c in change]
    return out


def compare(item):
    doc, e, words, hidden, attention = links._read(item)
    s = scores(doc, e, words, hidden, attention)
    ok = [t for t in doc if words[t.i] and t.pos_ in CONTENT]
    partner = lambda a, b: a.head == b or b.head == a
    wins, plain = [], collections.defaultdict(list)
    for a in ok:
        for b in ok:
            if b.i <= a.i or a.sent != b.sent or not partner(a, b):
                continue
            rest = [(c.i, d.i) for c in ok for d in ok
                    if d.i - c.i == b.i - a.i and c.sent == a.sent and not partner(c, d)]
            if rest:
                wins.append(('pair', [(a.i, b.i)], [[r] for r in rest]))
    for v in ok:
        subject = [c for c in v.children if c.dep_ in ('nsubj', 'nsubjpass') and c in ok]
        objects = [c for c in v.children if c.dep_ == 'dobj' and c in ok]
        if v.pos_ == 'VERB' and subject and objects:
            a, b = subject[0], objects[0]
            other = [c for c in ok if c.sent == v.sent and c.pos_ in ('NOUN', 'PROPN') and c not in (a, b)
                     and not partner(c, v)]
            if other:
                near = min(other, key=lambda c: abs(abs(c.i - v.i) - abs(b.i - v.i)))
                trio = lambda o: [(a.i, v.i), (v.i, o.i), (a.i, o.i)]
                wins.append(('triple', trio(b), [trio(near)]))
    rows = []
    for kind, true, rest in wins:
        row = {}
        for name, layers in s.items():
            for layer, m in enumerate(layers):
                value = lambda pairs: np.mean([m[p] for p in pairs])
                t, r = value(true), np.array([value(x) for x in rest])
                row[f'{name}|{layer + (name.startswith(("attention", "cosine of head")))}'] = float((t > r).mean()
                                                                                                    + (t == r).mean() / 2)
        rows.append((kind, row))
    for layer, m in enumerate(s['cosine of word states']):
        idx = [t.i for t in ok]
        block = m[np.ix_(idx, idx)]
        plain[layer].append(float(block[~np.eye(len(idx), dtype=bool)].mean()))
    return rows, {k: v[0] for k, v in plain.items()}


def main(relever, target):
    items = links.sample(relever)
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(compare, items))
    result = {'paragraphs': len(items),
              'mean cosine of any two words, by layer': {k: round(float(np.mean([p[k] for _, p in out])), 3) for k in range(13)}}
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(items), (2000, len(items)))
    for kind in ('pair', 'triple'):
        groups = [[r for k, r in rows if k == kind] for rows, _ in out]
        count = np.array([len(g) for g in groups])
        table = {}
        for key in next(g[0] for g in groups if g):
            total = np.array([sum(r[key] for r in g) for g in groups])
            boot = total[draws].sum(1) / count[draws].sum(1)
            name, layer = key.split('|')
            table.setdefault(name, {})[layer] = [round(float(x), 3) for x in
                                                 (total.sum() / count.sum(), *np.percentile(boot, [2.5, 97.5]))]
        result[kind] = {'n': int(count.sum()), 'share right, 95% interval over paragraphs': table}
    with open(target, 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])

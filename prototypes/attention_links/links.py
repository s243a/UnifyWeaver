#!/usr/bin/env python3
"""What does each head link most strongly, and what is the plainest reason?  And who does a pronoun mean?

    BERT_DIR=... python3 links.py kinds RELEVER_DIR        # every word, every head
    BERT_DIR=... python3 links.py pronouns RELEVER_DIR     # 60 pronouns labelled in sample.json
    BERT_DIR=... python3 links.py verbs RELEVER_DIR        # a verb and the word right after it

An exploratory look at 84 paragraphs, not a planned test. A pick is right when its spelling is on the list of right
nouns, so this selects one noun token. It does not resolve whole mentions. Heads are numbered layer-head from 1, as in Clark et al.
"""
import collections
import glob
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NOT_LINKS = ('marker', 'punctuation', 'itself')


def pieces(doc, encoding):
    """The word pieces that belong to each spaCy token."""
    owner, out = {}, [[] for _ in doc]
    for t in doc:
        owner.update(dict.fromkeys(range(t.idx, t.idx + len(t)), t.i))
    for piece, (start, end) in enumerate(encoding.offsets):
        if end > start and start in owner:
            out[owner[start]].append(piece)
    return out


def by_word(a, words):
    """(..., pieces, pieces) -> (..., words, words + 1). Mean over the pieces looking, sum over the pieces looked at.

    The last column is [CLS] plus [SEP].
    """
    n, size = len(words), a.shape[-1]
    look, seen = np.zeros((n, size)), np.zeros((size, n + 1))
    for i, w in enumerate(words):
        if w:
            look[i, w], seen[w, i] = 1 / len(w), 1
    seen[0, n] = seen[size - 1, n] = 1
    return look @ a @ seen


def rollout(attentions):
    """Average the heads, add the residual link, scale rows to 1, multiply the layers (Abnar and Zuidema, 2020)."""
    size = attentions[0].shape[-1]
    total = np.eye(size)
    for a in attentions:
        m = np.eye(size) + a.mean(0)
        total = m / m.sum(1, keepdims=True) @ total
    return total


def reason(doc, i, j):
    """The first rule that fits a link from word i to word j, in this order. j == len(doc) is either marker token."""
    if j == len(doc):
        return 'marker'
    a, b = doc[i], doc[j]
    if i == j:
        return 'itself'
    if b.is_punct or b.is_space:
        return 'punctuation'
    if a.head == b or b.head == a:
        return 'grammar partner'
    if a.lemma_.lower() == b.lemma_.lower():
        return 'same word again'
    if abs(i - j) == 1:
        return 'neighbour'
    if a.head == b.head and a.sent == b.sent:
        return 'same phrase'
    content = not (a.is_stop or b.is_stop) and a.has_vector and b.has_vector
    if content and a.similarity(b) > .5:
        return 'similar meaning'
    return 'other, same sentence' if a.sent == b.sent else 'other, another sentence'


def _find(job):
    path, wanted = job
    with gzip.open(path, 'rt') as f:
        return {r['_id']: r['text'].strip().lstrip('. ') for r in map(json.loads, f) if r['_id'] in wanted}


def sample(relever, path=f'{HERE}/sample.json'):
    with open(path) as f:
        items = json.load(f)
    wanted, text = {r['id'] for r in items}, {}
    with ProcessPoolExecutor() as pool:
        for part in pool.map(_find, [(p, wanted) for p in glob.glob(f'{relever}/data/corpus/*.gz')]):
            text.update(part)
    return [r | {'text': text[r['id']]} for r in items]


def _read(item):
    import spacy

    import bert
    global NLP
    if 'NLP' not in globals():
        NLP = spacy.load('en_core_web_md')
    doc, e = NLP(item['text']), bert.tokenizer().encode(item['text'])
    return doc, e, pieces(doc, e), *(x for x in bert.run([e.ids]))


def kinds(item):
    """Counts of what each head's strongest target is, and what an even pick would give for the same words.

    An even pick chooses among the other words that are not punctuation. It is averaged over exactly the word and head
    pairs whose strongest target was such a word, so both columns describe the same cases.
    """
    doc, _, words, _, attention = _read(item)
    usable = [i for i, t in enumerate(doc) if words[i] and not (t.is_punct or t.is_space)]
    seen, even = collections.Counter(), collections.Counter()
    best = np.concatenate([by_word(layer[0].astype(float), words).argmax(-1) for layer in attention])
    for i in usable:
        why = [reason(doc, i, j) for j in range(len(doc) + 1)]
        got = collections.Counter(why[j] for j in best[:, i])
        seen.update(got)
        links, others = sum(v for k, v in got.items() if k not in NOT_LINKS), [j for j in usable if j != i]
        for j in others:
            even[why[j]] += links / len(others)
    return len(usable), seen, even


def verbs(item):
    """For a verb and the word right after it: the share of heads whose strongest other word, from the second, is the verb."""
    doc, _, words, _, attention = _read(item)
    a = np.concatenate([by_word(x[0].astype(float), words)[..., :-1] for x in attention])
    usable = np.array([bool(words[i]) and not (t.is_punct or t.is_space) for i, t in enumerate(doc)])
    a[:, :, ~usable] = 0
    a[:, range(len(doc)), range(len(doc))] = 0
    out = []
    for v, t in zip(doc, doc[1:]):
        if v.pos_ != 'VERB' or not (usable[v.i] and usable[t.i]):
            continue
        kind = ('particle' if t.dep_ == 'prt' else 'preposition' if t.dep_ in ('prep', 'agent') else 'other'
                ) if t.head == v else 'no grammar link' if v.head != t else None
        if kind:
            out.append((kind, f'{v.lower_} {t.lower_}', float((a[:, t.i].argmax(-1) == v.i).mean())))
    return out


def pronoun(item):
    import bert
    doc, e, words, hidden, attention = _read(item)
    i, right = item['pronoun'], set(item['right'].split())
    name = [t.lower_.split('[')[0] for t in doc]                   # "Emirates[citation" is one token
    nouns = [t.i for t in doc[:i] if words[t.i] and t.pos_ in ('NOUN', 'PROPN')
             and t.dep_ not in ('compound', 'amod', 'nmod')]
    good = np.array([name[j] in right for j in nouns])
    assert doc[i].is_alpha and good.any(), item
    a = np.stack([by_word(x[0].astype(float), words) for x in attention])[:, :, i][..., nouns]
    masked = np.array([e.ids] * len(nouns))
    for row, j in enumerate(nouns):
        masked[row, words[j]] = bert.tokenizer().token_to_id('[MASK]')
    at = words[i][0]
    change = np.linalg.norm(bert.run(masked)[0][-1][:, at] - hidden[-1][0, at], axis=1)
    order = np.arange(len(nouns))
    score = {'head 5-4': a[4, 3], 'head 10-2': a[9, 1], 'all heads, mean': a.mean((0, 1)), 'masking': change,
             'rollout': by_word(rollout([x[0] for x in attention]), words)[i][nouns],
             'nearest noun': order, 'first noun': -order}
    pick = {k: int(v.argmax()) for k, v in score.items()}
    return ({'title': item['title'], 'pronoun': doc[i].text, 'right': item['right'],
             'picks': {k: name[nouns[v]] for k, v in pick.items()}},
            {k: bool(good[v]) for k, v in pick.items()}, good.mean(), good[a.argmax(-1)])


def main(what, relever, *path):
    items = sample(relever, *path)
    with ProcessPoolExecutor(3) as pool:
        if what == 'kinds':
            out = list(pool.map(kinds, items))
            seen, even = (sum((r[k] for r in out), collections.Counter()) for k in (1, 2))
            total, links = sum(seen.values()), sum(v for k, v in seen.items() if k not in NOT_LINKS)
            assert np.isclose(sum(even.values()), links)
            print(f'{len(items)} paragraphs, {sum(r[0] for r in out)} words, 144 heads')
            for k in NOT_LINKS:
                print(f'{k:24s}{seen[k] / total:6.1%} of strongest targets')
            print(f"{'another word (a link)':24s}{links / total:6.1%}\nof the links:{'':20s}seen  even pick")
            for k, v in seen.most_common():
                if k not in NOT_LINKS:
                    print(f"  {k:24s}{v / links:9.1%}{even[k] / links:9.1%}")
        elif what == 'verbs':
            out = sorted((x for r in pool.map(verbs, items) for x in r), key=lambda x: -x[2])
            for kind in ('particle', 'preposition', 'other', 'no grammar link'):
                rows = [x for x in out if x[0] == kind]
                print(f'{kind:16s} n={len(rows):3d}  {np.mean([x[2] for x in rows]):.0%} of heads')
                if kind in ('particle', 'preposition'):
                    text = [f'{pair} {share:.0%}' for _, pair, share in rows]
                    print('   highest:', ', '.join(text[:8]), '\n   lowest:', ', '.join(text[-8:]))
        else:
            out = list(pool.map(pronoun, [r for r in items if 'right' in r]))
            for row, ok, _, _ in out:
                print(json.dumps(row, ensure_ascii=False), 'head 5-4', 'right' if ok['head 5-4'] else 'WRONG')
            print(len(out), {k: sum(r[1][k] for r in out) for k in out[0][1]},
                  f'even pick {len(out) * np.mean([r[2] for r in out]):.1f}')
            heads = sum(r[3].astype(int) for r in out)
            top = np.argsort(-heads, axis=None, kind='stable')[:5]
            print('best heads, picked after the fact',
                  [(f'{h // 12 + 1}-{h % 12 + 1}', int(heads.flat[h])) for h in top])


if __name__ == '__main__':
    main(*sys.argv[1:])

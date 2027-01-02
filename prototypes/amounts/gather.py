#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one draw of sentences. PLAN.md says which articles.

    python gather.py pin RELEVER_DIR from to                       run/source.json: the corpus files by hash, and the slice of articles
    python gather.py sentences RELEVER_DIR sentences.json          that slice, by ../missing_rules/sample.py, after checking the files
    python gather.py items sentences.json earlier.json items.json  one statement a sentence, counted at every step, and then 600 at random

earlier.json is from exclude.py.
"""
import collections
import importlib.util
import json
import random
import re
import sys

import arms
import exclude
import packets
import read
import statements

HERE = read.HERE


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/../{path}.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


source = sys.modules.setdefault('source', load('source', 'date_filter/source'))
source.SOURCE, LEFT_OUT = f'{HERE}/run/source.json', f'{HERE}/run/left_out.json'
SEED, AT_RANDOM, AT_ONCE = '2027 amounts', 600, 4000
HINT = re.compile(r'\d.*(?:m|km|mi|ft|ha|kg|lb|cm|mm|m²|²|met(?:er|re)s?|miles?|feet|foot|inch(?:es)?|acres?|hectares?|grams?|pounds?|tons?|tonnes?|lbs|m2|km2|yards?)\b')          # the same as in practice


def plain(text):
    return tuple(re.sub(r'[^a-z ]', ' ', text.lower()).split())


def runs(text):
    w = plain(text)
    return {w[i:i + 3] for i in range(len(w) - 2)}


def near(a, b):
    """Near copies, as PLAN.md says."""
    x, y = runs(a), runs(b)
    return plain(a) == plain(b) or len(x & y) >= .9 * len(x | y) > 0


def copies(new, old):
    """The places in new that are near copies of a text in old, or of an earlier one in new."""
    by_run, same, out = collections.defaultdict(list), collections.defaultdict(list), set()
    for i, t in enumerate(new):
        same[plain(t)].append(i)
        for g in runs(t):
            by_run[g].append(i)

    def like(text):
        mine = runs(text)
        shared = collections.Counter(i for g in mine for i in by_run.get(g, ()))
        return {*same.get(plain(text), ()), *(i for i, n in shared.items() if n >= .9 * len(mine) and near(text, new[i]))}
    for t in old:
        out |= like(t)
    for k, t in enumerate(new):
        out |= {i for i in like(t) if i > k}
    return out


def once(rows, articles, texts):
    """The rows whose text, article and id are new here, and whose article and text are in no earlier test."""
    out, there = [], set()
    for r in rows:
        mine = {('text', statements.digest(r['text'])), ('title', r['title']), ('id', r['id'])}
        if exclude.article(r['title']) not in articles and statements.digest(r['text']) not in texts and not mine & there:
            there |= mine
            out.append(r)
    return out


def made(row, doc, amounts, seed=SEED):
    """Everything about one statement but Prolog's answer, or None. What it says as converted can be None too."""
    x = statements.draw(doc, amounts, statements.rng(seed, doc.text))
    if x is None:
        return None
    parts = ({'id': row['id'], 'title': row['title'], 'text': statements.digest(doc.text), 'thing_word': doc[x['thing']].text}, x, seen_by_the_arms(x, amounts))
    out = {k: v for p in parts for k, v in p.items()}
    if len(out) != sum(map(len, parts)):
        raise ValueError('two things have the same name')
    return out


def seen_by_the_arms(x, amounts):
    """What the cheap arms get. Only the sentence, its amounts and the statement may matter, not which amount the number was drawn near."""
    return {'converted': statements.converted(x, amounts), **arms.sums(x, amounts)}


def gather(rows, nlp, articles, texts, seed=SEED):
    """(how many were left after each step, the statements)"""
    count = {'articles': len(rows)}
    rows = once(rows, articles, set(texts))
    count['new'] = len(rows)
    rows = [r for r in rows if 6 <= len(r['text'].split()) <= 60 and HINT.search(r['text'])]
    count['may give a size'] = len(rows)
    rows = [r for r in rows if not packets.MARKS.search(r['text'])]
    count['without a mark that Slack could change'] = len(rows)
    count.update({'give a size': 0, 'and have a thing and a number clear of every bound': 0, 'also after converting, for every ton': 0, 'and are no near copy': 0})
    out = []
    for k in range(0, len(rows), AT_ONCE):
        some = rows[k:k + AT_ONCE]
        docs = list(nlp.pipe([r['text'] for r in some], batch_size=128))
        kept = []
        for r, d, a in zip(some, docs, read.amounts(docs)):
            count['give a size'] += any(x[2] in statements.UNITS for x in a)
            x = made(r, d, a, seed)
            count['and have a thing and a number clear of every bound'] += x is not None
            if x and x['converted']:
                kept.append((d, x))
        said = read.answers([d for d, _ in kept], [(i, x['thing'], x['prop'], x['way'], x['n']) for i, (_, x) in enumerate(kept)])
        out += [{**x, 'prolog': answer, 'rule': rule} for (_, x), (answer, rule) in zip(kept, said)]
    count['also after converting, for every ton'] = len(out)
    gone = copies([x['sentence'] for x in out], texts.values())
    out = [x for i, x in enumerate(out) if i not in gone]
    count['and are no near copy'] = len(out)
    return count, out


def pick(rows, n=AT_RANDOM, seed=SEED):
    return [rows[i] for i in random.Random(seed).sample(range(len(rows)), min(n, len(rows)))]


def items(sentences, earlier, target):
    import spacy
    count, rows = gather(source.read(sentences), spacy.load('en_core_web_md'), set(source.read(LEFT_OUT)['articles']), source.read(earlier))
    with open(target, 'x') as f:
        json.dump({'count': count, 'items': pick(rows)}, f, ensure_ascii=False)
    print(json.dumps(count, indent=1))


if __name__ == '__main__':
    {'pin': source.pin, 'sentences': source.draw, 'items': items}[sys.argv[1]](*sys.argv[2:])

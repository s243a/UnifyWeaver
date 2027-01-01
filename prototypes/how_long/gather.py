#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one draw of sentences. PLAN.md says which articles.

    python gather.py pin RELEVER_DIR from to           run/source.json: the corpus files by hash, and the slice of articles
    python gather.py sentences RELEVER_DIR out.json    that slice, by ../missing_rules/sample.py, after checking the files
    python gather.py items sentences.json out.json     one statement a sentence, counted at every step, and then the two groups
"""
import json
import random
import re
import sys

import lengths
import statements

HERE = lengths.HERE
sys.modules.setdefault('statements', statements)
source = sys.modules.setdefault('source', lengths.load('source', 'date_filter/source'))          # ../date_filter/score_model.py asks for it by this name
source.SOURCE = f'{HERE}/run/source.json'
SEED, AT_RANDOM, MORE, AT_ONCE = '2027 how long', 600, 100, 4000
HINT = re.compile(r'\b(?:1\d{3}|20[0-2]\d)s?\b.*\b(?:1\d{3}|20[0-2]\d)\b|\b\d{4}[–—-]\d\d\b|\bfor\b.*\b(?:years?|decades?|months?|centur(?:y|ies))\b')          # the same as in practice
digest = statements.digest


def earlier():
    """Normalized digests of all texts that an earlier test or practice of this kind held."""
    out = {d for f in ('search_lists/run/seen_texts', 'date_filter/run/earlier_texts', 'how_long/run/practice_texts') for d in source.read(f'{HERE}/../{f}.json')}
    for f in ('date_filter/run/practice', 'date_filter/run/items', 'how_long/run/practice'):
        with open(f'{HERE}/../{f}.jsonl') as g:
            out |= {json.loads(x)['text'] for x in g}
    return out


def once(rows, seen):
    """The rows whose text, article and id are new here and whose text is in no earlier test."""
    out, there = [], set()
    for r in rows:
        mine = {('text', digest(r['text'])), ('title', r['title']), ('id', r['id'])}
        if digest(r['text']) not in seen and not mine & there:
            there |= mine
            out.append(r)
    return out


def gather(rows, nlp, seen, seed=SEED):
    """(how many were left after each step, the statements)"""
    count = {'articles': len(rows)}
    rows = once(rows, seen)
    count['new'] = len(rows)
    rows = [r for r in rows if 6 <= len(r['text'].split()) <= 60 and HINT.search(r['text'])]
    count['may give a length'] = len(rows)
    count.update({'give a length': 0, 'and have a clause': 0, 'and a number that is clear of every length': 0, 'lives left out': 0})
    out = []
    for k in range(0, len(rows), AT_ONCE):
        some = rows[k:k + AT_ONCE]
        docs = list(nlp.pipe([r['text'] for r in some], batch_size=128))
        every = lengths.lengths(docs)
        count['lives left out'] += int(lengths.run('lives', docs)[0][0])
        count['give a length'] += sum(map(bool, every))
        count['and have a clause'] += sum(bool(e and statements.clauses(d)) for d, e in zip(docs, every))
        kept = [(i, r, d, e, x) for i, (r, d, e) in enumerate(zip(some, docs, every)) if e for x in [statements.draw(d, e, statements.rng(seed, digest(d.text)))] if x]
        said = lengths.answers(docs, [(i, x['verb'], x['way'], x['years']) for i, _, _, _, x in kept])
        for (_, r, d, e, x), (answer, rule) in zip(kept, said):
            parts = ({'id': r['id'], 'title': r['title'], 'text': digest(d.text), 'verb_word': d[x['verb']].text}, x, statements.rivals(d, x['verb'], e, x['way'], x['years']), {'prolog': answer, 'rule': rule})
            out.append({k: v for p in parts for k, v in p.items()})
            if len(out[-1]) != sum(map(len, parts)):
                raise ValueError('two things have the same name')
    count['and a number that is clear of every length'] = len(out)
    count['lengths disagree about the statement'] = sum(x['differ'] for x in out)
    return count, out


def pick(rows, n=AT_RANDOM, more=MORE, seed=SEED):
    """At random among all, and then more of those whose lengths disagree. Nothing is put back."""
    r = random.Random(seed)
    first = r.sample(range(len(rows)), min(n, len(rows)))
    rest = [i for i, x in enumerate(rows) if x['differ'] and i not in set(first)]
    out = [{**rows[i], 'group': g} for g, some in (('random', first), ('more', r.sample(rest, min(more, len(rest))))) for i in some]
    r.shuffle(out)
    return out


def items(source_file, target):
    import spacy
    count, rows = gather(source.read(source_file), spacy.load('en_core_web_md'), earlier())
    out = pick(rows)
    with open(target, 'x') as f:
        json.dump({'count': count, 'items': out}, f, ensure_ascii=False)
    print(json.dumps(count, indent=1), *(f"{g}: {sum(x['group'] == g for x in out)}" for g in ('random', 'more')))


if __name__ == '__main__':
    {'pin': source.pin, 'sentences': source.draw, 'items': items}[sys.argv[1]](*sys.argv[2:])

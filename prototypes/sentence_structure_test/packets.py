#!/usr/bin/env python3
"""Make the blind packets and read them back.

    python3 packets.py roles  WORDS.json CAND_DIR OUT_DIR
    python3 packets.py judge  WORDS.json CAND_DIR ROLES_A ROLES_B OUT_DIR

roles: sentences that pass the word check, action words marked, no query shown, all queries mixed.
judge: the union of every arm's top 10 with its query, shuffled, with no arm or rank shown.
"""
import json
import os
import random
import sys

import arms
import manifest

SEED = manifest.SETTINGS['seed']
PARSER = 'en_core_web_md'  # better than the small one on development sentences
ARMS = ('encoder', 'words', 'word_order', 'gold', 'gold_promote', 'gold_demote', 'parsed',
        'shuffled')


def load(words_path, folder):
    """Every query of the test half must be there. Development may hold some of its queries."""
    words = arms.load_words(words_path)
    names = {f[:-len('.json')] for f in os.listdir(folder)}
    assert names <= set(words), names - set(words)
    assert names == set(words) or 'words_test' not in words_path, set(words) - names
    found = {e: json.load(open(f'{folder}/{e}.json')) for e in words if e in names}
    for e, f in found.items():
        ids, cosine = [r['id'] for r in f['top']], [r['cosine'] for r in f['top']]
        assert len(set(ids)) == len(ids) == min(manifest.SETTINGS['depth'], f['sentences']), e
        assert sorted(zip([-c for c in cosine], ids)) == list(zip([-c for c in cosine], ids)), e
        assert all(-1.0001 <= c <= 1.0001 for c in cosine), e
    return words, found


def role_items(words, found):
    items = [(e, row['id'], row['text']) for e in found for row in found[e]['top']
             if arms.has_words(words[e], row['text'])]
    random.Random(SEED).shuffle(items)
    return items


def marked(words, text):
    out, at = '', 0
    for k, (start, end, *_) in enumerate(arms.occurrences(words, text), 1):
        out += f'{text[at:start]}[[{k}:{text[start:end]}]]'
        at = end
    return out + text[at:]


def read_roles(path, words, items):
    """{(event, sentence id): roles per occurrence}. Fails on a missing or extra row."""
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            assert (r['n'], r['k']) not in rows, (path, r['n'], r['k'])
            assert set(r) == {'n', 'k', 'status', *arms.SLOTS}, r
            assert all(isinstance(r[s], str) for s in arms.SLOTS), r
            assert r['status'] in ('fact', 'planned', 'negated', 'unclear'), r
            rows[r['n'], r['k']] = r
    out = {}
    for n, (e, sid, text) in enumerate(items):
        count = len(arms.occurrences(words[e], text))
        out[e, sid] = [rows.pop((n, k)) for k in range(1, count + 1)]
    assert not rows, ('extra rows', list(rows)[:3])
    return out


def rankings(words, found, readings):
    """{event: {arm: [sentence id in order]}}"""
    import spacy
    import parse_roles
    nlp, result = spacy.load(PARSER), {}
    for e in found:
        rows, tier = found[e]['top'], {}
        for row in rows:
            text, gold, parsed = row['text'], [], []
            if arms.has_words(words[e], text):
                gold = [r[e, row['id']] for r in readings]
                parsed = parse_roles.parse(nlp, text, arms.occurrences(words[e], text))
            tier[row['id']] = arms.tiers(words[e], found[e]['query'], text, gold, parsed, SEED)
        # rows are already in cosine order and sorted() is stable.
        result[e] = {a: [r['id'] for r in sorted(rows, key=lambda r: -tier[r['id']][a])]
                     for a in ARMS}
    return result


def main(kind, words_path, folder, *rest):
    words, found = load(words_path, folder)
    items, target = role_items(words, found), rest[-1]
    os.makedirs(target, exist_ok=True)
    if kind == 'roles':
        with open(f'{target}/roles_blind.txt', 'w') as f:
            for n, (e, _, text) in enumerate(items):
                f.write(f'#{n} {marked(words[e], text)}\n\n')
        print(len(items), 'sentences,',
              sum(len(arms.occurrences(words[e], t)) for e, _, t in items), 'marks')
        return
    readings = [read_roles(p, words, items) for p in rest[:2]]
    order = rankings(words, found, readings)
    json.dump(order, open(f'{target}/rankings.json', 'w'))
    pool = sorted({(e, sid) for e in order for a in ARMS for sid in order[e][a][:10]})
    random.Random(SEED + 1).shuffle(pool)
    json.dump(pool, open(f'{target}/judge_key.json', 'w'))
    text = {(e, r['id']): r['text'] for e in found for r in found[e]['top']}
    with open(f'{target}/judge_blind.txt', 'w') as f:
        for n, (e, sid) in enumerate(pool):
            f.write(f"#{n} SEARCH: {found[e]['query']}\n{text[e, sid]}\n\n")
    print(len(pool), 'pairs to judge')


if __name__ == '__main__':
    main(*sys.argv[1:])

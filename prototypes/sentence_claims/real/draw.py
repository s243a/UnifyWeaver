"""Draw the sentences for the real-sentence test of the claims step.

    python3 -I draw.py GUM_FOLDER OUT.jsonl

Uses only GUM's own hand-made annotation (sentence type and Universal Dependencies), never
the claims rules, their word table or spaCy. Prints counts, no sentences.
"""
import collections
import glob
import json
import os
import random
import re
import sys

SEED = 20261227
GENRES = ('news', 'interview', 'academic', 'textbook')
A_DOCUMENT = {'ordinary': 1, 'scope': 2}   # sentences at most
ORDINARY, PER_KIND, SPARE = 60, 20, 4   # SPARE times as many are drawn, in order, as reserves
CLAUSES = {'root', 'conj', 'ccomp', 'xcomp', 'advcl', 'acl', 'parataxis', 'csubj'}
MODALS = {'may', 'might', 'could', 'would', 'should', 'must'}
KINDS = ('clause', 'infinitive', 'not', 'if or might')
THIRD = ('reworded', 'mixed up', 'outer')


def sentences(path):
    meta, rows = {}, []
    with open(path, encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        line = line.rstrip('\n')
        if line.startswith('#'):
            key, _, value = line[1:].partition(' = ')
            meta[key.strip()] = value
        elif line:
            rows.append(line.split('\t'))
        elif rows:
            yield dict(meta), [r for r in rows if r[0].isdigit()]
            for k in ('text', 's_type', 'sent_id'):
                meta.pop(k, None)
            rows = []


def targets(rows):
    """Events a statement can be asked about, by kind. 'any' holds them all."""
    below = collections.defaultdict(list)
    for r in rows:
        below[r[6]].append(r)
    out = collections.defaultdict(list)
    for r in rows:
        rel, kids = r[7].split(':')[0], below[r[0]]
        copula = any(k[7] == 'cop' for k in kids)
        if rel not in CLAUSES or not (r[3] == 'VERB' or copula):
            continue
        t = (int(r[0]), r[1])
        out['any'].append(t)
        if rel == 'ccomp':
            out['clause'].append(t)
        if rel == 'xcomp' and any(k[2] == 'to' and k[7] == 'mark' for k in kids):
            out['infinitive'].append(t)
        negative = [k for k in kids if 'Polarity=Neg' in k[5]] + [
            g for k in kids for g in below[k[0]] if k[7].split(':')[0] in ('nsubj', 'obj', 'obl')
            and g[2] == 'no' and g[7] == 'det']
        if negative:
            out['not'].append(t)
        if any(k[7] == 'aux' and k[1].lower() in MODALS for k in kids) or (
                rel == 'advcl' and any(k[7] == 'mark' and k[2] in ('if', 'unless') for k in kids)):
            out['if or might'].append(t)
    return out


def main(folder, out):
    draw, pool, seen = random.Random(SEED), [], collections.Counter()
    for genre in GENRES:
        for path in sorted(glob.glob(os.path.join(folder, 'dep', f'GUM_{genre}_*.conllu'))):
            doc = os.path.basename(path)[:-len('.conllu')]
            url = ''
            for meta, rows in sentences(path):
                url = meta.get('meta::sourceURL', url)
                if genre == 'textbook' and 'openstax.org' not in url:
                    continue
                text = meta['text']
                seen['all'] += 1
                if meta.get('s_type') != 'decl' or not re.search(r'[.]["”\')]*$', text):
                    continue
                if not 6 <= len(rows) <= 40:
                    continue
                t = targets(rows)
                if not t:
                    continue
                seen['usable'] += 1
                seen.update(k for k in KINDS if t[k])
                pool.append({'doc': doc, 'genre': genre, 'url': url, 'sent_id': meta['sent_id'],
                             'text': text, 'targets': t})
    draw.shuffle(pool)
    used, picked = set(), []

    def take(sample, kind, n):
        """n sentences and their reserves, with at most A_DOCUMENT from one document."""
        here = collections.Counter(p['doc'] for p in picked
                                   if p['sample'] == sample and p['rank'] < p['wanted'])
        got = 0
        for p in pool:
            if got == n * SPARE:
                break
            if p['sent_id'] in used or not p['targets'][kind] or (
                    here[p['doc']] >= A_DOCUMENT[sample]):
                continue
            if got < n:
                here[p['doc']] += 1
            used.add(p['sent_id'])
            where, word = draw.choice(p['targets'][kind])
            picked.append({k: p[k] for k in ('doc', 'genre', 'url', 'sent_id', 'text')}
                          | {'sample': sample, 'kind': kind, 'rank': got, 'wanted': n,
                             'verb': word, 'verb_at': where})
            got += 1
        assert got >= n, (sample, kind, got)

    for kind in KINDS:
        take('scope', kind, PER_KIND)
    take('ordinary', 'any', ORDINARY)
    for sample in ('scope', 'ordinary'):       # the third statement's type, in equal shares
        part = [p for p in picked if p['sample'] == sample]
        for i, p in enumerate(sorted(part, key=lambda p: (p['rank'], p['kind']))):
            p['third'] = THIRD[i % 3]
    with open(out, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + '\n' for p in picked)
    print(dict(seen))
    print(collections.Counter((p['sample'], p['kind'], p['rank'] < p['wanted']) for p in picked))
    print('documents', len({p['doc'] for p in pool}), collections.Counter(
        p['genre'] for p in picked if p['rank'] < p['wanted']))


if __name__ == '__main__':
    main(*sys.argv[1:])

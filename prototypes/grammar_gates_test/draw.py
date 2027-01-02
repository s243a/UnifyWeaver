#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Part A: which clauses are judged, and which verbs are held back together.

    python3 draw.py WORK        # WORK/words.jsonl and WORK/readings_*.jsonl -> items.json here, WORK/texts.json

Only hashes choose. items.json has no word of Wikipedia but the verbs' dictionary
forms and the kinds of the nouns; the texts stay in WORK. `stands_for` is how many
whole sentences of the corpus share the item's verb and shape, for each one drawn.

A reading whose verbs are all for practice is for practice, and one with none of them
is for the test. With some of each it is a *helper*: judged with the test, used in
training, never scored, and never seen during practice."""
import collections
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 'rule gates 1'
CAP = {'transitive': 4, 'passive': 4, 'motion': 12}     # clauses of one verb in one shape
CAP_TWO = 6                                             # readings with two verbs, by the first verb and shape
RECORD = ('paragraph', 'sentence_at', 'at', 'whole', 'sentence', 'clause', 'words', 'uses')
PRACTICE, FOLDS = 5, 8                                  # one verb in so many is for practice; the others in so many parts


def order(*what):
    return hashlib.sha256('|'.join((SEED, *map(str, what))).encode()).hexdigest()


def read(work):
    """Each clause with one complete reading, with its words."""
    found = {}
    for path in glob.glob(f'{work}/readings_*.jsonl'):
        for line in open(path):
            r = json.loads(line)
            found[r['row']] = r
    rows = [json.loads(x) for x in open(f'{work}/words.jsonl')]
    if sorted(found) != list(range(len(rows))):
        raise SystemExit('readings.pl has not read every clause')
    flow = collections.Counter({'clauses that the tagger let through': len(rows)})
    out = []
    for n, row in enumerate(rows):
        r = found[n]
        flow[f'the grammar: {r["status"]}, {r["trees"]} readings'] += 1
        if r['status'] == 'complete' and r['trees'] == 1:
            out.append({**row, 'uses': r['readings'][0]})
    return out, flow


def verbs(row):
    """Every verb of a reading, in the order of the clause."""
    places = sorted({v for u in row['uses'] for v in u['verbs']})
    return [row['words'][v] for v in places]


def group(row):
    """'one' where a single gated rule is used once and has a single verb."""
    return 'one' if len(row['uses']) == 1 and len(row['uses'][0]['verbs']) == 1 else 'two'


def shape(row):
    return '+'.join(u['rule'] for u in row['uses'])


def draw(rows, flow):
    """By hash, at most so many of each verb and shape, one from an article, and no near-copies."""
    taken, count, articles, copies = [], collections.Counter(), set(), set()
    for row in sorted(rows, key=lambda r: order('draw', r['paragraph'], r['sentence_at'] + r['at'])):
        said = verbs(row)
        if any(v['kind'] == 'unlisted' and not v['text'].endswith('ed') for v in said):
            flow['out: no English verb'] += 1
            continue
        key = shape(row), said[0]['lemma']
        cap = CAP.get(key[0], CAP_TWO) if group(row) == 'one' else CAP_TWO
        text = re.sub(r'\W+', ' ', row['clause'].lower())
        heads = key, tuple(row['words'][p[-1]]['lemma'] for u in row['uses'] for _, p in sorted(u['roles'].items()))
        if count[key] >= cap:
            flow['out: enough of this verb in this shape'] += 1
        elif row['article'] in articles:
            flow['out: another clause of the article is in'] += 1
        elif text in copies or heads in copies:
            flow['out: says nearly the same as another'] += 1
        else:
            count[key] += 1
            articles.add(row['article'])
            copies |= {text, heads}
            taken.append(row)
    return taken


def split(taken):
    """{verb: 'practice', or the number of its part}. A verb is in one place for
    every shape, and parts are fixed here, before any label."""
    every = sorted({v['lemma'] for r in taken for v in verbs(r)}, key=lambda v: order('verb', v))
    practice = len(every) // PRACTICE
    return {v: 'practice' if n < practice else (n - practice) % FOLDS for n, v in enumerate(every)}


def record(row):
    """What a judge sees comes from this and nothing else: {k: row[k]} for RECORD, hashed whole."""
    return hashlib.sha256(json.dumps({k: row[k] for k in RECORD}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def public(row):
    """What the repository has of a clause. packets.py makes it again from the
    private record, and both must be the same."""
    return {'id': f'{row["paragraph"]}:{row["sentence_at"]}+{row["at"]}+{len(row["clause"])}', 'record': record(row), 'whole': row['whole'], 'group': group(row),
            'uses': [{'rule': u['rule'], 'verbs': [[row['words'][v]['lemma'], row['words'][v]['kind']] for v in u['verbs']],
                      'types': [[role, row['words'][p[-1]]['type']] for role, p in sorted(u['roles'].items())]} for u in row['uses']]}


def item(row, where, stands_for):
    parts = [where[v['lemma']] for v in verbs(row)]
    part = 'practice' if set(parts) == {'practice'} else 'helper' if 'practice' in parts else 'test'
    return {**public(row), 'stands_for': stands_for, 'part': part, 'folds': sorted({p for p in parts if p != 'practice'})}


def main(work):
    rows, flow = read(work)
    key = lambda r: (shape(r), verbs(r)[0]['lemma'])
    everyday = collections.Counter(key(r) for r in rows if r['whole'])
    taken = draw(rows, flow)
    drawn = collections.Counter(map(key, taken))
    where = split(taken)
    items = [item(r, where, round(everyday[key(r)] / drawn[key(r)], 4)) for r in taken]
    for x in items:
        said = [v for u in x['uses'] for v, _ in u['verbs']]
        if (x['group'] == 'one') != (len(x['uses']) == len(said) == 1):
            raise SystemExit(f'{x["id"]} is in the wrong group')
        if x['part'] == 'test' and any(where[v] == 'practice' for v in said):
            raise SystemExit(f'{x["id"]} shares a verb with practice')
    flow['drawn'] = len(items)
    with open(f'{HERE}/items.json', 'w') as f:
        f.write('{"flow": ' + json.dumps(flow) + ',\n "items": [\n'
                + ',\n'.join(json.dumps(x) for x in items) + '\n]}\n')
    with open(f'{work}/texts.json', 'w') as f:
        json.dump([{k: r[k] for k in RECORD} for r in taken], f, ensure_ascii=False)
    for k, v in flow.items():
        print(f'{v:6} {k}')
    print(collections.Counter((x['part'], x['group']) for x in items), len(where), 'verbs')
    print(collections.Counter((x['part'], x['uses'][0]['rule']) for x in items if x['group'] == 'one'))
    print('verbs of the one-verb test readings:', len({x['uses'][0]['verbs'][0][0] for x in items if x['group'] == 'one' and x['part'] == 'test'}))


if __name__ == '__main__':
    main(sys.argv[1])

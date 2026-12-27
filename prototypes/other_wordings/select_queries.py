#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Pick the new searches from RELEVER's names and query texts alone: no passage and no label is read.

A query is kept when nothing of its relation family was opened before and spaCy types its named side as an
organisation, place, group or person. A family is the first word of the relation name without its ending. Families are
shuffled with a fixed seed, and each gives at most MOST queries.

    python3 select_queries.py RELEVER_DIR > searches.json
"""
import json
import os
import random
import re
import sys

import spacy

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, WANTED, MOST = 20261227, 100, 2
SIDES = {'ORG', 'GPE', 'NORP', 'PERSON'}


def family(relation):
    word = re.split(r'[_\W]+', relation.lower())[0]
    for a, b in (('ies', 'y'), ('ied', 'y'), ('sses', 'ss'), ('ing', ''), ('ed', ''), ('es', ''), ('s', '')):
        if word.endswith(a) and len(word) - len(a) > 2:
            word = word[:-len(a)] + b
            break
    return word.rstrip('e')


def pick(queries, opened, labels):
    """opened: ids whose families were read before. labels: query -> spaCy's types of its named side."""
    spent = {family(q['relation']) for q in queries if q['event_id'] in opened}
    groups = {}
    for q in queries:
        if family(q['relation']) not in spent and labels(q) & SIDES:
            groups.setdefault(family(q['relation']), []).append(q['event_id'])
    rng, out = random.Random(SEED), []
    names = sorted(groups)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(groups[name])
    for turn in range(MOST):                       # one query of every family before a second of any
        out += [groups[n][turn] for n in names if len(groups[n]) > turn]
    chosen = out[:WANTED]
    where = {e: n for n in names for e in groups[n]}
    return [{'event_id': e, 'family': where[e]} for e in sorted(chosen)], {n: len(g) for n, g in groups.items()}


def main(root):
    queries = json.load(open(f'{root}/data/queries/queries.json'))
    opened = set(json.load(open(f'{HERE}/opened.json')))
    opened |= {r['event_id'] for r in json.load(open(f'{HERE}/../sentence_structure_test/eligible_queries.json'))}
    nlp = spacy.load('en_core_web_sm')

    def labels(q):
        start = q['sentence'].find(q['constant_entity'])
        end = start + len(q['constant_entity'])
        return {e.label_ for e in nlp(q['sentence']).ents if start >= 0 and e.start_char < end and e.end_char > start}
    rows, sizes = pick(queries, opened, labels)
    print('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]')
    print(len(rows), 'queries,', len({r['family'] for r in rows}), 'families, out of', sum(sizes.values()), 'in',
          len(sizes), file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1])

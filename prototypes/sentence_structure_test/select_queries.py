#!/usr/bin/env python3
"""Pick the RELEVER queries whose relation could plausibly run the other way.

The rule reads only the relation name and the query sentence, never a passage or a label:
  1. the first word of the relation name is in VERBS, a one-way action both sides could do;
  2. spaCy types the anchor entity as ORG, GPE, NORP or PERSON.

A relation family is the first word of the relation name. Families opened while the rule was
being tried are development; the rest are the test half.

    python3 select_queries.py RELEVER_DIR > eligible_queries.json
"""
import json
import re
import sys

import spacy

VERBS = set("""supply provide export import source buy purchase procure acquire sell invest fund
finance sponsor lend loan license contract hire employ recruit advise train audit certify regulate
represent support own outsource award sue attack defend monitor criticize influence donate govern
sanction insure host""".split())
IRREGULAR = {
    'supplies': 'supply', 'supplied': 'supply', 'sources': 'source', 'sourced': 'source',
    'finances': 'finance', 'licenses': 'license', 'provides': 'provide', 'procures': 'procure',
    'acquires': 'acquire', 'purchases': 'purchase', 'hires': 'hire', 'advises': 'advise',
    'certifies': 'certify', 'regulates': 'regulate', 'criticizes': 'criticize',
    'influences': 'influence', 'donates': 'donate', 'insures': 'insure', 'outsources': 'outsource'}
SIDES = {'ORG', 'GPE', 'NORP', 'PERSON'}
DEVELOPMENT = {'export', 'provide', 'source', 'supply', 'support'}


def action(relation):
    word = re.split(r'[_\W]+', relation.lower())[0]
    if word in IRREGULAR:
        return IRREGULAR[word]
    for suffix in ('ing', 'ed', 'es', 's'):
        if word.endswith(suffix) and word[:-len(suffix)] in VERBS:
            return word[:-len(suffix)]
    return word


def main(root):
    queries = json.load(open(f'{root}/data/queries/queries.json'))
    nlp = spacy.load('en_core_web_sm')
    rows = []
    for q in queries:
        verb = action(q['relation'])
        if verb not in VERBS:
            continue
        start = q['sentence'].find(q['constant_entity'])
        end = start + len(q['constant_entity'])
        labels = {e.label_ for e in nlp(q['sentence']).ents
                  if start >= 0 and e.start_char < end and e.end_char > start}
        if labels & SIDES:
            rows.append({'event_id': q['event_id'], 'action': verb,
                         'half': 'development' if verb in DEVELOPMENT else 'test'})
    rows.sort(key=lambda r: r['event_id'])
    print('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]')


if __name__ == '__main__':
    main(sys.argv[1])

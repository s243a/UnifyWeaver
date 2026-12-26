#!/usr/bin/env python3
"""Print the trial numbers quoted in the G2 test plan from trial_codes.csv."""
import collections
import csv
import pathlib

rows = list(csv.DictReader(open(pathlib.Path(__file__).with_name('trial_codes.csv'))))
WRONG_STRUCTURE = set('RBN')


def both(row, codes):
    return row['reader_a'] in codes and row['reader_b'] in codes


queries = {r['query'] for r in rows}
with_mistake = {r['query'] for r in rows if both(r, WRONG_STRUCTURE)}
reversed_by_query = collections.Counter(r['query'] for r in rows if both(r, {'R'}))
print('sentences', len(rows), 'queries', len(queries))
print('same code', sum(r['reader_a'] == r['reader_b'] for r in rows))
print('same on right or not', sum((r['reader_a'] == 'S') == (r['reader_b'] == 'S') for r in rows))
print('right, both', sum(both(r, {'S'}) for r in rows))
print('  of those in a paragraph RELEVER marks right',
      sum(both(r, {'S'}) and r['paragraph_label'] == '1' for r in rows))
print('wrong structure, both', sum(both(r, WRONG_STRUCTURE) for r in rows))
print('  reversed, both', sum(reversed_by_query.values()), 'largest query', max(reversed_by_query.values()))
print('queries with no structure mistake', len(queries - with_mistake))

#!/usr/bin/env python3
"""Where every rule failed: do suggestions by attention find the good sentences, and does checking help?

python suggestions.py ANSWERS.jsonl
"""
import math
import sys

from shares import read, right_first


def ahead(rows, way):
    """How often a right sentence has the stronger link, over all pairs. A tie counts half."""
    yes, no = ([r['link'][way] for r in rows if r['label'] == lab] for lab in ('yes', 'no'))
    return sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no)) if yes and no else math.nan


def main():
    rows = [r for r in read(sys.argv[1]) if r['answer'] == 'unknown' and r['label'] in ('yes', 'no')]
    right = sum(r['label'] == 'yes' for r in rows)
    print(f'{len(rows)} sentences without an answer, {right} right ({right / len(rows):.0%})')
    print(f"{'suggested by':28}{'right':>6}{'wrong':>6}{'share right':>13}")
    for way in ('attention', 'nearness'):
        for name, keep in (('', ('plain', 'checked')), (' and checked', ('checked',))):
            got = [r['label'] for r in rows if r[way] in keep]
            y = got.count('yes')
            print(f"{way + name:28}{y:6}{len(got) - y:6}{y / len(got) if got else math.nan:13.0%}")
    for way in ('attention', 'nearness'):
        won, n = right_first(rows, lambda r: r['link'][way])
        print(f'{way}: right one has the stronger link {ahead(rows, way):.2f} of all pairs, '
              f'{won:.2f} of {n} in the same search')


if __name__ == '__main__':
    main()

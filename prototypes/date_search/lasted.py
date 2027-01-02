#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Does the language model work out how long something lasted?      MNLI_DIR=... python3 lasted.py ITEMS.json ...

ITEMS are used sentences of ../date_filter, outside the repository, with a clause for each. Taken are those with "from YEAR to YEAR" and no other
year, at least four years apart. Each gives four statements: more than half as long, more than twice as long, less than twice, less than half.
Nobody checked that the clause is about the event with the span, so these are built statements, not judged ones."""
import json
import os
import re
import sys

sys.path.insert(0, f'{os.path.dirname(os.path.abspath(__file__))}/../other_wordings')
SPAN = re.compile(r'\bfrom (1[0-9]{3}|20[0-2][0-9]) (?:to|until|through) (1[0-9]{3}|20[0-2][0-9])\b')
YEAR = re.compile(r'\b(?:1[0-9]{3}|20[0-2][0-9])\b')


def statements(rows):
    done = set()
    for x in rows:
        s, spans = x['sentence'], SPAN.findall(x['sentence'])
        n = int(spans[0][1]) - int(spans[0][0]) if len(spans) == 1 else 0
        if n < 4 or len(set(YEAR.findall(s))) != 2 or s in done:
            continue
        done.add(s)
        yield from ((s, f"{x['clause']} for {word} than {years} years.", right) for word, years, right in (('more', n // 2, True), ('more', 2 * n, False), ('less', 2 * n, True), ('less', n // 2, False)))


def main():
    import torch
    import wording
    torch.set_num_threads(4)
    rows = []
    for p in sys.argv[1:]:
        with open(p) as f:
            x = json.load(f)
        rows += x['items'] if isinstance(x, dict) else x
    some = list(statements(rows))
    said = wording.Entail(os.environ['MNLI_DIR'])([j[:2] for j in some])
    print(len(some) // 4, 'sentences')
    for i, name in enumerate(('more, fits', 'more, too long', 'less, fits', 'less, too short')):
        print(f'{name:15} accepted {sum(v > 0 for v in said[i::4])} of {len(said[i::4])}')


if __name__ == '__main__':
    main()

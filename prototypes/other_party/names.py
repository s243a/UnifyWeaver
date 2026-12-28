#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What Wikipedia says a name is: the noun after "is a" in the article's first sentence.

    python3 -I names.py RELEVER_DIR NAMES.json      # {name: [noun of the article with just that title or "", nouns of others]}

"Goldman Sachs is an American multinational investment bank" gives goldman sachs: bank. NAMES.json is made from
the articles and stays outside the repository.
"""
import collections
import glob
import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

IS_A = re.compile(r'\b(?:is|was|are|were)\s+(?:(?:also|currently|formerly|once|originally|now|still)\s+)?(?:an?|the|one of the)\s+', re.I)
# The noun phrase ends here.
END = re.compile(r'\s*(?:[,.;:(\[–—]|\b(?:' + '|'.join(
    'that which who whose whom where when in of for based headquartered located founded from to on at with by as owned operated established formed '
    'between under near known created used is was has had serving playing consisting within during currently formerly since born designed published developed '
    'released held made written produced directed led named called situated providing specializing specialising'.split()) + r')\b)', re.I)
INSIDE = re.compile(r'\([^()]*\)')
DOTS = re.compile(r'\b(Inc|Co|Corp|Ltd|U\.S|St|Dr|Jr|Sr|plc|S\.A|N\.V)\.')
LEGAL = re.compile(r'(,? (inc|incorporated|corp|corporation|company|co|ltd|limited|llc|plc|ag|se|sa|s\.a|nv|n\.v|gmbh|group|holdings))+\.?$')
INITIALS = re.compile(r'\((?:the )?([A-Z][A-Za-z&]{1,9})\b')
SHORT = re.compile(r'(?:known|referred to|branded|stylized) (?:simply |commonly |also )*as (?:simply |the )?([A-Z][\w&\'.-]*(?: [A-Z][\w&\'.-]*){0,3})')


def plain(name):
    """The name as it is looked up: lower case, no "the" in front, no "Inc." behind."""
    name = re.sub(r"(’s|'s)$", '', name.strip().lower())
    return LEGAL.sub('', re.sub(r'^the ', '', name)) or name


def article(title, text):
    """(noun, short names) from a passage that opens an article, else None."""
    start = text[len(title):].lstrip()[:420]
    m = IS_A.search(start)
    if not m or m.start() > 260 or not start[:1].isalnum():
        return None
    before = start[:m.start()]
    if '. ' in DOTS.sub('', INSIDE.sub('', before)) or plain(title.split(' (')[0]).split()[0] not in before.lower():
        return None
    phrase = start[m.end():]
    cut = END.search(phrase)
    words = (phrase[:cut.start()] if cut else phrase).split()
    if not words:
        return None
    short, big = SHORT.findall(before), [w[0] for w in re.findall(r'[A-Z]\w*', title)]
    inside = INITIALS.search(before)
    if inside and len(big) > 1 and [c for c in inside[1] if c.isupper()] == big:      # "National Aeronautics and Space Administration (NASA)"
        short.append(inside[1])
    return re.sub(r'\W+$', '', words[-1].lower()), short


def read(path):
    out = []
    for r in map(json.loads, gzip.open(path, 'rt')):
        got = article(r['title'], r['text'])
        if got:
            out.append((r['title'], *got))
    return out


def main(folder, target):
    own, other = {}, collections.defaultdict(dict)           # {name: noun}, {name: {article: noun}}
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(read, sorted(glob.glob(f'{folder}/data/corpus/*.gz'))):
            for title, noun, short in rows:
                bare, _, inside = title.partition(' (')
                if inside:                                   # "Amazon (company)" says it in the title
                    noun = inside.rstrip(')').split()[-1].lower()
                elif plain(title) == title.lower():
                    own.setdefault(title.lower(), noun)
                    short = [n for n in short if plain(n) != title.lower()]
                for name in {plain(bare), *map(plain, short)}:
                    if inside or name != title.lower():
                        other[name].setdefault(title, noun)
    names = {n: [own.get(n, ''), *sorted(set(other[n].values()))] for n in sorted({*own, *other})}
    json.dump(names, open(target, 'w'), ensure_ascii=False, indent=0)
    print(len(names), 'names')


if __name__ == '__main__':
    main(*sys.argv[1:])

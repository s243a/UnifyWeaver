#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Searches that name a period, made from search lists whose sentences were already judged for who did what.

    python3 questions.py practice OUT.json CAND_DIR       # from the lists of ../search_lists
    python3 questions.py test     OUT.json CAND_DIR ...   # from the lists of the tests before it

"countries that Japan occupied" becomes "countries that Japan occupied before 1943". A list gets a question if a sentence that is right
without the period holds a year. The period is drawn near one of the years of such a sentence, whichever event the year belongs to.
No arm's answer is looked at. OUT holds text of Wikipedia, so it stays outside the repository."""
import collections
import glob
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../search_lists')
import list_arms as lists  # noqa: E402  (first: it loads the older scripts in their order)

sys.path.insert(0, f'{HERE}/../who_did_what')
import relations  # noqa: E402

relations.TEST = {**relations.TEST, **lists.seek.actions()}

periods, periods_read = lists.seek.load('periods_of_searches', 'date_filter/statements'), lists.seek.load('dates_of_searches', 'date_filter/read')
periods.read = periods_read                                                # an older script goes by the name "read" too

YEAR = re.compile(r'\b(1[0-9]{3}|20[0-2][0-9])s?\b')
SEED, EACH, LAST = 20270301, {'practice': 2, 'test': 1}, 2026
OLDER = ('who_did_what/practice', 'who_did_what/test', 'noun_rules/pairs', 'rule_gates/pairs', 'related_words/pairs', 'fuller_frames/pairs', 'more_frames/pairs')
read, HOME = lists.seek.read, f'{HERE}/../search_lists'


def to_come(when):
    return any(int(y) + when.startswith('after') > LAST for y in re.findall(r'\d{4}', when))


def practice():
    votes, model = read(f'{HOME}/run/votes.json'), read(f'{HOME}/run/model.json')
    said = lists.judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC'))
    return {p['id']: p for p in read(f'{HOME}/pairs.json')}, [{'pair': p, 'sentence': s, 'model': model[f'{p} {s}'], 'label': a} for (p, s), a in said.items()]


def test():
    return {p['id']: p for f in OLDER for p in read(f'{HERE}/../{f}.json')}, lists.practice()


def questions(which, folders):
    pairs, rows = {'practice': practice, 'test': test}[which]()
    text, cosine, by = {}, {}, collections.defaultdict(list)
    for f in folders:
        for p in glob.glob(f'{f}/*.json'):
            name = os.path.basename(p)[:-5]
            if name in pairs:
                for r in read(p)['top']:
                    text[name, r['id']], cosine[name, r['id']] = r['text'], r['cosine']
    for r in rows:
        by[r['pair']].append(r)
    for p in sorted(by):
        said = relations.statements(pairs[p]['relation'], pairs[p]['x'])
        for w in lists.WAYS:
            mine = sorted((r for r in by[p] if (p, r['sentence']) in text), key=lambda r: r['sentence'])
            years = [int(y) for r in mine if r['label'][w] == 'yes' for y in [YEAR.findall(text[p, r['sentence']])] if y for y in [random.Random(f"{SEED}|{p}|{w}|{r['sentence']}").choice(y)]]
            if not years:
                continue
            for n in range(EACH[which]):
                r = random.Random(f'{SEED}|{p}|{w}|{n}')
                when, a, b = periods.period(r.choice(years), r)
                while which == 'test' and to_come(when):
                    when, a, b = periods.period(r.choice(years), r)
                if to_come(when):                                          # the practice was judged before this was noticed, so there it is dropped
                    continue
                yield {'id': f'{p} {w} {n}', 'pair': p, 'relation': pairs[p]['relation'], 'x': pairs[p]['x'], 'anchor': pairs[p]['anchor'], 'way': w, 'plain': said[w], 'when': when,
                       'statement': f'{said[w][:-1]} {when}.', 'from': a, 'to': b,
                       'list': [{'id': s['sentence'], 'text': text[p, s['sentence']], 'cosine': cosine[p, s['sentence']], 'model': s['model'], 'right': s['label'][w]} for s in mine]}


def main():
    which, target, *folders = sys.argv[1:]
    out = list(questions(which, folders))
    with open(target, 'w') as f:
        json.dump(out, f, indent=0, ensure_ascii=False)
    rows = [s for q in out for s in q['list']]
    right = [s for s in rows if s['right'] == 'yes']
    print(len(out), 'questions,', len({q['pair'] + q['way'] for q in out}), 'searches,', len({q['x'] for q in out}), 'names,', len(rows), 'sentences in their lists,', collections.Counter(len(q['list']) for q in out).most_common(3))
    print('right without the period:', len(right), '; years in them:', sorted(collections.Counter(min(3, len(set(YEAR.findall(s['text'])))) for s in right).items()))


if __name__ == '__main__':
    main()

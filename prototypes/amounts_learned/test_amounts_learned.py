# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python -m pytest test_amounts_learned.py      # made-up sentences. Needs swipl, and spaCy's en_core_web_md for the last test."""
import os
import shutil
import sys
from types import SimpleNamespace as Word

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../amounts')
import read  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(read, 'HERE', HERE)


def tree(text):
    """"tower/noun/nsubj/5 ...": a sentence with its links given by hand. The last number is the place of the word above."""
    words = [w.rsplit('/', 3) for w in text.split()]
    return [Word(i=i, lower_=w, pos_=p, dep_=d, head=Word(i=int(h))) for i, (w, p, d, h) in enumerate(words)]


def owners(*docs):
    got = [set() for _ in docs]
    for k, _, who, prop, _, _, rule in read.run('owners', docs):
        got[int(k)].add((who, prop, rule))
    return got


def ask(doc, who, prop, way, n):
    return read.answers([doc], [(0, next(t.i for t in doc if t.lower_ == who), prop, way, n)])[0]


INSULATION = tree('the/det/det/1 pipe/noun/nsubj/8 (/punct/punct/1 5/num/nummod/4 mm/propn/nmod/6 thick/adj/amod/6 insulation/noun/appos/1 )/punct/punct/1 is/aux/root/8 long/adj/acomp/8')
BOLTS = tree('a/det/det/1 box/noun/nsubj/11 of/adp/prep/1 bolts/noun/pobj/2 (/punct/punct/6 5/num/nummod/6 mm/noun/appos/3 in/adp/prep/6 diameter/noun/pobj/7 )/punct/punct/6 was/aux/aux/11 sold/verb/root/11')
SAND = tree('the/det/det/1 sand/noun/nsubj/7 (/punct/punct/5 1/num/nummod/4 mm/noun/npadvmod/5 thick/adj/appos/1 )/punct/punct/1 covers/verb/root/7 it/pron/dobj/7')
OPEN = tree('the/det/det/1 sand/noun/nsubj/6 (/punct/punct/5 1/num/nummod/4 mm/noun/npadvmod/5 thick/adj/appos/1 covers/verb/root/6 it/pron/dobj/6')
BASE = tree('the/det/det/1 mast/noun/nsubj/2 has/verb/root/2 a/det/det/5 base/noun/compound/5 diameter/noun/dobj/2 of/adp/prep/5 5/num/nummod/8 m/noun/pobj/6')
DUG = tree('the/det/det/1 workers/noun/nsubj/2 dug/verb/root/2 with/adp/prep/2 a/det/det/5 depth/noun/pobj/3 of/adp/prep/5 12/num/nummod/8 m/noun/pobj/6')
BUILT = tree('the/det/det/1 pit/noun/nsubjpass/3 was/aux/auxpass/3 dug/verb/root/3 with/adp/prep/3 a/det/det/6 depth/noun/pobj/4 of/adp/prep/6 12/num/nummod/9 m/noun/pobj/7')
TWICE = tree('the/det/det/1 tower/noun/nsubj/7 (/punct/punct/1 5/num/nummod/4 m/noun/npadvmod/5 tall/adj/amod/1 )/punct/punct/1 is/aux/root/7 20/num/nummod/9 m/noun/npadvmod/10 tall/adj/acomp/7')
WRECK = tree('the/det/det/1 wreck/noun/nsubj/2 lies/verb/root/2 at/adp/prep/2 a/det/det/5 depth/noun/pobj/3 of/adp/prep/5 30/num/nummod/8 m/noun/pobj/6')


def test_owners_on_given_links():
    got = owners(INSULATION, BOLTS, SAND, OPEN, BASE, DUG, BUILT)
    assert got == [{('insulation', 'width', 'noun')},                      # not the pipe
                   {('bolts', 'diameter', 'above')},                       # not the box
                   {('sand', 'width', 'bracket'), ('sand', 'width', 'above')},
                   {('sand', 'width', 'above')},                           # the bracket never closes
                   {('base', 'diameter', 'front')},                        # not the mast
                   set(),                                                  # not the workers
                   {('pit', 'depth', 'subject')}]


def test_known_limit_a_verb_of_size_takes_a_place_too():
    """"Lies at a depth of 30 m" says where the wreck is. The rules call it the wreck's depth."""
    assert owners(WRECK) == [{('wreck', 'depth', 'subject')}]


def test_two_sizes_that_disagree_are_a_conflict():
    assert ask(TWICE, 'tower', 'height', 'more', 10) == ('unknown', 'conflict')
    assert ask(TWICE, 'tower', 'height', 'more', 3)[0] == 'yes'
    assert ask(TWICE, 'tower', 'height', 'less', 30)[0] == 'yes'


def wall(*before):
    """"The wall is ... 5 m tall", with these words before the unit."""
    n = len(before)
    return tree('the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 ' + ' '.join(f'{w}/x/quantmod/{3 + n}' for w in before) + f' m/noun/npadvmod/{4 + n} tall/adj/acomp/2')


@pytest.mark.parametrize('before, more_than_5, less_than_5, more_than_4, less_than_6', [
    (['>', '5'], 'yes', 'no', 'yes', 'unknown'),
    (['>5'], 'yes', 'no', 'yes', 'unknown'),
    (['≥', '5'], 'unknown', 'unknown', 'yes', 'unknown'),
    (['at', 'least', '5'], 'unknown', 'unknown', 'yes', 'unknown'),
    (['<', '5'], 'no', 'yes', 'unknown', 'yes'),
    (['<5'], 'no', 'yes', 'unknown', 'yes'),
    (['≤', '5'], 'unknown', 'unknown', 'unknown', 'yes'),
    (['up', 'to', '5'], 'unknown', 'unknown', 'unknown', 'yes'),
    (['∼', '5'], 'unknown', 'unknown', 'yes', 'yes'),
    (['∼5'], 'unknown', 'unknown', 'yes', 'yes'),
    (['5'], 'unknown', 'unknown', 'yes', 'yes'),
])
def test_bounds(before, more_than_5, less_than_5, more_than_4, less_than_6):
    d = wall(*before)
    i = 1
    asked = [(0, i, 'height', 'more', 5), (0, i, 'height', 'less', 5), (0, i, 'height', 'more', 4), (0, i, 'height', 'less', 6)]
    assert [a for a, _ in read.answers([d], asked)] == [more_than_5, less_than_5, more_than_4, less_than_6]


def test_units():
    dot = tree('the/det/det/1 wall/noun/nsubj/2 has/verb/root/2 a/det/det/4 height/noun/dobj/2 of/adp/prep/4 5/num/nummod/7 m./noun/pobj/5')
    square = tree('the/det/det/1 wall/noun/nsubj/2 has/verb/root/2 an/det/det/4 area/noun/dobj/2 of/adp/prep/4 5/num/nummod/8 square/adj/amod/8 m./noun/pobj/5')
    speed = tree('the/det/det/1 wall/noun/nsubj/2 has/verb/root/2 a/det/det/4 height/noun/dobj/2 of/adp/prep/4 5/num/nummod/7 m/noun/pobj/5 //sym/punct/7 s/noun/pobj/5')
    assert [[a[2] for a in d] for d in read.amounts([dot, square, speed])] == [['length'], ['area'], []]


def test_with_the_links_that_spacy_gives():
    spacy = pytest.importorskip('spacy')
    pytest.importorskip('en_core_web_md')
    want = {
        'The team recovered sediments to a depth of 12 m.': set(),
        'The workers dug with a depth of 12 m.': set(),
        'The mast was latticed with a weight of 10 tons.': {('mast', 'weight', 'subject')},
        'The pipe (5 mm thick insulation) is long.': {('insulation', 'width', 'noun')},
        'A box of bolts (5 mm in diameter) was sold.': set(),               # spaCy's links lead to the box, and the bolts stand beside it
        'A layer of sand (1 mm thick) covers the floor.': set(),            # the same form, so this one is given up too
        'The tower is ∼20 m tall.': {('tower', 'height', 'subject')},
        'The tube has a diameter of 5 cm.': {('tube', 'diameter', 'subject')},
    }
    docs = list(spacy.load('en_core_web_md').pipe(want))
    assert dict(zip(want, owners(*docs))) == want
    asked = [(6, 1, 'height', 'more', 15), (6, 1, 'height', 'more', 20), (7, 1, 'diameter', 'less', .04), (0, 1, 'depth', 'more', 5)]
    assert read.answers(docs, asked) == [('yes', 'subject'), ('unknown', 'subject'), ('no', 'subject'), ('unknown', 'none')]

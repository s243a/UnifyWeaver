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
    (['≥', '5'], 'unknown', 'no', 'yes', 'unknown'),
    (['at', 'least', '5'], 'unknown', 'no', 'yes', 'unknown'),
    (['<', '5'], 'no', 'yes', 'unknown', 'yes'),
    (['<5'], 'no', 'yes', 'unknown', 'yes'),
    (['>=5'], 'unknown', 'no', 'yes', 'unknown'),
    (['>=', '5'], 'unknown', 'no', 'yes', 'unknown'),
    (['<=5'], 'no', 'unknown', 'unknown', 'yes'),
    (['≤', '5'], 'no', 'unknown', 'unknown', 'yes'),
    (['up', 'to', '5'], 'no', 'unknown', 'unknown', 'yes'),
    (['nearly', '5'], 'no', 'yes', 'yes', 'yes'),
    (['∼', '5'], 'unknown', 'unknown', 'yes', 'yes'),
    (['∼5'], 'unknown', 'unknown', 'yes', 'yes'),
    (['5'], 'unknown', 'unknown', 'yes', 'yes'),
])
def test_bounds(before, more_than_5, less_than_5, more_than_4, less_than_6):
    d = wall(*before)
    i = 1
    asked = [(0, i, 'height', 'more', 5), (0, i, 'height', 'less', 5), (0, i, 'height', 'more', 4), (0, i, 'height', 'less', 6)]
    assert [a for a, _ in read.answers([d], asked)] == [more_than_5, less_than_5, more_than_4, less_than_6]


@pytest.mark.parametrize('before, more_than_0, less_than_0', [(['≥', '0'], 'unknown', 'no'), (['≤', '0'], 'no', 'no'), (['>', '0'], 'yes', 'no'),
                                                             (['<', '0'], 'unknown', 'unknown'), (['nearly', '0'], 'unknown', 'unknown')])
def test_zero(before, more_than_0, less_than_0):
    assert [a for a, _ in read.answers([wall(*before)], [(0, 1, 'height', 'more', 0), (0, 1, 'height', 'less', 0)])] == [more_than_0, less_than_0]



def test_less_than_nothing_is_no_amount():
    assert [len(a) for a in read.amounts([wall('<', '0'), wall('nearly', '0'), wall('≤', '0')])] == [0, 0, 1]


@pytest.mark.parametrize('sign, answers', [('≥', ['yes', 'unknown', 'unknown', 'no', 'no', 'unknown']), ('>', ['yes', 'yes', 'unknown', 'no', 'no', 'unknown']),
                                           ('≤', ['unknown', 'no', 'no', 'unknown', 'unknown', 'yes']), ('<', ['unknown', 'no', 'no', 'unknown', 'yes', 'yes'])])
def test_the_boundary_in_feet(sign, answers):
    d = tree(f'the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 {sign}/x/quantmod/4 5/num/nummod/5 ft/noun/npadvmod/6 tall/adj/acomp/2')
    at, hair = 5 * .3048, 1e-6
    asked = [(0, 1, 'height', way, n) for way in ('more', 'less') for n in (at - hair, at, at + hair)]
    assert [a for a, _ in read.answers([d], asked)] == answers


TANK = tree('the/det/det/1 tank/noun/nsubj/2 has/verb/root/2 a/det/det/5 water/noun/compound/5 depth/noun/dobj/2 of/adp/prep/5 5/num/nummod/8 m/noun/pobj/6')
SITE = tree('the/det/det/1 site/noun/nsubj/2 has/verb/root/2 a/det/det/5 land/noun/compound/5 area/noun/dobj/2 of/adp/prep/5 5/num/nummod/8 acres/noun/pobj/6')
# "Oak is a 5 m tall tree and the wall (5 m tall) fell": the bracket has the same size, and takes nothing from the oak
OAK = tree('oak/propn/nsubj/1 is/aux/root/1 a/det/det/6 5/num/nummod/4 m/noun/npadvmod/5 tall/adj/amod/6 tree/noun/attr/1 and/cconj/cc/1 the/det/det/9 wall/noun/nsubj/15 (/punct/punct/13 '
           '5/num/nummod/12 m/noun/npadvmod/13 tall/adj/appos/9 )/punct/punct/9 fell/verb/conj/1')


def test_whose_measure_and_which_bracket():
    assert owners(TANK, SITE, OAK) == [{('water', 'depth', 'front')}, {('site', 'area', 'subject')},
                                      {('tree', 'height', 'noun'), ('oak', 'height', 'same'), ('wall', 'height', 'bracket'), ('wall', 'height', 'above')}]
    assert ask(TANK, 'tank', 'depth', 'more', 4) == ('unknown', 'none')


def test_money_is_no_size_and_feet_with_inches_are_one():
    money = tree('it/pron/nsubj/1 lost/verb/root/1 $/sym/nmod/4 5/num/nummod/4 m/noun/dobj/1')
    bare = tree('it/pron/nsubj/1 lost/verb/root/1 about/adv/advmod/4 5/num/nummod/4 m/noun/dobj/1')
    both = tree('the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 5/num/nummod/4 feet/noun/npadvmod/7 6/num/nummod/6 inches/noun/npadvmod/7 tall/adj/acomp/2')
    rain = tree('the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 5/num/nummod/4 feet/noun/attr/2 2/num/pobj/2 in/adp/prep/2 june/propn/pobj/6')
    got = read.amounts([money, bare, both, rain])
    assert [len(g) for g in got] == [0, 1, 1, 1]
    first, last, _, least, most = got[2][0][:5]
    assert (first, last) == (3, 6) and least < 66 * .0254 < most and most - least < .11
    assert got[3][0][:2] == (3, 4)                                         # "5 feet 2 in June" is not five feet two
    assert owners(both) == [{('wall', 'height', 'subject')}]


def test_the_measure_as_subject_or_behind_the_amount():
    subject = tree('the/det/det/1 depth/noun/nsubj/5 of/adp/prep/1 the/det/det/4 lake/noun/pobj/2 was/aux/root/5 40/num/nummod/7 m/noun/attr/5')
    other = tree('the/det/det/1 cost/noun/nsubj/5 of/adp/prep/1 the/det/det/4 lake/noun/pobj/2 was/aux/root/5 40/num/nummod/7 m/noun/attr/5')
    wings = tree('the/det/det/1 bird/noun/nsubj/2 has/verb/root/2 a/det/det/7 2/num/nummod/6 -/punct/punct/6 m/noun/compound/7 wingspan/noun/dobj/2')
    hole = tree('we/pron/nsubj/1 drilled/verb/root/1 a/det/det/6 5/num/nummod/4 mm/noun/compound/5 diameter/noun/compound/6 hole/noun/dobj/1')
    place = tree('we/pron/nsubj/1 saw/verb/root/1 a/det/det/3 change/noun/dobj/1 at/adp/prep/3 10/num/nummod/6 cm/noun/compound/7 depth/noun/pobj/4')
    field = tree('the/det/det/1 lines/noun/nsubj/2 cover/verb/root/2 a/det/det/6 10/num/nummod/5 km/noun/compound/6 area/noun/dobj/2')
    assert owners(subject, other, wings, hole, place, field) == [{('lake', 'depth', 'subject')}, set(), {('bird', 'width', 'subject')}, {('hole', 'diameter', 'noun')}, set(), set()]


def test_words_that_lead_to_a_wrong_owner():
    race = tree('the/det/det/4 ten/num/compound/2 thousand/num/nummod/3 metres/noun/compound/4 champion/noun/nsubj/5 is/aux/root/5 from/adp/prep/5 rome/propn/pobj/6')
    away = tree('the/det/det/1 mill/noun/nsubj/2 is/aux/root/2 5/num/nummod/4 km/noun/npadvmod/5 from/adp/prep/2 rome/propn/pobj/5')
    load = tree('the/det/det/1 car/noun/nsubj/2 contained/verb/root/2 30/num/nummod/4 kg/noun/dobj/2 (/punct/punct/4 66/num/nummod/7 lbs/noun/appos/4 )/punct/punct/4 of/adp/prep/4 coal/noun/pobj/9')
    lot = tree('there/pron/expl/1 is/verb/root/1 a/det/det/3 lot/noun/attr/1 of/adp/prep/3 junk/noun/pobj/4 ,/punct/punct/3 6/num/nummod/8 tons/noun/appos/3')
    side = tree('the/det/det/1 mill/noun/nsubj/2 lies/verb/root/2 5/num/nummod/4 km/noun/npadvmod/5 northward/noun/dobj/2 of/adp/prep/5 rome/propn/pobj/6')
    guide = tree('the/det/det/3 5/num/nummod/2 m/noun/compound/3 tower/noun/nsubj/9 tall/adj/amod/3 ,/punct/punct/3 one/num/nummod/7 climber/noun/appos/3 ,/punct/punct/3 fell/verb/root/9')
    guide[2:5] = [Word(i=2, lower_='m', pos_='noun', dep_='npadvmod', head=Word(i=3)), Word(i=3, lower_='tall', pos_='adj', dep_='amod', head=Word(i=4)), Word(i=4, lower_='tower', pos_='noun', dep_='nsubj', head=Word(i=9))]
    guide[7].head.i = 4
    got = owners(race, away, load, lot, side, guide)
    assert got == [set(), {('mill', 'distance', 'subject')}, {('coal', 'weight', 'of')}, set(), set(), {('tower', 'height', 'noun')}]


def test_the_second_part_of_feet_and_inches():
    """5 feet and 7 inches tall: one size only with a bare number, one measure word and a link."""
    def board(number, joint='', tall=True, links=(7, 7), more=''):
        words = ['the/det/det/1', 'board/noun/nsubj/2', 'is/aux/root/2', '5/num/nummod/4', f'feet/noun/npadvmod/{links[0]}', *([f'{joint}/cconj/cc/4'] if joint else []),
                 f'{number}/num/nummod/{6 + bool(joint)}', f'inches/noun/npadvmod/{links[1]}', *(['tall/adj/acomp/2'] if tall else []), *([f'{more}/adv/advmod/2'] if more else [])]
        return tree(' '.join(words))
    close, signed, rough, ranged = board('7'), board('<7'), board('~7'), board('6-7')
    linked, loose, bare, each = board('7', 'and', links=(8, 8)), board('7', 'and', links=(2, 8)), board('7', 'and', False, (2, 2)), board('7', 'and', links=(8, 8), more='respectively')
    loose[8].head.i = 1
    got = read.amounts([close, signed, rough, ranged, linked, loose, bare, each])
    assert [[(round(a[3], 2), round(a[4], 2)) for a in d] for d in got[:1] + got[4:5]] == [[(1.66, 1.75)]] * 2
    assert all(a[4] < 1.6 for d in got[1:4] for a in d)                    # never five feet seven
    assert got[5] == got[7] == [] and len(got[6]) == 2


def test_an_amount_in_brackets_before_of():
    def load(inside, hang=4):
        n = len(inside)
        return tree(' '.join(['the/det/det/1', 'car/noun/nsubj/2', 'contained/verb/root/2', '30/num/nummod/4', 'kg/noun/dobj/2', '(/punct/punct/4', *inside, ')/punct/punct/4', f'of/adp/prep/{hang}', f'coal/noun/pobj/{7 + n}']))
    same = load(['66/num/nummod/7', 'lbs/noun/appos/4'])
    bag = load(['bag/noun/nsubj/7', 'weighed/verb/parataxis/2', '5/num/nummod/9', 'kg/noun/dobj/7'])
    other = load(['66/num/nummod/7', 'acres/noun/appos/4'])
    about = load(['about/adv/advmod/7', '66/num/nummod/8', 'lbs/noun/appos/4'])
    hung = load(['66/num/nummod/7', 'lbs/noun/appos/4'], hang=2)
    rows = [sorted((r[2], round(float(r[4]), 1), round(float(r[5]), 1), r[6]) for r in read.run('owners', [d])) for d in (same, bag, other, hung, about)]
    assert rows[0] == [('coal', 29.0, 30.8, 'of'), ('coal', 29.1, 30.9, 'of')]
    assert ('coal', 4.8, 5.2, 'of') not in rows[1] and ('bag', 4.8, 5.2, 'subject') in rows[1]
    assert [x for x in rows[2] if x[0] == 'coal'] == [('coal', 29.1, 30.9, 'of')] and len([x for x in rows[4] if x[0] == 'coal']) == 2
    assert ('coal', 29.0, 30.8, 'of') not in rows[3]


def test_verbs_between_the_measure_and_the_amount():
    def lake(*verb):
        n = 5 + len(verb) - 1
        return tree(' '.join(['the/det/det/1', f'depth/noun/nsubj/{n}', 'of/adp/prep/1', 'the/det/det/4', 'lake/noun/pobj/2', *[f'{v}/{"verb" if v[-1] in "sd" else "part"}/root/{n}' for v in verb], f'5/num/nummod/{n + 2}', f'm/noun/dobj/{n}']))
    over, reached = lake('exceeds'), lake('reached')
    assert ask(over, 'lake', 'depth', 'more', 5) == ('yes', 'subject') and ask(over, 'lake', 'depth', 'more', 6)[0] == 'unknown'
    assert owners(reached) == [set()]
    size = 'the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 not/part/neg/2 {}5/num/nummod/{} m/noun/npadvmod/{} tall/adj/acomp/2'
    above = tree(size.format('over/adp/quantmod/5 ', 6, 7))
    held = tree('the/det/det/1 wall/noun/nsubj/4 did/aux/aux/4 not/part/neg/4 exceed/verb/root/4 5/num/nummod/6 m/noun/dobj/4 in/adp/prep/4 height/noun/pobj/7')
    never = tree('the/det/det/1 wall/noun/nsubj/3 never/adv/neg/3 had/verb/root/3 a/det/det/5 height/noun/dobj/3 over/adp/prep/5 5/num/nummod/8 m/noun/pobj/6')
    comma = tree('the/det/det/1 wall/noun/nsubj/2 is/aux/root/2 not/part/neg/2 old/adj/acomp/2 but/cconj/cc/2 over/adp/quantmod/7 5/num/nummod/8 m/noun/npadvmod/9 tall/adj/conj/2')
    for doc in (above, held, never):
        assert ask(doc, 'wall', 'height', 'more', 5) == ('unknown', 'none')
    assert [len(a) for a in read.amounts([above, held, never, comma])] == [0, 0, 0, 1]
    plain, most = tree(size.format('', 5, 6)), tree(size.format('more/adj/amod/6 than/adp/quantmod/6 ', 7, 8))
    assert owners(plain) == [set()]                                        # "not 5 m tall" leaves the size open
    assert ask(most, 'wall', 'height', 'more', 5) == ('no', 'subject') and ask(most, 'wall', 'height', 'more', 4)[0] == 'unknown'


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

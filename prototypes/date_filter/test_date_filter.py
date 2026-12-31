# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import shutil

import pytest

spacy = pytest.importorskip('spacy')
if not shutil.which('swipl'):
    pytest.skip('needs SWI-Prolog', allow_module_level=True)
import read  # noqa: E402
import statements  # noqa: E402

LO, HI = read.ENDS


def before(y):
    return LO, read.day(y) - 1


def after(y):
    return read.day(y, 12, 31) + 1, HI


def within(y, z=None):
    return read.day(y), read.day(z or y, 12, 31)


CASES = [
    ('Apirat was born in Bangkok on 23 March 1960.', 'born', before(1955), 'no', 'own'),
    ('Apirat was born in Bangkok on 23 March 1960.', 'born', within(1960, 1969), 'yes', 'own'),
    ('Lee was mayor of the town from 1969 to 1974.', 'was', within(1972), 'yes', 'own'),
    ('Lee was mayor of the town from 1969 to 1974.', 'was', after(1974), 'no', 'own'),
    ('The firm operates its postal service since 1984.', 'operates', before(1980), 'no', 'own'),
    ('The club was founded in 1950 and closed ten years later.', 'closed', after(1955), 'yes', 'later'),
    ('The club was founded in 1950 and closed ten years later.', 'closed', before(1955), 'no', 'later'),
    ('In 1990 he founded a club and sold his house.', 'sold', after(1995), 'no', 'front'),
    ('He taught in the Northeast until 1968.', 'taught', after(1970), 'no', 'own'),
    ('He taught in the Northeast until 1968.', 'taught', before(1940), 'unknown', 'own'),
    ('The series was produced by Honda between 1996 and 2010.', 'produced', before(1990), 'no', 'own'),
    ('In the 1970s, the band moved to Oslo.', 'moved', within(1974), 'unknown', 'own'),
    ('The bank was bought by Acme in 1998 and renamed in 2003.', 'renamed', before(2000), 'no', 'own'),
    ('The house was built in the 18th century.', 'built', before(1850), 'yes', 'own'),
    ('By 2005 the firm had closed its plant.', 'closed', after(2008), 'no', 'own'),
    ('The choirs sang together in May 2015 and again in 2018.', 'sang', within(2018), 'yes', 'own'),
    ('Ernst Ruhmer (15 April 1878 – 8 April 1913) was a German physicist.', 'was', within(1860, 1869), 'no', 'life'),
    ('A truce was agreed and a peace signed in 1336.', 'agreed', within(1320, 1329), 'unknown', 'no_date'),
    ('The firm operates its postal service since 1984.', 'operates', after(1990), 'unknown', 'own'),
    ('The mill was built around 1950.', 'built', within(1952), 'unknown', 'own'),
    ('The mill was built around 1950.', 'built', after(1960), 'no', 'own'),
    ('Ernst Ruhmer (15 April 1878 – 8 April 1953) was a German physicist.', 'was', within(1885, 1889), 'no', 'life'),
    ('Ernst Ruhmer (15 April 1878 – 8 April 1953) was a German physicist.', 'was', within(1920), 'yes', 'life'),
    ('She taught in Oslo between 1950 and 1960.', 'taught', within(1955, 1970), 'yes', 'own'),
    ('The shop opened in Oslo between 1950 and 1960.', 'opened', within(1955, 1970), 'unknown', 'own'),
    ('He met her in Rome in 1950, and she wrote a book there after they had moved in 1960.', 'wrote', after(1955), 'unknown', 'no_date'),
]


@pytest.fixture(scope='module')
def nlp():
    return spacy.load('en_core_web_md')


def test_cases(nlp):
    docs = [nlp(c[0]) for c in CASES]
    asked = [(d, next(t.i for t in d if t.text == c[1]), *c[2]) for d, c in zip(docs, CASES)]
    got = [(x[0], x[1].split('(')[0]) for x in read.answers(asked)]
    assert got == [c[3:] for c in CASES]


def test_statement_leaves_the_time_out(nlp):
    d = nlp('In June 1969 Lee moved to Rome with his sister, and in 1974 he became mayor of the town.')
    texts = {statements.clause(t) for t in d if t.pos_ in ('VERB', 'AUX')} - {None}
    assert texts == {'Lee moved to Rome with his sister', 'He became mayor of the town'}


def test_statement_is_the_same_each_time(nlp):
    d = nlp('Lee moved to Rome in 1969 and became mayor of the town in 1974.')
    assert statements.draw(d, statements.rng(1, d.text)) == statements.draw(d, statements.rng(1, d.text))


def signs(nlp, text, verb, period):
    d = nlp(text)
    v = next(t.i for t in d if t.text == verb)
    return statements.rivals(d, v, read.answers([(d, v, *period)])[0][3], *period)


def test_the_rival_knows_the_same_periods(nlp):
    text = 'Lee was mayor of the town from 1969 to 1974.'
    s = signs(nlp, text, 'was', within(1972))
    assert (s['years'], s['all'], s['near'], s['walled'], s['tree']) == (-1, 1, 1, 1, 1)          # only the bare years miss it
    assert signs(nlp, 'The house was built in the 18th century.', 'built', before(1850))['all'] == 1


def test_the_rival_takes_the_nearest_date(nlp):
    text = 'Lee moved to Rome in 1969, and in 1974 became mayor.'
    s = signs(nlp, text, 'moved', before(1972))
    assert (s['all'], s['near'], s['walled'], s['tree']) == (0, 1, 1, 1)
    assert signs(nlp, 'In 1960 he left, and in 1970 he left.', 'he', before(1965))['all'] == 0


def test_a_tie_that_differs_gives_nothing():
    assert statements.nearest({1: 'yes', 5: 'no'}, lambda i: abs(i - 3)) == 0
    assert statements.nearest({1: 'yes', 6: 'no'}, lambda i: abs(i - 3)) == 1
    assert statements.nearest({}, abs) == 0


def test_quotes_and_odd_words_reach_prolog(nlp):
    d = nlp("O'Neill's \"\\test\" was sold in 1990.")
    assert read.answers([(d, next(t.i for t in d if t.text == 'sold'), *before(1980))])[0][0] in ('no', 'unknown')

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""WNDB=... python -m pytest test_clauses.py      # needs swipl and spaCy's tokenizer, no model"""
import pytest
import spacy

import check

CASES = {
    'In 1986, a monument in his honour was erected in Marchena.': [('monument', 'erected', None)],
    'He worked in Milan.': [('He', 'worked', None)],
    'Butler had represented Israel in 1999.': [('Butler', 'represented', 'Israel')],
    'The dog did not chase the cat.': [('dog', 'chase', 'cat')],
    'The city was old.': [('city', 'was', 'old')],
    'Wang was named the artist of the year by the city.': [('Wang', 'named', 'artist')],
    'Plans for the house were designed by Leroy Buffington.': [('Plans', 'designed', 'Buffington')],
    'USAID, a governmental agency in Washington, has built 14 clinics.': [('USAID', 'built', 'clinics')],
    'The clock was removed in 2016 by the city.': [('clock', 'removed', 'city')],
    'Germany exports cars.': [('Germany', 'exports', 'cars')],               # a name can be one or many
    'The Alps rise.': [('Alps', 'rise', None)],
}


@pytest.fixture(scope='module')
def read():
    nlp = spacy.blank('en')
    docs = [nlp(s) for s in CASES]
    return {d.text: [(d[s - 1].text, d[v - 1].text, d[o - 1].text if isinstance(o, int) else None) for _, v, s, o, _ in acts]
            for d, acts in zip(docs, check.prolog(docs))}


@pytest.mark.parametrize('text', CASES)
def test_reading(read, text):
    assert read[text] == CASES[text]


JOINED = {
    'Most of the coal is exported to China.': ('coal', 'exported', None),
    'Almost 80% of the coffee is exported.': ('coffee', 'exported', None),
    'Colombia exported $259M to the city.': ('Colombia', 'exported', '259'),
    'She ran home and won the prize.': ('She', 'won', 'prize'),
    'The cat that chased the dog was old.': ('cat', 'chased', 'dog'),
    'They met in the Camellia Bowl, which North Dakota State won.': ('State', 'won', 'Bowl'),
    'The rule allows owners to sell cars.': ('owners', 'sell', 'cars'),
    'The city wants to buy the plant.': ('city', 'buy', 'plant'),
    'After finishing his tour, Dylan embarked on a voyage.': ('Dylan', 'finishing', 'tour'),
    'The house was built in 1902 and opened by the mayor.': ('house', 'opened', 'mayor'),
    'He said that the company was old.': ('company', 'was', 'old'),
    'The report detailing the costs was old.': ('report', 'detailing', 'costs'),
    # Gaps that sentences parsed by people showed
    'Some scholars believe it was a city.': ('scholars', 'believe', None),
    'The navy saved 200 after the storm.': ('navy', 'saved', '200'),
    'Nida undertook a study.': ('Nida', 'undertook', 'study'),
    'Each side contains ninety-one steps.': ('side', 'contains', 'steps'),
    'Ann Demante, a cousin of Lee, mentioned the duel.': ('Demante', 'mentioned', 'duel'),
    'They were loaded down by excessive sentiment.': ('They', 'loaded', 'sentiment'),
    'The team was awarded a silver medal.': ('team', 'awarded', 'medal'),
    'The bridge was built the following year.': ('bridge', 'built', None),
    'He opened up many possibilities.': ('He', 'opened', 'possibilities'),
    'It consumes about 18% of the power.': ('It', 'consumes', '%'),
    'People who know cities are searching for ways.': ('People', 'searching', None),
    'The plates were all donated by the museum.': ('plates', 'donated', 'museum'),
    'Fillmore spent ten years at the school.': ('Fillmore', 'spent', 'years'),
    'The king died last year.': ('king', 'died', None),
    # Made-up controls
    'The dog that barked and chased cats slept.': ('dog', 'chased', 'cats'),
    'The engineer who designed the bridge and built the tower died.': ('engineer', 'built', 'tower'),
    'He had carried out the work and written down the result.': ('He', 'written', 'result'),
}
# Known gaps. No clause is read right after a relative clause's verb, but for verbs of saying ("who heard | birds sing"),
# and the verb after a longer relative clause goes to the noun beside it ("cats slept").
UNREAD = {
    'The man who heard birds sing smiled.': ['sing', 'smiled'],
}


def test_joined():
    nlp = spacy.blank('en')
    docs = [nlp(s) for s in JOINED]
    for d, acts in zip(docs, check.prolog(docs, rules='all')):
        assert JOINED[d.text] in [(d[s - 1].text, d[v - 1].text, d[o - 1].text if isinstance(o, int) else None) for _, v, s, o, _ in acts], d.text


def test_known_gaps():
    nlp = spacy.blank('en')
    docs = [nlp(s) for s in UNREAD]
    for d, acts in zip(docs, check.prolog(docs, rules='all')):
        assert not {d[a[1] - 1].text for a in acts} & set(UNREAD[d.text])

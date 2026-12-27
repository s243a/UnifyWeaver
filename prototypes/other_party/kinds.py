#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Is the other party the kind that the search asks for? right, wrong or unknown.

What a name is comes from the first of these that says it: what the sentence calls it ("the retailer Target"), the
list of countries, an "Inc." behind it, the noun that Wikipedia's article on it opens with (names.py), and its own last
word ("Ford Foundation"). spaCy's label only chooses between several articles, or shows a person with two names. It
never says by itself that something is a company. A common noun is looked up in the lists below and then in WordNet.
Anything else stays unknown.
"""
import functools
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../fallback_rules', f'{HERE}/../who_did_what']
import names  # noqa: E402
import word_types  # noqa: E402
from relations import COUNTRIES  # noqa: E402

LISTS = {
    'company': 'company firm corporation manufacturer retailer conglomerate airline bank insurer brewery automaker carmaker maker publisher subsidiary '
               'business enterprise startup start-up supplier distributor chipmaker drugmaker shipbuilder brokerage carrier utility multinational '
               'contractor lender wholesaler chain vendor broadcaster consultancy airlines motors shipyard',
    'body': 'organization organisation agency association university college school institution institute party union charity society foundation federation '
            'commission committee council court ngo nonprofit non-profit alliance coalition club team league bureau hospital museum church diocese trust '
            'militia seminary think-tank order congregation regulator watchdog tribunal secretariat',
    'state': 'government ministry army navy parliament military troop force soldier administration regime air-force senate congress police warplane authority authorities',
    'ruler': 'president minister premier chancellor king queen emperor monarch sultan emir leader ruler dictator',
    'someone': 'politician diplomat statesman stateswoman',      # may act for a country
    'country': 'country nation republic kingdom empire emirate monarchy sultanate caliphate nation-state superpower ally neighbour neighbor',
    'place': 'city town village district region province county municipality neighborhood suburb island settlement capital continent peninsula territory area'}
KIND = {w: k for k, ws in LISTS.items() for w in ws.split()}
COUNTRY_NAMES = {c.lower() for c in COUNTRIES} | {
    'usa', 'us', 'u.s.', 'u.s', 'uk', 'u.k.', 'britain', 'great britain', 'england', 'america', 'uae', 'soviet union', 'ussr', 'czech republic', 'czechia', 'czechoslovakia',
    'yugoslavia', 'east germany', 'west germany', 'nazi germany', 'ottoman empire', 'austria-hungary', 'prussia', 'persia', 'georgia', 'chad', 'niger', 'guinea', 'jordan',
    'ivory coast', 'democratic republic of the congo', 'congo', 'burma', 'türkiye', 'togo', 'benin', 'gabon', 'gambia', 'bahamas', 'barbados', 'belize', 'bhutan', 'brunei',
    'burkina faso', 'cape verde', 'central african republic', 'comoros', 'djibouti', 'dominican republic', 'east timor', 'eswatini', 'grenada', 'guyana', 'lesotho',
    'maldives', 'mauritania', 'papua new guinea', 'samoa', 'suriname', "people's republic of china", 'russian empire', 'british empire', 'russian federation'}
# spaCy gives these the same label as "Iraqi".
NOT_A_NATION = set('muslim muslims islamic islamist islamists jewish jews christian christians catholic catholics protestant orthodox sunni shia shiite buddhist hindu '
                   'republican republicans democrat democrats democratic communist communists socialist conservative liberal labour arab arabs european europeans african '
                   'asian western kurdish kurds native indigenous latin houthi houthis taliban'.split())
# What each search takes, and what it surely doesn't. A kind in neither stays unknown.
TAKES = {'companies': ({'company'}, {'body', 'state', 'ruler', 'someone', 'country', 'place', 'person', 'thing'}),
         'organizations': ({'company', 'body', 'state'}, {'ruler', 'someone', 'country', 'place', 'person', 'thing'}),
         'countries': ({'country', 'state', 'ruler'}, {'company', 'body', 'person', 'thing'})}
FITS = {'ORG': {'company', 'body', 'state'}, 'GPE': {'country', 'place'}, 'LOC': {'country', 'place'}, 'PERSON': {'person', 'ruler', 'someone'}}
FIRM = re.compile(r'\b(inc|corp|corporation|ltd|limited|llc|plc|gmbh|co)\.?$', re.I)


@functools.lru_cache(1)
def table():
    return json.load(open(os.environ['NAMES']))


@functools.lru_cache(None)
def noun(word):
    """The kind of thing a common noun names, or None."""
    word = word.lower()
    if word in KIND:
        return KIND[word]
    known = word_types.shares(word)
    top = next(iter(known), None)
    if not top or known[top] < 0.8 or top == 'org':
        return None
    return {'person': 'person', 'place': 'place'}.get(top, 'thing')


def name(text, label):
    """The kind of a name: a country, what its own last word says, or what Wikipedia's articles say."""
    bare = names.plain(text)
    if text.lower().removeprefix('the ') in COUNTRY_NAMES or bare in COUNTRY_NAMES:
        return 'country'
    if FIRM.search(text):
        return 'company'
    own, *others = table().get(bare, [''])
    got = {noun(w) for w in ([own] if noun(own) else others)} - {None}
    if label in FITS and len(got) > 1:
        got &= FITS[label]
    if len(got) == 1:
        return got.pop()
    words = bare.split()
    if label == 'PERSON':                                       # one word can be a firm, and spaCy calls many of those a person
        return 'someone' if len(words) > 1 else None
    last = noun(words[-1]) if len(words) > 1 else None          # "Nobel Prize", "Ford Foundation"
    return None if label == 'ORG' and last in ('person', 'place', 'thing') else last


def of(token):
    """The kind of the phrase that this word heads, and where it comes from."""
    if token.pos_ != 'PROPN' and token.ent_type_ in ('MONEY', 'PERCENT', 'DATE', 'TIME', 'CARDINAL', 'ORDINAL', 'QUANTITY'):
        return 'thing', 'number'
    if token.ent_type_ == 'NORP' and token.lower_ not in NOT_A_NATION and token.pos_ in ('PROPN', 'ADJ'):
        return 'country', 'nation'
    if token.pos_ != 'PROPN':
        return noun(token.lemma_), 'noun'
    for t in token.children:                                    # "Target, a retailer"; "the retailer Target"
        if t.dep_ in ('appos', 'compound') and t.pos_ == 'NOUN' and noun(t.lemma_):
            return noun(t.lemma_), 'called'
    if token.dep_ == 'appos' and token.head.pos_ == 'NOUN' and noun(token.head.lemma_):
        return noun(token.head.lemma_), 'called'
    ent = next((e for e in token.doc.ents if e.start <= token.i < e.end), None)
    if ent is None:
        first = min([token.i, *(t.i for t in token.children if t.dep_ == 'compound')])
        ent = token.doc[first:token.i + 1]
    return name(ent.text, ent.label_), 'name'


def fits(token, kind):
    """right, wrong or unknown, for "companies", "organizations" or "countries"."""
    got, where = of(token)
    good, bad = TAKES[kind]
    return ('right' if got in good else 'wrong' if got in bad else 'unknown'), got, where

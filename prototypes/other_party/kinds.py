#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Is the other party the kind that the search asks for? Two answers for each word: a careful one and a guess.

careful   wrong only for what can hardly be the kind: an amount or a date, a common noun with no meaning that fits, a
          country where a company is asked for. Anything ambiguous or in conflict is unknown. The check uses this one.
guess     also believes the noun that a Wikipedia article opens with (names.py), a name's last word, and the usual
          meaning of a noun. It is a prediction and often right, but not sure.
Each is right, wrong, same (the searched name again) or unknown. spaCy's ORG label alone never makes a company, and a
name that several things share ("Georgia", "Jordan") is unknown.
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
    'company': 'company firm corporation manufacturer retailer conglomerate airline insurer brewery automaker carmaker maker publisher subsidiary '
               'business enterprise startup start-up supplier distributor chipmaker drugmaker shipbuilder brokerage carrier utility multinational '
               'contractor lender wholesaler chain vendor broadcaster consultancy airlines motors shipyard bank',
    'body': 'organization organisation agency association university college school institution institute party union charity society foundation federation '
            'commission committee council court ngo nonprofit non-profit alliance coalition club team league bureau hospital museum church diocese trust '
            'militia seminary think-tank order congregation regulator watchdog tribunal secretariat',
    'state': 'government ministry army navy parliament military troop force soldier administration regime air-force senate congress police warplane '
             'authority authorities',
    'ruler': 'president minister premier chancellor king queen emperor monarch sultan emir leader ruler dictator',
    'someone': 'politician diplomat statesman stateswoman',
    'country': 'country nation republic kingdom empire emirate monarchy sultanate caliphate nation-state superpower ally neighbour neighbor',
    'place': 'city town village district region province county municipality neighborhood suburb island settlement capital continent peninsula territory area'}
KIND = {w: k for k, ws in LISTS.items() for w in ws.split()}
# The careful answer takes these for no company and for no country. An agency, a hospital, a foundation or a club can be a firm.
NO_FIRM = set('government ministry army navy parliament senate congress police court tribunal commission committee council party militia troop soldier warplane '
              'president minister premier king queen emperor monarch sultan emir politician diplomat country nation republic kingdom empire city town village '
              'province county'.split())
# The careful answer knows a company or a body by these nouns.
FIRM_NOUN = set(LISTS['company'].split()) - {'bank', 'chain', 'carrier', 'utility', 'maker', 'lender', 'contractor', 'enterprise', 'motors'}
BODY_NOUN = set(LISTS['body'].split()) - {'order', 'trust', 'court', 'party'}
AMBIGUOUS = {'georgia', 'jordan', 'chad', 'niger', 'guinea', 'congo', 'america', 'turkey', 'macedonia', 'samoa', 'ireland'}   # a person, a place, a bird or another state
COUNTRY_NAMES = {c.lower() for c in COUNTRIES} | {
    'usa', 'us', 'u.s.', 'u.s', 'uk', 'u.k.', 'britain', 'great britain', 'england', 'america', 'uae', 'soviet union', 'ussr', 'czech republic', 'czechia', 'czechoslovakia',
    'yugoslavia', 'east germany', 'west germany', 'nazi germany', 'ottoman empire', 'austria-hungary', 'prussia', 'persia', 'georgia', 'chad', 'niger', 'guinea', 'jordan',
    'ivory coast', 'democratic republic of the congo', 'congo', 'burma', 'türkiye', 'togo', 'benin', 'gabon', 'gambia', 'bahamas', 'barbados', 'belize', 'bhutan', 'brunei',
    'burkina faso', 'cape verde', 'central african republic', 'comoros', 'djibouti', 'dominican republic', 'east timor', 'eswatini', 'grenada', 'guyana', 'lesotho',
    'maldives', 'mauritania', 'papua new guinea', 'samoa', 'suriname', "people's republic of china", 'russian empire', 'british empire', 'russian federation'}
# Words for a nation and its people. "Kurdish", "Arab" and "Muslim" are no state's.
NATIONS = set("""afghan albanian algerian american angolan argentine argentinian armenian australian austrian azerbaijani azeri bahraini bangladeshi belarusian belgian
bolivian bosnian botswanan brazilian british bulgarian burmese burundian cambodian cameroonian canadian chilean chinese colombian croatian cuban cypriot czech danish
dutch ecuadorian egyptian english emirati eritrean estonian ethiopian fijian finnish french gabonese gambian german ghanaian greek guatemalan haitian honduran hungarian
icelandic indian indonesian iranian iraqi irish israeli italian jamaican japanese jordanian kazakh kenyan korean kosovar kuwaiti kyrgyz laotian latvian lebanese liberian
libyan lithuanian macedonian malagasy malawian malaysian malian maltese mauritanian mauritian mexican moldovan mongolian montenegrin moroccan mozambican namibian nepalese
nepali nicaraguan nigerian nigerien norwegian omani ottoman pakistani palestinian panamanian paraguayan persian peruvian filipino philippine polish portuguese prussian
qatari romanian russian rwandan salvadoran saudi senegalese serbian serb singaporean slovak slovenian somali soviet spanish sri lankan sudanese swedish swiss syrian
taiwanese tajik tanzanian thai tunisian turkish turkmen ugandan ukrainian uruguayan uzbek venezuelan vietnamese yemeni zambian zimbabwean""".split()) - {'sri', 'lankan'}
TAKES = {'companies': ({'company'}, {'body', 'state', 'ruler', 'someone', 'country', 'place', 'person', 'thing'}),
         'organizations': ({'company', 'body', 'state'}, {'ruler', 'someone', 'country', 'place', 'person', 'thing'}),
         'countries': ({'country', 'state', 'ruler'}, {'company', 'body', 'person', 'thing'})}
FITS = {'ORG': {'company', 'body', 'state'}, 'GPE': {'country', 'place'}, 'LOC': {'country', 'place'}, 'PERSON': {'person', 'ruler', 'someone'}}
FIRM = re.compile(r'\b(inc|corp|corporation|ltd|limited|llc|plc|gmbh|co)\.?$', re.I)
AMOUNTS = ('MONEY', 'PERCENT', 'DATE', 'TIME', 'QUANTITY')


@functools.lru_cache(1)
def table():
    return json.load(open(os.environ['NAMES']))


@functools.lru_cache(None)
def noun(word):
    """The kind that a common noun usually names, or None."""
    word = word.lower()
    if word in KIND:
        return KIND[word]
    known = word_types.shares(word)
    top = next(iter(known), None)
    if not top or known[top] < 0.8 or top == 'org':
        return None
    return {'person': 'person', 'place': 'place'}.get(top, 'thing')


def name(text, label):
    """The kind that a name probably has: a country, an "Inc.", what Wikipedia's articles say, or its own last word."""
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


def phrase(token):
    """The whole name that this word heads, and spaCy's label."""
    ent = next((e for e in token.doc.ents if e.start <= token.i < e.end), None)
    if ent is None:
        ent = token.doc[min([token.i, *(t.i for t in token.children if t.dep_ == 'compound')]):token.i + 1]
    return ent.text, ent.label_


def called(token):
    """The common noun that the sentence calls a name: "Target, a retailer", "the retailer Target"."""
    near = [t for t in token.children if t.dep_ in ('appos', 'compound') and t.pos_ == 'NOUN'] + ([token.head] if token.dep_ == 'appos' and token.head.pos_ == 'NOUN' else [])
    return next((t.lemma_.lower() for t in near if noun(t.lemma_)), None)


def guess(token):
    if token.pos_ != 'PROPN' and token.ent_type_ in (*AMOUNTS, 'CARDINAL', 'ORDINAL'):
        return 'thing'
    if token.lower_ in NATIONS and token.pos_ in ('PROPN', 'ADJ'):
        return 'country'
    if token.pos_ != 'PROPN':
        return noun(token.lemma_)
    return noun(called(token) or '') or name(*phrase(token))


def linked(token):
    """A nation or a country stands with the noun: "German troops", "Germany's government", "the government of Germany"."""
    near = [c for c in token.children if c.dep_ in ('amod', 'compound', 'poss', 'nmod')] + [g for c in token.children if c.dep_ == 'prep' and c.lower_ == 'of' for g in c.children]
    return any(c.lower_ in NATIONS or c.lower_ in COUNTRY_NAMES or c.ent_type_ in ('GPE', 'NORP') for c in near)


def careful_noun(word, kind, link):
    """right, wrong or unknown for a common noun. WordNet has to give it no meaning at all that could fit."""
    if kind == 'companies' and (word in FIRM_NOUN or word in NO_FIRM):
        return 'right' if word in FIRM_NOUN else 'wrong'
    if kind == 'organizations' and (word in FIRM_NOUN or word in BODY_NOUN):
        return 'right'
    if kind == 'countries' and word in KIND:
        return 'right' if KIND[word] == 'country' or link and KIND[word] in ('state', 'ruler') else 'unknown'
    if word in KIND or link and kind == 'countries':             # an army can stand for its country, and for some actions a firm or a citizen can
        return 'unknown'
    known = word_types.shares(word)
    return 'wrong' if known and not set(known) & {'org', 'place'} and ('person' not in known or set(known) == {'person'}) else 'unknown'


def careful(token, kind):
    if token.pos_ != 'PROPN':
        if token.ent_type_ in AMOUNTS:
            return 'wrong'
        if token.lower_ in NATIONS:
            return 'right' if kind == 'countries' else 'unknown'
        return careful_noun(token.lemma_.lower(), kind, linked(token)) if token.pos_ == 'NOUN' and not token.ent_type_ else 'unknown'
    word = called(token)
    if word:
        return careful_noun(word, kind, linked(token))
    text, label = phrase(token)
    low = text.lower().removeprefix('the ')
    if low in COUNTRY_NAMES and low not in AMBIGUOUS and label in ('GPE', ''):
        return 'right' if kind == 'countries' else 'wrong'
    if low in NATIONS and kind == 'countries':
        return 'right'
    if FIRM.search(text) and label in ('ORG', ''):
        return 'unknown' if kind == 'countries' else 'right'
    own = table().get(names.plain(text), [''])                   # one article and no other of that name
    if len(own) == 1 and label in ('ORG', '') and kind != 'countries' and own[0]:
        return 'right' if careful_noun(own[0], kind, False) == 'right' else 'unknown'
    return 'unknown'


def fits(token, kind, same=None):
    """(careful, guess, the kind guessed). same is a pattern for the searched name."""
    got = guess(token)
    good, bad = TAKES[kind]
    first, second = careful(token, kind), 'right' if got in good else 'wrong' if got in bad else 'unknown'
    if same:
        text = phrase(token)[0] if token.pos_ == 'PROPN' else token.text
        whole = [re.sub(r"^the |(’s|'s)$", '', t, flags=re.I) for t in (text, token.text)]
        if re.fullmatch(f'(?:{same})', whole[0], re.I):
            return 'same', 'same', got
        if re.match(rf'(?:{same})', whole[0], re.I) or re.match(rf'(?:{same})', whole[1], re.I):
            return 'unknown', 'same', got                        # "Airbus A320", "Samsung Electronics": part of the name, maybe another party
    return first, second, got

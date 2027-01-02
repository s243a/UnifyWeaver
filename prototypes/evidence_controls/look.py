#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What do today's rules say to small made-up sentences, and what should a contract demand? It changes no rule and scores no model.

    python3 look.py > today.txt        # needs swipl, and spaCy's en_core_web_md and en_core_web_sm

Each line asks one question of one made-up sentence. "wants" is the state by the contracts: for, against, contradiction, or silent.
"flag" after an answer says whether the rules called it a conflict. The sentences were picked to find mistakes, so the count says nothing on
how often real sentences go wrong."""
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace as Word

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)


def load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, f'{UP}/{path}')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


RIVER = ('river', 'length', 'more', 300000)
AMOUNTS = [  # sentence, (thing, property, way, number in metres), what a contract wants
    ('The river is 250 km long.', RIVER, 'against'), ('The river is 400 km long.', RIVER, 'for'), ('The river crosses three states.', RIVER, 'silent'),
    ('The lake is 250 km long and the river is narrow.', RIVER, 'silent'), ('The river is at least 300 km long.', RIVER, 'silent'),
    ('The river is more than 300 km long.', RIVER, 'for'), ('The river is at most 300 km long.', RIVER, 'against'),
    ('The river is 250 km long and 400 km long.', RIVER, 'contradiction'), ('The river is 250 km long, but the river is 400 km long.', RIVER, 'contradiction'),
    ('The glacier was 5 km long in 1990 and 2 km long in 2020.', ('glacier', 'length', 'more', 3000), 'depends on the year'),
    ('In 1990 the glacier was 5 km long, and in 2020 it was 2 km long.', ('glacier', 'length', 'more', 3000), 'depends on the year'),
    ('The river is 200 km long in the north and 300 km long in the south.', ('river', 'length', 'more', 400000), 'silent'),
    ('The river may be 400 km long.', RIVER, 'silent'), ('If the river were 400 km long, it would reach the sea.', RIVER, 'silent'),
    ('The river was planned to be 400 km long.', RIVER, 'silent'), ('Critics wrongly claimed that the river is 400 km long.', RIVER, 'silent'),
    ('The bridge is at least 3 feet long.', ('bridge', 'length', 'more', 0.9144), 'silent'), ('The bridge is at least 35 cm long.', ('bridge', 'length', 'more', 0.35), 'silent')]
DATES = [  # sentence, verb, year, what a contract wants
    ('The museum opened in 2015.', 'opened', 2018, 'against'), ('The museum did not open in 2015.', 'open', 2015, 'against'), ('The museum never opened in 2015.', 'opened', 2015, 'against'),
    ('The museum may have opened in 2015.', 'opened', 2015, 'silent'), ('The museum opened in 2015 or 2018.', 'opened', 2018, 'silent'),
    ('The band played in Oslo in 2015.', 'played', 2018, 'silent'), ('The band played in Oslo in 2015 and again in 2018.', 'played', 2018, 'for'),
    ('The museum opened in 2015, and the park was closed.', 'closed', 2015, 'silent')]
LENGTHS = [  # sentence, verb, more than so many years, what a contract wants
    ('He served from 1990 to 2000.', 'served', 5, 'for'), ('He did not serve for ten years.', 'serve', 5, 'silent'), ('He served in 1990.', 'served', 5, 'silent'),
    ('He served for four years from 1990 to 2000.', 'served', 5, 'contradiction'), ('He served for at least ten years.', 'served', 10, 'silent')]
ROLES = [  # sentence, name, did it or had it done, what a contract wants
    ('Germany occupied France.', 'France', 'to', 'for'), ('Germany occupied France.', 'France', 'by', 'silent'), ('France was occupied by Germany.', 'Germany', 'by', 'for'),
    ('Germany did not occupy France.', 'France', 'to', 'silent'), ('Germany did not occupy France.', 'France', 'by', 'silent'), ('Germany may have occupied France.', 'France', 'to', 'silent'),
    ('Critics wrongly claimed that Germany occupied France.', 'France', 'to', 'silent'), ('If Germany occupied France, Britain would act.', 'France', 'to', 'silent'),
    ('One book says Germany occupied France, and another says Germany did not occupy France.', 'Germany', 'by', 'depends on the source')]
CLAIMS = [  # sentence, statement, what a contract wants
    ('The museum did not open in 2015.', 'The museum opened in 2015.', 'against'), ('The museum may have opened in 2015.', 'The museum opened in 2015.', 'silent'),
    ('Critics wrongly claimed that Germany occupied France.', 'Germany occupied France.', 'silent'), ('If Germany occupied France, Britain would act.', 'Germany occupied France.', 'silent'),
    ('The river is long, but the river is not long.', 'The river is long.', 'contradiction')]
STATE = {'yes': 'for', 'no': 'against', 'unknown': 'silent', 'open': 'silent', 'depends': 'depends', 'match': 'for', 'mismatch': 'against', 'partial': 'silent'}


def place(doc, word):
    return next(t.i for t in doc if t.lower_ == word)


def amounts(folder):
    read = load('amounts_read', 'amounts/read.py')
    read.HERE = f'{UP}/{folder}'          # whose amounts.pl
    return read


def rows(md, sm):
    """(which rules, sentence, question, wanted, today's state, the reason they give)"""
    out = []
    read = amounts('amounts_learned')
    docs = [md(s) for s, *_ in AMOUNTS]
    for (s, q, want), (a, why) in zip(AMOUNTS, read.answers(docs, [(k, place(d, q[0]), *q[1:]) for k, (d, (_, q, _)) in enumerate(zip(docs, AMOUNTS))])):
        out.append(('amounts', s, f'{q[1]} of the {q[0]} more than {q[3]:g} m', want, 'contradiction' if why == 'conflict' else STATE[a], why))
    dates = load('dates_read', 'date_filter/read.py')
    docs = [md(s) for s, *_ in DATES]
    for (s, v, y, want), (a, why, *_) in zip(DATES, dates.answers([(d, place(d, v), dates.day(y), dates.day(y, 12, 31)) for d, (_, v, y, _) in zip(docs, DATES)])):
        out.append(('dates', s, f'{v}, in {y}', want, STATE[a], why))
    sys.path.insert(0, f'{UP}/how_long')
    import lengths
    docs = [md(s) for s, *_ in LENGTHS]
    for (s, v, n, want), (a, why) in zip(LENGTHS, lengths.answers(docs, [(k, place(d, v), 'more', n) for k, (d, (_, v, n, _)) in enumerate(zip(docs, LENGTHS))])):
        out.append(('lengths', s, f'{v}, for more than {n} years', want, STATE[a], why))
    sys.path[:0] = [f'{UP}/fallback_rules', f'{UP}/sentence_structure_test']
    import from_spacy
    from_spacy.suggest.partners = lambda *_: ([], None)          # BERT's suggestions don't touch an answer
    with tempfile.TemporaryDirectory() as f:
        shutil.copy(f'{UP}/noun_rules/rules.pl', f)
        shutil.copy(f'{UP}/fallback_rules/defaults.pl', f)
        from_spacy.HERE = f
        asked = {}
        for k, (s, name, way, _) in enumerate(ROLES):
            mine, other = (['doer'], ['acted']) if way == 'by' else (['acted'], ['doer'])
            asked[f'r{k}'] = {'anchor': name, 'thing': None, 'actions': [[r'occup(y|ies|ied|ying)\b', mine, [], other]]}
            with open(f'{f}/r{k}.json', 'w') as g:
                json.dump({'query': 'Countries did it.', 'top': [{'id': 's', 'text': s, 'cosine': 1}]}, g)
        lines, found, _ = from_spacy.facts(md, asked, f, {})
        told = {e: v for (e, *_), v in zip(found, map(from_spacy.run(lines).get, range(len(found))))}
    for k, (s, name, way, want) in enumerate(ROLES):
        a, why = told[f'r{k}'][:2]
        out.append(('roles', s, f"{name} {'occupied one' if way == 'by' else 'was occupied by one'}", want, STATE[a], why))
    sys.modules.pop('arms', None)          # two prototypes have a module of this name
    claims = load('claims_read', 'sentence_claims/read.py')
    for (s, b, want), a in zip(CLAIMS, claims.ask(sm, [(s, b) for s, b, _ in CLAIMS])):
        out.append(('claims', s, b, want, STATE[a], a))
    return out


def edges(folder):
    """"At least K units" against "more than" the same length, typed in metres: how often do today's amounts say yes?"""
    from fractions import Fraction
    read = amounts(folder)
    exact = {'km': Fraction(1000), 'cm': Fraction(1, 100), 'mm': Fraction(1, 1000), 'miles': Fraction(1609344, 1000), 'feet': Fraction(3048, 10000), 'yards': Fraction(9144, 10000), 'inches': Fraction(254, 10000)}
    asked = [(k, u) for u in exact for k in range(1, 400)]

    def tree(k, u):
        words = zip(['the', 'wall', 'is', 'at', 'least', str(k), u, 'long', '.'], [('det', 'det', 1), ('noun', 'nsubj', 2), ('aux', 'root', 2), ('adv', 'advmod', 5), ('adv', 'advmod', 5),
                                                                                ('num', 'nummod', 6), ('noun', 'npadvmod', 7), ('adj', 'acomp', 2), ('punct', 'punct', 2)])
        return [Word(i=i, lower_=w, pos_=p, dep_=d, head=Word(i=h)) for i, (w, (p, d, h)) in enumerate(words)]
    said = read.answers([tree(*a) for a in asked], [(j, 1, 'length', 'more', float(k * exact[u])) for j, (k, u) in enumerate(asked)])
    return sum(a == 'yes' for a, _ in said), len(said)


def main():
    import spacy
    got = rows(spacy.load('en_core_web_md'), spacy.load('en_core_web_sm'))
    for name, s, q, want, now, why in got:
        print('ok   ' if now == want else 'BREAK', f'{name:8} {s}\n      asked: {q}\n      wants: {want}   today: {now} ({why})')
    print('\n' + '\n'.join(f'{n}: {sum(r[0] == n and r[3] != r[4] for r in got)} of {sum(r[0] == n for r in got)} break' for n in dict.fromkeys(r[0] for r in got)))
    print('\n"At least K units" says "more than" the same length, typed in metres:')
    for folder, what in (('amounts', 'the rules of the locked test, which keep no open or closed ends'), ('amounts_learned', 'the newer rules, which keep them, with rounded numbers')):
        print('  %s: %d of %d (%s)' % (folder, *edges(folder), what))


if __name__ == '__main__':
    main()

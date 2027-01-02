#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Every use that a word can have, and how common each use is. No context is looked at.

WNDB=<WordNet 3.0 folder> python words.py saw plans cut
Short function words are listed here. For the rest, WordNet gives the uses and their counts, and the ending gives the form.
"""
import collections
import functools
import os
import re
import sys

FIXED = {
    'det': "the a an some any no every each all both this that these those another many several few most such either neither my your his her its our their whose",
    'pron': "he she it they we i you him them us me himself herself itself themselves this that these those one who everyone someone others many some",
    'prep': "of in on at by for from with to into onto over under after before during between among against through throughout across around about as "
            "near within without since until like along behind beyond above below toward towards upon via per despite including alongside outside inside off up down out",
    'modal': "will would can could may might must shall should", 'not': "not n't", 'conj': "and or but nor yet &", 'rel': "who which that whom where when while if because although though whether how why what than so since as after before until",
    'be(pres)': "is are am 're", 'be(past)': "was were", 'be(base)': "be", 'be(part)': "been", 'be(ing)': "being", 'have(pres)': "has have", 'have(past)': "had",
    'have(base)': "have", 'do': "do does did", 'to': "to", 'poss': "'s '", 'adv': "also not only then now there here however later often still never ever just even too very so once again soon already originally",
    # "Had" and "did" as main verbs come second to their use as helpers.
    'verb(past)': "had did", 'verb(pres)': "has have does", 'verb(base)': "have do", 'verb(part)': "had done",
}
ONLY_FIXED = set(' '.join(FIXED[k] for k in ('modal', 'not', 'be(pres)', 'be(past)', 'be(base)', 'be(part)', 'be(ing)', 'have(pres)', 'have(past)', 'do', 'to', 'conj', 'rel', 'det', 'pron', 'prep', 'poss', 'adv')).split())
SAME = set('cut put set hit let shut cost spread split hurt quit cast broadcast burst bid rid shed thrust upset read'.split())
BASE_PART = {'come', 'become', 'run', 'overcome'}
NUMBERS = set('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy '
              'eighty ninety hundred thousand million billion'.split())
MONTHS = set('january february march april may june july august september october november december'.split())


@functools.lru_cache(1)
def wordnet():
    db, count, forms, back = os.environ['WNDB'], collections.defaultdict(collections.Counter), collections.defaultdict(set), collections.defaultdict(set)
    for line in open(f'{db}/index.sense', encoding='utf-8'):
        key, _, _, n = line.split()
        lemma, rest = key.split('%')
        if '_' not in lemma:
            count[lemma][{'1': 'noun', '2': 'verb', '3': 'adj', '4': 'adv', '5': 'adj'}[rest[0]]] += int(n)
            count[lemma][{'1': 'noun', '2': 'verb', '3': 'adj', '4': 'adv', '5': 'adj'}[rest[0]]] += .2
    for line in open(f'{db}/verb.exc', encoding='utf-8'):
        form, *lemmas = line.split()
        for x in lemmas:
            if not form.endswith('ing') and '_' not in form:
                forms[x].add(form)
            elif form.endswith('ing'):
                back[form].add((x, 'ing'))
    for x, some in forms.items():
        part = {f for f in some if f.endswith(('en', 'wn')) or len(some) > 1 and f.endswith(('n', 'ne'))}
        part = part or {f for f in some if len(some) > 1 and 'u' in f}                 # sung, but not undertook or underwent
        for f in some:
            if f in part:
                back[f].add((x, 'part'))
            else:
                back[f].add((x, 'past'))
                if not part and x not in BASE_PART:
                    back[f].add((x, 'part'))
    for line in open(f'{db}/noun.exc', encoding='utf-8'):
        form, *lemmas = line.split()
        for x in lemmas:
            back[form].add((x, 'noun'))
    return count, back


def lemmas(w):
    """(lemma, form) pairs for the word as a verb or a noun."""
    count, back = wordnet()
    out = set(back.get(w, ()))
    if w in count:
        out |= {(w, 'base'), (w, 'noun')} | ({(w, 'past'), (w, 'part')} if w in SAME else set()) | ({(w, 'part')} if w in BASE_PART else set())
    for end, new, forms in (('s', '', ('pres', 'noun')), ('es', '', ('pres', 'noun')), ('ies', 'y', ('pres', 'noun')), ('ed', '', ('past', 'part')), ('ed', 'e', ('past', 'part')),
                            ('ied', 'y', ('past', 'part')), ('ing', '', ('ing',)), ('ing', 'e', ('ing',))):
        if w.endswith(end) and len(w) > len(end) + 1:
            x = w[:-len(end)] + new
            for y in {x, x[:-1] if end in ('ed', 'ing') and x[-1:] == x[-2:-1] else x}:
                if y in count and not (end == 's' and w.endswith('ss')):
                    out |= {(y, f) for f in forms}
    return out


def uses(word, first=False):
    """[(class, share)], the shares adding to 1 over noun, verb, adjective, adverb and name."""
    w = word.lower()
    if not any(c.isalnum() for c in w) and w not in ("'", '&'):
        return [({',': 'comma', '(': 'open', ')': 'close', '[': 'open', ']': 'close', '–': 'dash', '—': 'dash', '-': 'hyphen', '$': 'money', '€': 'money', '£': 'money', '"': 'quote', '“': 'quote', '”': 'quote'}.get(w, 'stop'), 1.0)]
    out = [(k, .5 if k.startswith('verb') else 1.0) for k, v in FIXED.items() if w in v.split()]
    if w in ONLY_FIXED and w not in NUMBERS and (first or not word[0].isupper() or w == 'i'):
        return out
    if w[0].isdigit() or w in NUMBERS or w.split('-')[0] in NUMBERS and w.split('-')[-1] in NUMBERS:
        return out + [('num', 1.0)] + ([] if re.match(r'(1\d|20)\d\d$', w) else [('count', 1.0)])     # 1986, 14 clinics
    if word[0].isupper() and not first or w in MONTHS and word[0].isupper():
        return [('name', 1.0)]
    count, _ = wordnet()
    score = collections.Counter()
    for x, f in lemmas(w) or lemmas(re.sub(r'(?<=.)s(?=(e|es|ed|ing|ation|ations)$)', 'z', w)):
        if f == 'noun':
            score['noun'] = max(score['noun'], count[x]['noun'])
        elif count[x]['verb']:
            score[f'verb({f})'] = max(score[f'verb({f})'], count[x]['verb'])
    for k in ('adj', 'adv'):
        score[k] = count[w][k] if w in count else 0
    if w.endswith('ly') and not score['adj']:
        score['adv'] += .2
    if first and word[0].isupper():
        score['name'] = .5 if +score else 1
    score = +score
    if not score:
        score['name' if word[0].isupper() else 'noun'] = 1
        if '-' in w:
            score['adj'] = 1
    # The forms of one verb share its count.
    group = collections.Counter()
    for k, n in score.items():
        group[k.split('(')[0]] = max(group[k.split('(')[0]], n)
    total = sum(group.values())
    out = dict(out)
    for k in score:
        if group[k.split('(')[0]] / total > .001:
            out[k] = max(out.get(k, 0), group[k.split('(')[0]] / total)
    return list(out.items())


if __name__ == '__main__':
    for x in sys.argv[1:]:
        print(x, [(k, round(v, 2)) for k, v in uses(x)])

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A test apart from the searches: does the model, or Prolog, notice who did it and to whom?

    python3 direction.py sample CORPUS.jsonl.gz WORK_DIR > direction.json    # sentences where one name acts on another
    python3 direction.py packets OUT_DIR [direction_2]                       # statements for the blind readers A and B
    BERT_DIR=... MNLI_DIR=... python3 direction.py run ANSWER_DIR [direction_2]   # on the pairs both readers settle

direction.json showed a gap in one Prolog rule, which is now closed. direction_2.json was drawn after that. run saves
every statement's score, votes and Prolog answer, with the hashes of what it read, in run/.

Each sentence says that X did something to Y, or that Y had it done by X, with a verb that doesn't hold both ways by
itself. Four statements go with it: the names the right way round and the wrong way round, and the same two with one
side left open, as a search has it ("At least one of the companies acquired Y"). WORK_DIR holds the new searches'
sentences, whose paragraphs are left out.
"""
import collections
import glob
import gzip
import json
import os
import random
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, EACH, MOST = 20261227, 3, 80
# past form -> (all its forms, what the doer and the other side are called)
VERBS = {'acquired': ('acquir\\w+', 'companies'), 'bought': ('b(uy|uys|uying|ought)\\b', 'companies'),
         'sued': ('su(e|es|ed|ing)\\b', 'parties'), 'defeated': ('defeat\\w*', 'sides'), 'beat': ('beat\\w*', 'sides'),
         'invaded': ('invad\\w+', 'countries'), 'attacked': ('attack\\w*', 'parties'), 'annexed': ('annex\\w*', 'countries'),
         'conquered': ('conquer\\w*', 'countries'), 'succeeded': ('succe\\w+', 'people'), 'replaced': ('replac\\w+', 'people'),
         'criticized': ('critici\\w+', 'people'), 'taught': ('t(each|eaches|eaching|aught)\\b', 'people'),
         'hired': ('hir(e|es|ed|ing)\\b', 'people'), 'killed': ('kill\\w*', 'people')}
PASSIVE = {'beat': 'beaten'}
NAME = r"(?:the )?[A-Z][\w.'&-]*\w(?: (?:of |and )?[A-Z][\w.'&-]*\w)*"
NOT_NAMES = re.compile(r"(?:He|She|It|They|We|You|This|That|These|Those|Who|His|Her|Their|After|When|Before|While|As|In|On|At|If|"
                       r"Since|Although|Though|Because|Once|Then|But|And|Until|By|For|From|With|There|One)\b")
END = r"(?=[,.;]| (?:in|on|by|to|for|and|at|after|with|during|who|as|from|when|while|over|before|because|but)\b)"


def find(text):
    """(verb, doer, other, passive) of the first plain pattern in a sentence, or None."""
    for verb in VERBS:
        for passive, middle in ((False, verb), (True, f'(?:was|were) {PASSIVE.get(verb, verb)} by')):
            m = re.search(rf'(?<![\w-])({NAME}) {middle} ({NAME}){END}', text)
            if m and not NOT_NAMES.match(m[1]) and not NOT_NAMES.match(m[2]):
                return (verb, m[2], m[1], True) if passive else (verb, m[1], m[2], False)


def statements(verb, doer, other):
    kind = VERBS[verb][1]

    def say(s):
        return s[0].upper() + s[1:] + '.'
    return {'names': [say(f'{doer} {verb} {other}'), say(f'{other} {verb} {doer}')],
            'open side': [say(f'at least one of the {kind} {verb} {other}'), say(f'{other} {verb} at least one of the {kind}')]}


def sample(corpus, work):
    import spacy
    nlp = spacy.blank('en')
    nlp.add_pipe('sentencizer')
    skip = {s.split('#')[0] for f in glob.glob(f'{work}/*.json') for s, _ in json.load(open(f))['rows']}
    groups = collections.defaultdict(list)
    some = re.compile('|'.join(rf'\b{PASSIVE.get(v, v)} by [A-Zt]|\b{v} (?:the )?[A-Z]' for v in VERBS))
    for line in gzip.open(corpus, 'rt'):
        if not some.search(line):
            continue
        r = json.loads(line)
        if r['_id'] in skip:
            continue
        for s in nlp(' '.join(r['text'].split())).sents:
            got = find(s.text) if 8 <= len(s.text.split()) <= 40 and some.search(s.text) else None
            if got and got[1] != got[2]:
                groups[got[0], got[3]].append((s.text.strip(), *got, r['_id'], r['title']))
    rng, out = random.Random(SEED), []
    for key in sorted(groups):
        rows = sorted(set(groups[key]))
        rng.shuffle(rows)
        out += rows[:EACH]
    rng.shuffle(out)
    print('[\n' + ',\n'.join(json.dumps({'text': t, 'verb': v, 'doer': d, 'other': o, 'passive': p, 'source': i, 'title': n}, ensure_ascii=False)
                             for t, v, d, o, p, i, n in out[:MOST]) + '\n]')


def load(which):
    return json.load(open(f'{HERE}/{which}.json'))


def asks(which='direction'):
    """[(row, form, 0 right way or 1 wrong way, statement)]"""
    return [(i, form, way, s) for i, r in enumerate(load(which))
            for form, two in statements(r['verb'], r['doer'], r['other']).items() for way, s in enumerate(two)]


def order(reader, which='direction'):
    out = asks(which)
    random.Random(f'{SEED} {reader}').shuffle(out)
    return out


def packets(target, which='direction'):
    rows = load(which)
    for reader in 'AB':
        with open(f'{target}/{which}_{reader}.txt', 'w') as f:
            for n, (i, _, _, s) in enumerate(order(reader, which), 1):
                f.write(f"{n}. SENTENCE: {rows[i]['text']}\n   STATEMENT: {s}\n")


def votes(folder, reader, which='direction'):
    lines = [line.split() for line in open(f'{folder}/{which}_{reader}.ans') if line.strip()]
    said, keys = dict(lines), order(reader, which)
    if len(lines) != len(keys) or set(said) != {str(n) for n in range(1, len(keys) + 1)} or not set(said.values()) <= {'yes', 'no', 'unsure'}:
        raise ValueError(f'reader {reader} has not answered every statement once')
    return {k[:3]: said[str(n)] for n, k in enumerate(keys, 1)}


def prolog(rows):
    """rules.pl's answer to each open-side statement, from spaCy's parse."""
    import spacy
    import from_spacy
    words = {}
    with tempfile.TemporaryDirectory() as d:
        for i, r in enumerate(rows):
            for way, (mine, open_) in enumerate((('acted', 'doer'), ('doer', 'acted'))):
                words[f'{i}.{way}'] = {'anchor': re.escape(r['other']), 'thing': None,
                                       'actions': [[VERBS[r['verb']][0], [mine], [], [open_]]]}
                json.dump({'query': f"{r['doer']} {r['verb']} {r['other']}.", 'top': [{'id': 's', 'cosine': 0., 'text': r['text']}]},
                          open(f'{d}/{i}.{way}.json', 'w'))
        lines, found, _ = from_spacy.facts(spacy.load('en_core_web_md'), words, d, {})
        told = from_spacy.run(lines)
    out = {e: told[n][0] for n, (e, *_) in enumerate(found)}
    return {tuple(map(int, e.split('.'))): out.get(e, 'no words') for e in words}


def run(folder, which='direction'):
    import freeze
    import wording
    rows, a, b = load(which), votes(folder, 'A', which), votes(folder, 'B', which)
    kept = {f: [i for i in range(len(rows)) if a[i, f, 0] == b[i, f, 0] == 'yes' and a[i, f, 1] == b[i, f, 1] == 'no']
            for f in ('names', 'open side')}
    keys = asks(which)
    model = dict(zip([k[:3] for k in keys], wording.Entail(os.environ['MNLI_DIR'])([(rows[i]['text'], s) for i, _, _, s in keys])))
    told = prolog(rows)
    files = [f'{HERE}/{which}.json', f'{HERE}/wording.py', f'{HERE}/../fallback_rules/rules.pl', f'{HERE}/../fallback_rules/from_spacy.py',
             *(f'{folder}/{which}_{x}.ans' for x in 'AB')]
    with open(f'{HERE}/run/{which}_scores.json', 'w') as f:
        json.dump({'sha256': {os.path.basename(p): freeze.sha(p) for p in files}, 'model': wording.SHA256,
                   'statements': [{'row': i, 'form': form, 'way': 'wrong' if way else 'right', 'statement': s, 'A': a[i, form, way],
                                   'B': b[i, form, way], 'model': model[i, form, way],
                                   **({'prolog': told[i, way]} if form == 'open side' else {})} for i, form, way, s in keys]},
                  f, indent=0, ensure_ascii=False)
    print(len(rows), 'sentences; readers agree on', sum(a[k] == b[k] for k in a), 'of', len(a), 'statements')
    for f, ids in kept.items():
        yes, no = [model[i, f, 0] for i in ids], [model[i, f, 1] for i in ids]
        print(f"\n{f}: {len(ids)} sentences where both readers say the right way holds and the wrong way doesn't")
        print(f'  model calls the right way implied {sum(x > 0 for x in yes)}, the wrong way implied {sum(x > 0 for x in no)}, '
              f'scores the right way higher {sum(x > y for x, y in zip(yes, no))}')
    ids = kept['open side']
    for way, name in ((0, 'right way'), (1, 'wrong way')):
        print(f'  Prolog, {name}:', dict(collections.Counter(told[i, way] for i in ids)))
    print('  of the', sum(model[i, 'open side', 1] > 0 for i in ids), 'wrong ways that the model accepts, Prolog says',
          dict(collections.Counter(told[i, 1] for i in ids if model[i, 'open side', 1] > 0)))


if __name__ == '__main__':
    {'sample': sample, 'packets': packets, 'run': run}[sys.argv[1]](*sys.argv[2:])

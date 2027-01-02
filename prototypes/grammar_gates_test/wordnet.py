# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""WordNet 3.0's kinds of verb and noun: the first meaning that it lists decides, without a look at the sentence.

The file is nltk_data's packages/corpora/wordnet.zip, pinned by hash."""
import functools
import hashlib
import re
import zipfile

SHA256 = 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
ENDINGS = {'verb': (('ied', 'y'), ('ies', 'y'), ('ed', 'e'), ('ed', ''), ('es', 'e'), ('es', ''), ('ing', 'e'), ('ing', ''), ('s', '')),
           'noun': (('ies', 'y'), ('ses', 's'), ('xes', 'x'), ('zes', 'z'), ('ches', 'ch'), ('shes', 'sh'), ('men', 'man'), ('s', ''))}


class WordNet:
    def __init__(self, path):
        with open(path, 'rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != SHA256:
                raise SystemExit(f'{path} is not the pinned WordNet file')
        z = zipfile.ZipFile(path)

        def lines(name):
            return [x for x in z.read(f'wordnet/{name}').decode().splitlines() if x and not x.startswith(' ')]
        names = dict(x.split('\t')[:2] for x in lines('lexnames'))
        self.kinds, self.odd = {}, {}
        for pos in ENDINGS:
            where = {x[:8]: names[x.split(' ', 2)[1]] for x in lines(f'data.{pos}')}
            self.kinds[pos] = {}
            for x in lines(f'index.{pos}'):
                part = x.split()
                self.kinds[pos][part[0]] = where[part[-int(part[2])]].split('.')[1]
            self.odd[pos] = dict(x.split()[:2] for x in lines(f'{pos}.exc'))

    @functools.lru_cache(None)
    def lemma(self, pos, word):
        """The dictionary form, or the word itself where WordNet has none."""
        word, known = word.lower(), self.kinds[pos]
        if word in self.odd[pos]:
            return self.odd[pos][word]
        if word in known and not (pos == 'verb' and word.endswith('ed')):
            return word
        tries = [word[:-len(a)] + b for a, b in ENDINGS[pos] if word.endswith(a)]
        if pos == 'verb':                                                       # planned, programmed
            tries += [re.sub(r'(.)\1ed$', r'\1', word)]
        return next((t for t in tries if t in known), word)

    def kind(self, pos, lemma):
        """One of WordNet's 15 kinds of verb or 26 of noun, or 'unlisted'."""
        return self.kinds[pos].get(lemma.lower().replace(' ', '_'), 'unlisted')

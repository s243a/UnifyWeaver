#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Part A: find real clauses that the grammar might read, and say what kind each word is.

    python3 gather.py find CORPUS_DIR WORK       # relever/data/corpus at ed075c6; writes WORK/found_N.jsonl
    python3 gather.py words WORK WORDNET_ZIP     # writes WORK/words.jsonl, for readings.pl

WORK is outside any repository: it holds sentences. Nothing here knows an arm, a
score or a judge. A clause is named by its paragraph and the characters where it
starts and ends, so that the text can be found again and needn't be copied."""
import glob
import gzip
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

MODEL = ('en_core_web_sm', '3.8.0')
SHORTEST, LONGEST, SENTENCE = 4, 16, 60         # words of a clause; words of the sentence around it
SHARE = 4                                       # one in so many of the cut "verbed to" clauses, by hash
FUNCTION = {'the': 'the', 'a': 'a', 'an': 'a', 'some': 'some', 'to': 'to', 'was': 'was', 'were': 'were', 'by': 'by', 'that': 'that'}
# Words that the grammar has no place for. A clause with one is never read.
NO_PLACE = set('''and or but of in on at for from with as is are be been being has have had he she it they we you i his her
its their our my your him them us who which what when where while whom whose this these those there not no nor if then than so
because into onto over under after before during between among through about against within without upon up down out off also
only both each all any many much more most other such own same very can could will would shall should may might must do does did
however although though since until per via one two three four five six seven eight nine ten first second third several few
another either neither every along across around near behind above below toward towards despite except like unlike just even
still yet already later early again once here now often usually sometimes never always'''.split())
SENTENCES = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“])')
NOT_AN_END = re.compile(r'(?:\b(?:[A-Z]|St|vs|Mt|Jr|Sr|Dr|Mr|Mrs|Ms|Inc|Ltd|Co|Corp|Gen|Col|Lt|Rev|Prof|Gov|Sen|Rep|Capt|Maj|Sgt|Bros|No|'
                        r'Vol|Ft|Ave|Hon|Adm|Cmdr|Univ|Dept|Assn|approx|ca|etc|al|Ph|Ch|Art|Op|ed|Met|e\.g|i\.e|[a-z]))\.$')
CUTS = re.compile(r'[,;:()"“”–—]|\s(?:and|but|or)\s')
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
TO = re.compile(r'\b(?:\w+ed|went|came|ran|led|fled|flew|drove|rode|fell|rose|got|took|spoke|wrote|sold|sent|gave|grew|swam|held) to\b')


def sentences(title, text):
    """(start, sentence) in the paragraph with its spaces made single and its title taken off."""
    body = ' '.join(text.split())
    if body.startswith(title):
        body = body[len(title):].lstrip(' .')
    start, at = 0, 0
    for m in [*SENTENCES.finditer(body), None]:
        end = m.start() if m else len(body)
        if m and NOT_AN_END.search(body, max(at, end - 12), end):
            continue
        yield at, body[at:end]
        at = m.end() if m else end


def plain(clause):
    words = clause.split(None, LONGEST + 1)
    return (SHORTEST <= len(words) <= LONGEST and all(WORD.fullmatch(w) for w in words)
            and not any(w.lower() in NO_PLACE for w in words))


def clauses(sentence):
    """(start, clause, whether it's the whole sentence). Cut clauses only for the
    shapes that whole sentences hardly have: "verbed to", and "that"."""
    if not sentence.endswith('.') or len(sentence) > 2000:
        return
    rare = ' that ' in sentence or (' to ' in sentence and TO.search(sentence))
    if not rare and len(sentence) > 400 or NOT_AN_END.search(sentence[-12:]):
        return
    if plain(sentence[:-1]):
        yield 0, sentence[:-1], True
        return
    if not rare or len(sentence.split()) > SENTENCE:
        return
    at = 0
    for m in [*CUTS.finditer(sentence), None]:
        piece = sentence[at:m.start() if m else len(sentence) - 1]
        start = at + len(piece) - len(piece.lstrip())
        piece = piece.strip()
        if plain(piece) and (TO.search(piece) or ' that ' in piece):
            rare = ' that ' in piece or piece.count(' to ') > 1
            if rare or int(hashlib.sha256(piece.encode()).hexdigest()[:8], 16) % SHARE == 0:
                yield start, piece, False
        at = m.end() if m else at


def find_part(path):
    out = []
    for line in gzip.open(path, 'rt'):
        row = json.loads(line)
        for at, sentence in sentences(row['title'], row['text']):
            for start, clause, whole in clauses(sentence):
                out.append({'paragraph': row['_id'], 'article': row['title'], 'sentence_at': at, 'at': start, 'whole': whole,
                            'clause': clause, 'sentence': sentence})
    return out


def find(corpus, work):
    paths = sorted(glob.glob(f'{corpus}/*.gz'))
    with ProcessPoolExecutor(4) as pool:
        for n, rows in enumerate(pool.map(find_part, paths)):
            with open(f'{work}/found_{n}.jsonl', 'w') as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
            print(paths[n].split('/')[-1], len(rows), 'clauses,', sum(r['whole'] for r in rows), 'whole sentences')


NP = '(?:D?J{0,2}N)'
CLAUSE = f'(?:h(?:V{NP}|Vt{NP}(?:tB{NP})?|wPb{NP}|{NP}V))'
PHRASE = f'(?:{NP}{CLAUSE}?)'
SHAPES = re.compile(f'{PHRASE}(?:V{PHRASE}|wPb{PHRASE}|Vt{PHRASE}(?:tB{PHRASE})?)')
CODE = {'VBD': 'V', 'VBN': 'P', 'VB': 'B', 'JJ': 'J', 'NN': 'N', 'NNS': 'N', 'NNP': 'N', 'NNPS': 'N'}
LETTER = {'the': 'D', 'a': 'D', 'an': 'D', 'some': 'D', 'to': 't', 'by': 'b', 'that': 'h', 'was': 'w', 'were': 'w'}


def units(tokens):
    """The tagger's words, with a noun and the nouns right before it as one: [[letter, [token, ...]], ...]"""
    out = []
    for t in tokens:
        letter = LETTER.get(t.lower_) or CODE.get(t.tag_, 'x')
        if letter == 'N' and out and out[-1][0] == 'N':
            out[-1][1].append(t)
        else:
            out.append([letter, [t]])
    return out


def words_part(job):
    """Word rows of the clauses whose tags could fit one of the grammar's
    sentences. This only saves time: the grammar decides."""
    import spacy
    path, wordnet_zip = job
    from wordnet import WordNet
    net, nlp = WordNet(wordnet_zip), spacy.load(MODEL[0])
    if nlp.meta['version'] != MODEL[1]:
        raise SystemExit(f'{MODEL[0]} {nlp.meta["version"]}, not {MODEL[1]}')
    rows = [json.loads(x) for x in open(path)]
    fits = []
    with nlp.select_pipes(enable=['tok2vec', 'tagger']):
        for doc, row in zip(nlp.pipe((r['sentence'] for r in rows), batch_size=256), rows):
            span = doc.char_span(row['at'], row['at'] + len(row['clause']))
            if span is not None and SHAPES.fullmatch(''.join(u for u, _ in units(span))):
                fits.append(row)
    out = []
    for doc, row in zip(nlp.pipe((r['sentence'] for r in fits), batch_size=256), fits):
        span, words = doc.char_span(row['at'], row['at'] + len(row['clause'])), []
        for letter, tokens in units(span):
            text, last = ' '.join(t.text for t in tokens), tokens[-1]
            word = {'text': text, 'is': letter}
            if letter in 'Dtbhw':
                word['function'] = FUNCTION[last.lower_]
            elif letter == 'J':
                word['lemma'] = last.lower_
            elif letter == 'N':
                word.update(lemma=net.lemma('noun', last.text), plural=last.tag_ in ('NNS', 'NNPS'),
                            name=last.tag_ in ('NNP', 'NNPS'), entity=last.ent_type_)
                known = net.kind('noun', word['lemma'])
                word['type'] = (f'name:{ENTITY.get(last.ent_type_, "other")}' if word['name'] else known)
            else:
                word.update(lemma=net.lemma('verb', last.text))
                word['kind'] = net.kind('verb', word['lemma'])
            words.append(word)
        out.append({**row, 'words': words})
    return out


ENTITY = {'PERSON': 'person', 'GPE': 'place', 'LOC': 'place', 'FAC': 'place', 'ORG': 'organization', 'NORP': 'organization'}


def words(work, wordnet_zip):
    paths = sorted(glob.glob(f'{work}/found_*.jsonl'))
    with ProcessPoolExecutor(4) as pool, open(f'{work}/words.jsonl', 'w') as f:
        for path, rows in zip(paths, pool.map(words_part, [(p, wordnet_zip) for p in paths])):
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
            print(path.split('/')[-1], len(rows), 'could fit')


if __name__ == '__main__':
    {'find': find, 'words': words}[sys.argv[1]](*sys.argv[2:])

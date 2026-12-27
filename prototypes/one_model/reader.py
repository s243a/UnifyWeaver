#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""BERT and the Prolog rules as one PyTorch model that says who did what to whom.

BERT_DIR=... WNDB=... python reader.py "Maria thanked the driver because he had waited."

    text -> BERT, once -> a small layer scores each word's use (trained through the rules, rules_train.py) -> Prolog reads each sentence with those uses
         -> its table of actions and nouns comes back -> BERT's attention heads vote on the subject of each joined
            clause and on what each pronoun means, among the nouns in the table

spaCy's trained parser isn't used. Its fixed splitting rules still cut the text into words and sentences.
"""
import functools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
for x in ('attention_links', 'clause_rules', 'trained_heads'):
    sys.path.insert(0, os.path.join(HERE, '..', x))
import artifacts                                                           # noqa: E402
import use_layer                                                           # noqa: E402
import whose_train                                                         # noqa: E402
import words                                                               # noqa: E402
from bert_uses import CLASSES, CONTENT                                     # noqa: E402

LEAST = .03                                                                # a use with less than this isn't tried
JOINS = {'short_passive', 'short_ing', 'relative', 'and_verb', 'and_passive', 'and_active', 'and_base', 'to_verb', 'to_passive', 'ing', 'opening'}
LINKED = {'he', 'she', 'it', 'they', 'him', 'her', 'them', 'his', 'its', 'their'}


@functools.lru_cache(1)
def splitter():
    import spacy
    nlp = spacy.blank('en')                                                # rules only, nothing trained
    nlp.add_pipe('sentencizer')
    return nlp


def pieces(doc, offsets):
    """The word pieces of each word."""
    owner, out = {}, [[] for _ in doc]
    for t in doc:
        owner.update(dict.fromkeys(range(t.idx, t.idx + len(t)), t.i))
    for p, (a, b) in enumerate(offsets):
        if b > a and a in owner:
            out[owner[a]].append(p)
    return out


def uses(word, first, scores, least=LEAST):
    """[(use, share)]: the word table says what is possible, BERT and the table how likely each use is."""
    u = words.uses(word.replace('’', "'"), first)
    several = {k: s for k, s in u if k.split('(')[0] in CONTENT}
    if len(several) < 2:
        return u
    v = {k: float(scores[CLASSES.index(k)].detach()) * s for k, s in several.items()}
    total = sum(v.values()) or 1
    v = {k: x / total for k, x in v.items()}
    # After a helper the grammar adds the two shares up ("has played"), so a rare participle stays while the past form does.
    enough = {k: x + (v.get('verb(past)', 0) if k == 'verb(part)' else 0) for k, x in v.items()}
    return [x for x in u if x[0] not in several] + [(k, x) for k, x in v.items() if enough[k] >= min(least, max(v.values()))]


def tables(sentences, ask=()):
    """Prolog's [actions, nouns] for each sentence, places counted from 1. sentences: [[(word, uses)]]

    ask=('readings',) gives every reading and what it rests on instead.
    """
    lines = [json.dumps(s) for s in sentences]

    def run(part):
        if not part:
            return []
        r = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/table.pl', '--', *ask], input='\n'.join(part) + '\n', capture_output=True, text=True, timeout=300)
        assert not r.returncode and not r.stderr, r.stderr[:2000]
        return [json.loads(x) for x in r.stdout.splitlines()]
    out, n = [None] * len(lines), min(4, len(lines) // 8 + 1)
    with ThreadPoolExecutor(n) as pool:
        for i, some in enumerate(pool.map(run, [lines[i::n] for i in range(n)])):
            out[i::n] = some
    return out


class Text:
    """What one pass of BERT leaves of a text: its words, their uses, and the attention between words."""

    def __init__(self, doc, words_, attention, states, scores):
        self.doc, self.pieces, self.attention, self.states, self.scores = doc, words_, attention, states, scores
        self.sentences = [s for s in doc.sents]

    def lines(self):
        return [[(t.lower_, uses(t.text, t.i == s.start, self.scores[t.i])) for t in s] for s in self.sentences]

    def table(self, rows):
        """Take in Prolog's table, with places counted from 0 in the whole text."""
        def at(s, x):
            return s.start + x - 1 if isinstance(x, int) else None
        self.acts = [[(r, at(s, v), at(s, a), at(s, o), x) for r, v, a, o, x in acts] for s, (acts, _) in zip(self.sentences, rows)]
        self.nouns = [[(at(s, h), kind, x) for h, kind, x in nouns] for s, (_, nouns) in zip(self.sentences, rows)]


class Reader(nn.Module):
    def __init__(self, bert, tokenizer, layer, pronoun, subject):
        super().__init__()
        self.bert, self.tok = bert, tokenizer
        self.at = layer['layer']
        self.layer = {k: v for k, v in layer.items() if k != 'layer'}
        self.pronoun, self.subject = nn.Parameter(pronoun.float()), nn.Parameter(subject.float())

    @classmethod
    def load(cls, layer=f'{HERE}/run/rules_layer.pt'):
        import bert
        c = os.path.join(HERE, '..')
        with open(f'{c}/trained_heads/run/weights.json') as f:
            pronoun = torch.tensor(json.load(f))
        return cls(bert.model().bert, bert.tokenizer(), artifacts.learned(layer, 'use_layer'), pronoun, artifacts.learned(f'{c}/clause_rules/run/whose.pt', 'whose')['weights'])

    def look(self, text):
        """BERT, once."""
        return self.look_together([text])[0]

    def look_together(self, texts):
        """BERT, once for several texts. Only BERT and the step from word pieces to words run on BERT's device.

        What comes back is on the CPU, where Prolog is and where the votes are too small to gain from a GPU.
        """
        docs, codes, ids, mask = self.encode(texts)
        return [self.score(*x) for x in self.to_words(docs, codes, self.attend(ids, mask))]

    def encode(self, texts):
        docs, codes = [splitter()(x) for x in texts], [self.tok.encode(x) for x in texts]
        if max(len(e.ids) for e in codes) > 512:
            raise ValueError('at most 512 word pieces')
        pad = functools.partial(nn.utils.rnn.pad_sequence, batch_first=True)
        return docs, codes, pad([torch.tensor(e.ids) for e in codes]), pad([torch.ones(len(e.ids), dtype=torch.long) for e in codes])

    def attend(self, ids, mask):
        device = self.bert.device
        return self.bert(ids.to(device), attention_mask=mask.to(device), output_attentions=True, output_hidden_states=True)

    def to_words(self, docs, codes, out):
        """For each text: its document, the pieces of each word, and on the CPU the attention between words and the words' states."""
        from bert_uses import LAYERS
        device, got = self.bert.device, []
        for k, (doc, e) in enumerate(zip(docs, codes)):
            w, n = pieces(doc, e.offsets), len(e.ids)
            mean, total = torch.zeros(len(w), n), torch.zeros(n, len(w))
            for i, some in enumerate(w):
                if some:
                    mean[i, some], total[some, i] = 1 / len(some), 1
            mean, total = mean.to(device), total.to(device)
            a = torch.cat([x[k, :, :n, :n] for x in out.attentions]).float()    # 144 heads, from, to
            got.append((doc, w, (mean @ a @ total).cpu(), (mean @ out.hidden_states[LAYERS[self.at]][k, :n].float()).cpu()))
        return got

    def score(self, doc, w, attention, states):
        return Text(doc, w, attention, states, use_layer.scores(self.layer, states))

    def pronoun_scores(self, t, i, nouns):
        return self.pronoun @ (t.attention[:, i, nouns] + .001).log()

    def subject_scores(self, t, k, act):
        """(candidates, their scores) for one joined clause."""
        rule, v, s, _, _ = act
        c = sorted({h for h, _, _ in t.nouns[k] if h != v} | {s})
        older = max((a for a in t.acts[k] if a[1] < v), key=lambda a: a[1], default=None)
        row = {'candidates': c, 'v': v, 'rule': rule, 'pick': s, 'before': [older[2], older[3]] if older else []}
        A = t.attention
        both = torch.cat([A[:, v, c], torch.stack([A[:, x, v] for x in c], 1)])
        return c, torch.cat([(both.T + .001).log(), whose_train.facts(row)], 1) @ self.subject

    def nouns_before(self, t, i):
        return [h for some in t.nouns for h, kind, _ in some if h < i and kind == 'noun' and t.pieces[h]]

    def finish(self, t):
        """(rule, verb, subject, object, strength of the reading, trust in the subject) and {pronoun: (noun, trust)}"""
        acts, links = [], {}
        for k, some in enumerate(t.acts):
            for a in some:
                rule, v, s, o, x = a
                p = 1.0
                if rule in JOINS and s is not None:
                    c, z = self.subject_scores(t, k, a)
                    q = z.softmax(0)
                    s, p = c[int(q.argmax())], float(q.max())
                acts.append((rule, v, s, o, x, p))
        for i in (w.i for w in t.doc if w.lower_ in LINKED and t.pieces[w.i]):
            n = self.nouns_before(t, i)
            if n:
                q = self.pronoun_scores(t, i, n).softmax(0)
                links[i] = n[int(q.argmax())], float(q.max())
        return acts, links

    def forward(self, texts, together=1):
        seen = [t for a in range(0, len(texts), together) for t in self.look_together(texts[a:a + together])]
        fill(seen)
        return [(t, *self.finish(t)) for t in seen]


def fill(texts):
    """One call to Prolog for all sentences of all texts."""
    rows = iter(tables([s for t in texts for s in t.lines()]))
    for t in texts:
        t.table([next(rows) for _ in t.sentences])


def show(t, acts, links):
    def name(i):
        if i is None:
            return '-'
        return f'{t.doc[i].text} = {t.doc[links[i][0]].text} ({links[i][1]:.2f})' if i in links else t.doc[i].text
    return [f'{name(s)} | {t.doc[v].text} | {name(o)}   [{rule}, reading {x:.2f}, subject {p:.2f}]' for rule, v, s, o, x, p in sorted(acts, key=lambda a: a[1])]


if __name__ == '__main__':
    with torch.inference_mode():
        for line in show(*Reader.load()(sys.argv[1:2])[0]):
            print(line)

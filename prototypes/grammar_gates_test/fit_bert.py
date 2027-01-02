#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How well each of the two fits the blank in "the ___ went to the store to buy milk".

    python3 fit_bert.py MODEL_DIR OUT.json practice|test     # bert-base-uncased, nothing in it is trained

The score of a word is how much likelier the model finds it in that blank than in
"the ___ was there": a word that is common everywhere gains nothing from that. A
word of several pieces has them masked one at a time, with the others in view.
OUT has the first one's score less the second one's. score_once.py runs it, once."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLAIN = 'the {} was there'


def asked(pair):
    """Each reading on its own: who went there, and to do that."""
    verb, place = pair['motion'], pair['place']
    return [(f'the {{}} {v} to the {place} to {pair["goal"]}', who) for v, who in zip(verb, (pair['first'], pair['second']))]


def score(model, tokenizer, frame, word):
    import torch
    left, right = frame.split('{}')
    before, pieces, after = (tokenizer.encode(x, add_special_tokens=False) for x in (left, word, right))
    ids = [tokenizer.cls_token_id, *before, *pieces, *after, tokenizer.sep_token_id]
    rows = torch.tensor([ids] * len(pieces))
    at = torch.arange(len(pieces)) + 1 + len(before)
    rows[torch.arange(len(pieces)), at] = tokenizer.mask_token_id
    with torch.no_grad():
        logs = model(rows).logits.log_softmax(-1)
    return float(logs[torch.arange(len(pieces)), at, torch.tensor(pieces)].sum())


def fit(model, tokenizer, pair):
    first, second = (score(model, tokenizer, frame, who) - score(model, tokenizer, PLAIN, who) for frame, who in asked(pair))
    return first - second


def main(folder, out, part):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    model, tokenizer = AutoModelForMaskedLM.from_pretrained(folder).eval(), AutoTokenizer.from_pretrained(folder)
    pairs = [p for p in json.load(open(f'{HERE}/pairs.json')) if p['part'] == part]
    with open(out, 'w') as f:
        json.dump({p['sentence']: fit(model, tokenizer, p) for p in pairs}, f, indent=0)


if __name__ == '__main__':
    main(*sys.argv[1:])

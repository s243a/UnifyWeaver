#!/usr/bin/env python3
"""Ask each search as a question of each of its sentences: which words answer it, and how strongly?

QA_DIR=... python qa.py WORDS.json CAND_DIR OUT.jsonl      # QA_DIR holds weights.bin, BERT_DIR vocab.txt

The model is BERT large trained on SQuAD 1.1 by its publishers. That set always has an answer in the text, so the
model never says "none here". Its raw score, start plus end, is used only to compare.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../attention_links', f'{HERE}/../sentence_structure_test']
import arms  # noqa: E402
import bert  # noqa: E402

SHA256 = 'f69d7b9496c8497c5da7f7a3829eab2367c5ba5ca468ec61e20987ee5f7a2053'   # of the file first downloaded, Dec 26 2026
LONGEST = 30                                                                  # pieces in an answer


def model():
    from transformers import BertConfig, BertForQuestionAnswering
    os.environ['BERT_DIR'], keep = os.environ['QA_DIR'], os.environ['BERT_DIR']
    bert.SHA256['weights.bin'], base = SHA256, bert.SHA256['weights.bin']
    try:
        weights = bert.read_weights()
    finally:
        os.environ['BERT_DIR'], bert.SHA256['weights.bin'] = keep, base
    m = BertForQuestionAnswering(BertConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                                            intermediate_size=4096))
    missing, unused = m.load_state_dict(weights, strict=False)
    if any('position_ids' not in k for k in missing) or any(not k.startswith('bert.pooler') for k in unused):
        raise ValueError(f'missing {missing}, unused {unused}')
    return m.eval()


def answer(m, question, text):
    e = bert.tokenizer().encode(question, text)
    if 1 not in [t for t, s in zip(e.type_ids, e.special_tokens_mask) if not s]:
        raise ValueError('no words to point at')
    if len(e.ids) > 512:
        raise ValueError('too long')
    with torch.inference_mode():
        out = m(torch.tensor([e.ids]), token_type_ids=torch.tensor([e.type_ids]))
    ok = torch.tensor([t == 1 and not s for t, s in zip(e.type_ids, e.special_tokens_mask)])
    start, end = (x[0].masked_fill(~ok, -1e9) for x in (out.start_logits, out.end_logits))
    spans = (start[:, None] + end[None]).triu().tril(LONGEST - 1)
    spans = spans.masked_fill(torch.ones_like(spans).triu().tril(LONGEST - 1) == 0, -1e9)
    best = int(spans.argmax())
    i, j = divmod(best, len(e.ids))
    a, b = e.offsets[i][0], e.offsets[j][1]
    return {'score': round(float(spans.max()), 3), 'start': a, 'end': b}


def main():
    words, cand, target = sys.argv[1:4]
    asks = json.load(open(f'{HERE}/questions.json'))
    m = model()
    check = answer(m, 'Who chased the dog?', 'The dog was chased by the cat.')
    assert check['start'] >= 22, check
    with open(target, 'w') as f:
        for event, w in json.load(open(words)).items():
            if not os.path.exists(f'{cand}/{event}.json'):
                continue
            for r in json.load(open(f'{cand}/{event}.json'))['top']:
                if arms.has_words(w, r['text']):
                    f.write(json.dumps({'query': event, 'sentence': r['id'], **answer(m, asks[event], r['text'])}) + '\n')


if __name__ == '__main__':
    main()

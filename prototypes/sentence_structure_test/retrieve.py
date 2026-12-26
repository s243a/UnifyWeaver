#!/usr/bin/env python3
"""Rank single sentences for each query by cosine and keep the top 50.

    python3 retrieve.py RELEVER_DIR MODEL_DIR OUT_DIR WORDS.json [EVENT_ID ...]

MODEL_DIR holds all-MiniLM-L6-v2 as model.onnx and tokenizer.json. Reads which paragraphs
RELEVER judged for a query. Writes OUT_DIR/EVENT_ID.json, about a minute each on 4 cores.
Never reads whether a paragraph was judged right. Stops if any input differs from inputs.json,
a judged paragraph is missing, or a cosine is not a number.
"""
import glob
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import spacy

import arms
import manifest

DEPTH, (SHORTEST, LONGEST) = manifest.SETTINGS['depth'], manifest.SETTINGS['words_per_sentence']


def judged(root, event):
    return {json.loads(line)['id'] for f in manifest.label_files(root, event)
            for line in open(f)}


def scan(job):
    path, need = job
    nlp = spacy.blank('en')
    nlp.add_pipe('sentencizer')
    found = {}
    for line in gzip.open(path, 'rt'):
        row = json.loads(line)
        if row['_id'] not in need:
            continue
        title, body = row['title'], ' '.join(row['text'].split())
        if body.startswith(title):
            body = body[len(title):].lstrip(' .')
        found[row['_id']] = [(f"{row['_id']}#{n}", s.text.strip())
                             for n, s in enumerate(nlp(body).sents)
                             if SHORTEST <= len(s.text.split()) <= LONGEST]
    return found


class Encoder:
    def __init__(self, folder):
        import onnxruntime
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(f'{folder}/tokenizer.json')
        self.tokenizer.enable_truncation(manifest.SETTINGS['max_tokens'])
        self.tokenizer.enable_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = os.cpu_count()
        self.session = onnxruntime.InferenceSession(
            f'{folder}/model.onnx', options, providers=['CPUExecutionProvider'])

    def __call__(self, texts, batch=64):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), np.float32)
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            enc = self.tokenizer.encode_batch([texts[i] for i in part])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            hidden = self.session.run(None, {'input_ids': ids, 'attention_mask': mask,
                                             'token_type_ids': np.zeros_like(ids)})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[part] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return out


def main(root, model, target, words, *events):
    expected = json.load(open(f'{manifest.HERE}/inputs.json'))
    actual = manifest.build(root, model)
    assert actual == expected, ('the inputs are not the locked ones',
                                {k: actual[k] for k in actual if actual[k] != expected.get(k)})
    known = arms.load_words(words)
    events = list(events) or sorted(known, key=int)
    assert set(events) <= set(known) and len(set(events)) == len(events), events
    queries = {str(q['event_id']): q['sentence']
               for q in json.load(open(f'{root}/data/queries/queries.json'))}
    need = {e: judged(root, e) for e in events}
    every = set().union(*need.values())
    paragraphs = {}
    with ProcessPoolExecutor() as pool:
        jobs = [(p, every) for p in sorted(glob.glob(f'{root}/data/corpus/*.gz'))]
        for part in pool.map(scan, jobs):
            paragraphs.update(part)
    assert every <= set(paragraphs), f'{len(every - set(paragraphs))} judged paragraphs are missing'
    encode = Encoder(model)
    os.makedirs(target, exist_ok=True)
    for event in events:
        first = {}
        for pid in sorted(need[event]):
            for sid, text in paragraphs[pid]:
                if text not in first or sid < first[text]:
                    first[text] = sid
        rows = sorted((sid, text) for text, sid in first.items())
        began = time.time()
        # Rounded so that the same sentence order comes out on another CPU.
        cosine = np.round(encode([t for _, t in rows]) @ encode([queries[event]])[0],
                          manifest.SETTINGS['cosine_decimals'])
        assert np.isfinite(cosine).all() and np.abs(cosine).max() <= 1.0001, event
        top = sorted(range(len(rows)), key=lambda i: (-cosine[i], rows[i][0]))[:DEPTH]
        result = {'query': queries[event], 'sentences': len(rows),
                  'seconds': round(time.time() - began, 1),
                  'top': [{'id': rows[i][0], 'cosine': float(cosine[i]), 'text': rows[i][1]}
                          for i in top]}
        print(event, len(rows), result['seconds'], flush=True)
        json.dump(result, open(f'{target}/{event}.json', 'w'), indent=0)


if __name__ == '__main__':
    main(*sys.argv[1:])

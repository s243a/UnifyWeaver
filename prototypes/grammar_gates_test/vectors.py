#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The numbers of practice's sentences, and the penalties from them, on the machine that has the model.

    python3 vectors.py embed WORK     WORK/vectors.json, and run/practice_vectors.json with what made it. CPU, no network
    python3 vectors.py settle WORK    run/settled.json: what practice.py settle writes, once

practice.py settle needs the private texts.json, which that machine doesn't have. What it does with them is done
already, by practice.py collect: the votes are those of the replies. So settle here asks that they are committed and
that this WORK is the one they came from, and then calls the same score.settle.

The sentences come from the pinned packets. The model is e5-small-v2, at the commit that other work in this
repository pins. Its card asks for "query: " before a text whose numbers are used as features."""
import hashlib
import json
import os
import sys

import practice
import reading

NAME, REVISION = 'intfloat/e5-small-v2', 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
MADE = f'{reading.HERE}/run/practice_vectors.json'


def sentences(work):
    """{id: sentence}, from the packets, which reading.check compared with their pins."""
    items = json.loads(reading.data(f'{reading.HERE}/items.json'))['items']
    ids = sorted((x['id'] for x in items if x['part'] == 'practice'), key=lambda i: hashlib.sha256(f'packet {i}'.encode()).hexdigest())
    out = {}
    for name in reading.first_names():
        if reading.kind(name) == 'A':
            text = reading.data(f'{work}/packets/{name}.txt').decode()
            for block in text[len(reading.packets.head('A')):].split('\n## ')[1:]:
                number, line = block.split('\n')[:2]
                if not line.startswith('sentence: ') or ids[int(number)] in out:
                    raise SystemExit(f'{name}: not as the packets are made')
                out[ids[int(number)]] = line[len('sentence: '):]
    if set(out) != set(ids):
        raise SystemExit('a sentence for each reading, and no other')
    return out


def embed(texts, model, tokenizer, size=32):
    """The mean over a sentence's words, made one long. Nothing is cut off."""
    import torch
    out = []
    for n in range(0, len(texts), size):
        rows = tokenizer([f'query: {t}' for t in texts[n:n + size]], padding=True, return_tensors='pt')
        if rows['input_ids'].shape[1] > model.config.max_position_embeddings:
            raise SystemExit('a sentence is too long for the model')
        with torch.no_grad():
            state, mask = model(**rows).last_hidden_state, rows['attention_mask'][..., None]
        mean = (state * mask).sum(1) / mask.sum(1)
        out += (mean / mean.norm(dim=1, keepdim=True)).tolist()
    return [[round(v, 6) for v in row] for row in out]


def make(work, load=None):
    import torch
    import transformers
    reading.check(work)
    torch.set_num_threads(4)
    if load is None:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(NAME, revision=REVISION, local_files_only=True)
        load = folder
    model, tokenizer = transformers.AutoModel.from_pretrained(load, local_files_only=True).eval().float(), transformers.AutoTokenizer.from_pretrained(load, local_files_only=True)
    texts = sentences(work)
    ids = sorted(texts)
    reading.new(f'{work}/vectors.json', dict(zip(ids, embed([texts[i] for i in ids], model, tokenizer))))
    weights = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        weights.update(name.encode() + value.numpy().tobytes())
    reading.new(MADE, {'model': NAME, 'revision': REVISION, 'weights_sha256': weights.hexdigest(), 'text': 'query: + the whole sentence; mean over its words; length 1; six decimals',
                       'readings': len(ids), 'size': model.config.hidden_size, 'torch': torch.__version__, 'transformers': transformers.__version__,
                       'vectors_sha256': reading.sha(reading.data(f'{work}/vectors.json'))})
    print(len(ids), 'readings have their numbers')


def settle(work):
    import score
    import score_pairs
    if os.path.exists(practice.SETTLED):
        raise SystemExit('settled before')
    for path in (reading.READY, practice.VOTES, practice.RECEIPTS):
        practice.committed(path)
    reading.pinned(work)
    if json.loads(reading.data(practice.RECEIPTS))['audit'] != reading.sha(reading.data(f'{work}/audit.json')):
        raise SystemExit('the votes are from another reading')
    vectors = reading.data(f'{work}/vectors.json')
    if json.loads(reading.data(MADE))['vectors_sha256'] != reading.sha(vectors):
        raise SystemExit('not the numbers that were made')
    votes = json.loads(reading.data(practice.VOTES))
    score_pairs.settled('practice', votes['B'])
    penalty = score.settle(votes['A'], json.loads(vectors))
    files = (reading.READY, practice.VOTES, practice.RECEIPTS, f'{reading.HERE}/settings.json')
    reading.new(practice.SETTLED, {'penalty': penalty, 'from': {**{os.path.basename(p): reading.sha(reading.data(p)) for p in files}, 'vectors': reading.sha(vectors)}})
    print(json.dumps(penalty))


if __name__ == '__main__':
    {'embed': make, 'settle': settle}[sys.argv[1]](sys.argv[2])

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The numbers of practice's sentences, and the penalties from them, on the machine that has the model. Each once.

    python3 vectors.py embed WORK COMMIT      the numbers, kept in STATE. CPU, nothing from the network
    python3 vectors.py settle WORK COMMIT     run/settled.json, as practice.py settle writes it, and run/practice_vectors.json

practice.py settle needs the private texts.json, which that machine doesn't have. What it does with them is done
already, by practice.py collect: the votes are those of the replies. So settle here asks that they are committed and
that this WORK is the one whose audit they name, and then calls the same score.settle.

Everything is checked first. Then a mark is made in STATE, one place for each machine whatever WORK is, and only then
does the step begin. A step with a mark never begins again, also after a crash: that needs a person to look.

The sentences come from the pinned packets. Model, files and versions are those of ../pearltrees_parent_rules/FREEZE.md.
The model's card asks for "query: " before a text whose numbers are used as features."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')  # before numpy and torch
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402

import practice  # noqa: E402
import reading  # noqa: E402

NAME, REVISION, SIZE = 'intfloat/e5-small-v2', 'ffb93f3bd4047442299a41ebb6fa998a38507c52', 384
FILES = {
    'config.json': '5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f',
    'model.safetensors': '45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1',
    'special_tokens_map.json': 'b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3',
    'tokenizer.json': 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
    'tokenizer_config.json': 'ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}
VERSIONS = {'python': '3.10.12', 'numpy': '2.2.6', 'tokenizers': '0.22.2', 'torch': '2.13.0', 'transformers': '5.14.1'}
HOW = {'text': 'query: + the whole sentence', 'number': 'mean over its tokens, length 1, six decimals', 'device': 'cpu, float32', 'threads': 1, 'batch': 32}
STATE = os.path.expanduser('~/.local/state/unifyweaver/grammar_gates_test')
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
    return dict(sorted(out.items()))


def versions():
    import numpy
    import tokenizers
    import torch
    import transformers
    found = {'numpy': numpy, 'tokenizers': tokenizers, 'torch': torch, 'transformers': transformers}
    return {'python': platform.python_version(), **{k: m.__version__.split('+')[0] for k, m in found.items()}}


def model_folder():
    from huggingface_hub.constants import HF_HUB_CACHE
    return f'{HF_HUB_CACHE}/models--{NAME.replace("/", "--")}/snapshots/{REVISION}'


def inputs(work, commit):
    """All that goes in, by hash, or a stop. Nothing is written."""
    if os.path.exists(practice.SETTLED) or os.path.exists(MADE):
        raise SystemExit('settled before')
    reading.at(commit)
    for path in (reading.READY, practice.VOTES, practice.RECEIPTS):
        practice.committed(path)
    reading.pinned(work)
    reading.check(work)
    audit = reading.data(f'{work}/audit.json')
    if json.loads(reading.data(practice.RECEIPTS))['audit'] != reading.sha(audit):
        raise SystemExit('the votes are from another reading')
    if json.loads(audit)['files'] != reading.hashes(work):
        raise SystemExit('the audit is of other files')
    if versions() != VERSIONS:
        raise SystemExit(f'other versions: {versions()}')
    folder = model_folder()
    files = {f: reading.sha(reading.data(f'{folder}/{f}')) if os.path.exists(f'{folder}/{f}') else None for f in FILES}
    if files != FILES:
        raise SystemExit(f'not the pinned model: {sorted(f for f in FILES if files[f] != FILES[f])}')
    if extra := {f for f in os.listdir(folder) if f.endswith(('.json', '.safetensors', '.bin', '.txt', '.py', '.model'))} - set(FILES) - {'modules.json', 'sentence_bert_config.json'}:
        raise SystemExit(f'files that could change how the model loads: {sorted(extra)}')
    texts = sentences(work)
    return texts, {'commit': commit, 'ready': reading.sha(reading.data(reading.READY)), 'votes': reading.sha(reading.data(practice.VOTES)),
                   'receipts': reading.sha(reading.data(practice.RECEIPTS)), 'audit': reading.sha(audit),
                   'roster': reading.sha(json.dumps(list(texts))), 'sentences': reading.sha(json.dumps(texts)), 'readings': len(texts),
                   'model': NAME, 'revision': REVISION, 'files': files, 'versions': VERSIONS, 'how': HOW, 'size': SIZE}


def begin(step, what):
    """The mark. Only the first one can be made."""
    try:
        reading.new(f'{STATE}/{step}.json', {'began': reading.now(), **what})
    except FileExistsError:
        raise SystemExit(f'{step} began before on this machine: never again by itself, somebody has to look at {STATE}') from None


def tokens(texts, tokenizer, longest):
    rows = [tokenizer(f'query: {t}')['input_ids'] for t in texts]
    if max(map(len, rows)) > longest:
        raise SystemExit('a sentence is too long for the model')


def embed(texts, model, tokenizer, size=HOW['batch']):
    """The mean over a sentence's tokens, made one long. Nothing is cut off."""
    import torch
    out = []
    for n in range(0, len(texts), size):
        rows = tokenizer([f'query: {t}' for t in texts[n:n + size]], padding=True, truncation=False, return_tensors='pt')
        with torch.no_grad():
            state, mask = model(**rows).last_hidden_state, rows['attention_mask'][..., None]
        mean = (state * mask).sum(1) / mask.sum(1)
        out += (mean / mean.norm(dim=1, keepdim=True)).tolist()
    return [[round(v, 6) for v in row] for row in out]


def sound(vectors, ids):
    """A row for each reading and no other, each of the right size, finite and one long."""
    if list(vectors) != list(ids):
        raise SystemExit('numbers for other readings')
    for row in vectors.values():
        if len(row) != SIZE or not all(type(v) is float and math.isfinite(v) for v in row) or abs(math.fsum(v * v for v in row) - 1) > 1e-3:
            raise SystemExit('numbers of another size or length, or not finite')


def make(work, commit):
    texts, what = inputs(work, commit)
    import torch
    import transformers
    torch.set_num_threads(HOW['threads'])
    torch.use_deterministic_algorithms(True)
    folder = model_folder()
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval()
    if {(p.device.type, p.dtype) for p in model.parameters()} != {('cpu', torch.float32)}:
        raise SystemExit('the model is not on the CPU in float32')
    tokens(texts.values(), tokenizer, model.config.max_position_embeddings)
    begin('embed', {'inputs': what})
    vectors = dict(zip(texts, embed(list(texts.values()), model, tokenizer)))
    sound(vectors, texts)
    reading.new(f'{STATE}/vectors.json', vectors)
    reading.new(f'{STATE}/made.json', {'embed': reading.sha(reading.data(f'{STATE}/embed.json')), 'vectors': reading.sha(reading.data(f'{STATE}/vectors.json')), 'readings': len(vectors), 'size': SIZE, 'ended': reading.now()})
    print(len(vectors), 'readings have their numbers')


def settle(work, commit):
    texts, what = inputs(work, commit)
    try:
        began, made, vectors = (reading.data(f'{STATE}/{n}.json') for n in ('embed', 'made', 'vectors'))
    except FileNotFoundError:
        raise SystemExit('embed has not ended well on this machine') from None
    if json.loads(began)['inputs'] != what:
        raise SystemExit('the numbers were made from something else')
    receipt = json.loads(made)
    if {k: v for k, v in receipt.items() if k != 'ended'} != {'embed': reading.sha(began), 'vectors': reading.sha(vectors), 'readings': len(texts), 'size': SIZE}:
        raise SystemExit('not the numbers that were made')
    sound(json.loads(vectors), texts)
    import score
    import score_pairs
    votes = json.loads(reading.data(practice.VOTES))
    score.checked('practice', votes['A'])
    score_pairs.settled('practice', votes['B'])
    begin('settle', {'inputs': reading.sha(json.dumps(what, sort_keys=True)), 'vectors': reading.sha(vectors)})
    penalty = score.settle(votes['A'], json.loads(vectors))
    files = (reading.READY, practice.VOTES, practice.RECEIPTS, f'{reading.HERE}/settings.json')
    reading.new(practice.SETTLED, {'penalty': penalty, 'from': {**{os.path.basename(p): reading.sha(reading.data(p)) for p in files}, 'vectors': reading.sha(vectors)}})
    reading.new(MADE, {'embed': json.loads(began), 'made': receipt, 'settle': json.loads(reading.data(f'{STATE}/settle.json')), 'settled': reading.sha(reading.data(practice.SETTLED))})
    print('settled once: bring back run/settled.json and run/practice_vectors.json, and nothing else')


if __name__ == '__main__':
    {'embed': make, 'settle': settle}[sys.argv[1]](*sys.argv[2:])

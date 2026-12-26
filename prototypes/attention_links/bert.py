#!/usr/bin/env python3
"""BERT base (uncased) from the originally published file, run by Hugging Face Transformers.

The file is an old-style pickle that PyTorch's safe loader refuses. This reads that one pinned file, after checking its
hash, with a reader that accepts tensors only and never runs code from it. It is not a general safe pickle loader.
BERT_DIR holds weights.bin and vocab.txt (see the README).

    BERT_DIR=... python3 bert.py      # checks: word guesses, and a head whose job is published
"""
import collections
import hashlib
import io
import os
import pickle
import struct
from functools import lru_cache

import torch

SHA256 = {'weights.bin': '097417381d6c7230bd9e3557456d726de6e83245ec8b24f529f60198a67b203a',
          'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}


class _TensorsOnly(pickle.Unpickler):
    def persistent_load(self, pid):
        return pid[1], pid[2]                                   # storage type, key

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if module == 'torch._utils' and name in ('_rebuild_tensor', '_rebuild_tensor_v2'):
            return lambda storage, offset, size, stride, *rest: (storage, offset, size, stride)
        if (module, name) == ('torch', 'FloatStorage'):
            return name
        raise ValueError(f'not allowed in a weights file: {module}.{name}')


def pinned(name):
    """The file's bytes, once their hash is checked. Callers use these bytes and don't open the file again."""
    with open(os.path.join(os.environ['BERT_DIR'], name), 'rb') as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f'{name} is not the pinned file')
    return data


def read_weights():
    f = io.BytesIO(pinned('weights.bin'))
    for _ in range(3):                                          # magic number, version, system info
        _TensorsOnly(f).load()
    entries, keys, raw = _TensorsOnly(f).load(), _TensorsOnly(f).load(), {}
    for key in keys:
        count, = struct.unpack('<q', f.read(8))
        raw[key] = torch.frombuffer(bytearray(f.read(4 * count)), dtype=torch.float32)
    return {name.replace('gamma', 'weight').replace('beta', 'bias'): tensor(raw[key], offset, size, stride)
            for name, ((_, key), offset, size, stride) in entries.items()}


def tensor(raw, offset, size, stride):
    """torch.as_strided refuses anything outside the storage."""
    return torch.as_strided(raw, size, stride, offset).clone()


@lru_cache
def model():
    from transformers import BertConfig, BertForMaskedLM
    m = BertForMaskedLM(BertConfig(attn_implementation='eager'))    # the defaults are BERT base, uncased
    missing, unused = m.load_state_dict(read_weights(), strict=False)
    if any('position_ids' not in k and not k.startswith('cls.predictions.decoder') for k in missing):
        raise ValueError(f'missing weights: {missing}')
    if any(not k.startswith(('cls.seq_relationship', 'bert.pooler')) for k in unused):
        raise ValueError(f'unused weights: {unused}')
    m.tie_weights()
    return m.eval()


@lru_cache
def tokenizer():
    from tokenizers import BertWordPieceTokenizer
    words = pinned('vocab.txt').decode().splitlines()
    return BertWordPieceTokenizer({w: i for i, w in enumerate(words)}, lowercase=True)


def run(ids):
    """ids (batch, tokens), no padding -> 13 hidden states and 12 attentions (batch, head, from, to), as arrays."""
    with torch.inference_mode():
        out = model()(torch.tensor(ids), output_hidden_states=True, output_attentions=True)
    return [x.numpy() for x in out.hidden_states], [x.numpy() for x in out.attentions]


if __name__ == '__main__':
    for text, want in (('Paris is the capital of [MASK].', 'france'),
                       ('The doctor picked up the [MASK] and called the hospital.', 'phone')):
        e = tokenizer().encode(text)
        with torch.inference_mode():
            best = int(model()(torch.tensor([e.ids])).logits[0, e.tokens.index('[MASK]')].argmax())
        print(text, tokenizer().id_to_token(best))
        assert tokenizer().id_to_token(best) == want
    # Clark et al.: in head 8-11 (counting from 1) determiners attend to their noun.
    e = tokenizer().encode('The tall man quickly opened a very old wooden door with the small key')
    a = run([e.ids])[1][7][0, 10]
    got = {(e.tokens[i], e.tokens[int(a[i].argmax())]) for i, t in enumerate(e.tokens) if t in ('the', 'a')}
    print('head 8-11', sorted(got))
    assert got == {('the', 'man'), ('a', 'door'), ('the', 'key')}

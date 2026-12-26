#!/usr/bin/env python3
"""BERT base in NumPy that returns every attention matrix.

The published weights file is a pickle. It is read with a reader that allows tensors only, so no code in it runs.
BERT_DIR holds weights.bin, vocab.txt (README has the source and hashes).

    BERT_DIR=... python3 bert_numpy.py      # checks: word guesses, and a head whose job is published
"""
import collections
import os
import pickle
import struct
from functools import lru_cache
from math import sqrt

import numpy as np

HEADS = LAYERS = 12


class _Tensors(pickle.Unpickler):
    def persistent_load(self, pid):
        return pid[1], pid[2]                                   # storage type, key

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if name in ('_rebuild_tensor', '_rebuild_tensor_v2'):
            return lambda storage, offset, size, stride, *rest: (storage, offset, size, stride)
        if (module, name) == ('torch', 'FloatStorage'):
            return name
        raise ValueError(f'not allowed in a weights file: {module}.{name}')


@lru_cache
def load(folder=None):
    folder = folder or os.environ['BERT_DIR']
    with open(f'{folder}/weights.bin', 'rb') as f:
        for _ in range(3):                                      # magic number, version, system info
            _Tensors(f).load()
        entries, keys, raw = _Tensors(f).load(), _Tensors(f).load(), {}
        for key in keys:
            count, = struct.unpack('<q', f.read(8))
            raw[key] = np.frombuffer(f.read(4 * count), '<f4')
    return {name.replace('gamma', 'weight').replace('beta', 'bias'):
            np.lib.stride_tricks.as_strided(raw[key][offset:], size, [4 * s for s in stride]).copy()
            for name, ((_, key), offset, size, stride) in entries.items()}


@lru_cache
def tokenizer(folder=None):
    from tokenizers import BertWordPieceTokenizer
    return BertWordPieceTokenizer(f"{folder or os.environ['BERT_DIR']}/vocab.txt", lowercase=True)


def _linear(x, name):
    return x @ load()[name + '.weight'].T + load()[name + '.bias']


def _norm(x, name):
    x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12)
    return x * load()[name + '.weight'] + load()[name + '.bias']


def _gelu(x):
    from scipy.special import erf
    return x * .5 * (1 + erf(x / sqrt(2)))


def _softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def run(ids):
    """ids (batch, tokens), no padding -> 13 hidden states and 12 attentions (batch, head, from, to)."""
    w, ids, e = load(), np.asarray(ids), 'bert.embeddings.'
    batch, tokens = ids.shape
    x = w[e + 'word_embeddings.weight'][ids] + w[e + 'position_embeddings.weight'][:tokens]
    x = _norm(x + w[e + 'token_type_embeddings.weight'][0], e + 'LayerNorm')
    hidden, attention = [x], []
    for layer in range(LAYERS):
        p = f'bert.encoder.layer.{layer}.'
        q, k, v = (_linear(x, f'{p}attention.self.{n}').reshape(batch, tokens, HEADS, 64).transpose(0, 2, 1, 3)
                   for n in ('query', 'key', 'value'))
        a = _softmax(q @ k.transpose(0, 1, 3, 2) / 8)
        mixed = (a @ v).transpose(0, 2, 1, 3).reshape(batch, tokens, 768)
        x = _norm(x + _linear(mixed, p + 'attention.output.dense'), p + 'attention.output.LayerNorm')
        x = _norm(x + _linear(_gelu(_linear(x, p + 'intermediate.dense')), p + 'output.dense'), p + 'output.LayerNorm')
        hidden.append(x)
        attention.append(a)
    return hidden, attention


def guesses(state, n=5):
    p = 'cls.predictions.'
    x = _norm(_gelu(_linear(state, p + 'transform.dense')), p + 'transform.LayerNorm')
    scores = x @ load()['bert.embeddings.word_embeddings.weight'].T + load()[p + 'bias']
    return [tokenizer().id_to_token(int(i)) for i in np.argsort(-scores)[:n]]


if __name__ == '__main__':
    for text, want in (('Paris is the capital of [MASK].', 'france'),
                       ('The doctor picked up the [MASK] and called the hospital.', 'phone')):
        e = tokenizer().encode(text)
        got = guesses(run([e.ids])[0][-1][0, e.tokens.index('[MASK]')])
        print(text, got)
        assert got[0] == want
    # Clark et al.: in head 8-11 (counting from 1) determiners attend to their noun.
    e = tokenizer().encode('The tall man quickly opened a very old wooden door with the small key')
    a = run([e.ids])[1][7][0, 10]
    got = {(e.tokens[i], e.tokens[int(a[i].argmax())]) for i, t in enumerate(e.tokens) if t in ('the', 'a')}
    print('head 8-11', sorted(got))
    assert got == {('the', 'man'), ('a', 'door'), ('the', 'key')}

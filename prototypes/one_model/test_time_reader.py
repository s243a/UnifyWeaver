# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python -m pytest test_time_reader.py      # needs torch, swipl, spacy (rules only), WNDB and BERT_DIR"""
import json
import os
import shutil

import pytest

pytest.importorskip('torch')
pytest.importorskip('spacy')
if not shutil.which('swipl') or not {'WNDB', 'BERT_DIR'} <= set(os.environ):
    pytest.skip('needs swipl, WNDB and BERT_DIR', allow_module_level=True)
import torch  # noqa: E402
import reader  # noqa: E402
import time_reader as T  # noqa: E402


def test_prepared_texts(monkeypatch):
    """The file is what spaCy's splitting and the word table give, reading from it changes nothing, and neither does reading together."""
    with open(T.FILE, encoding='utf-8') as f:
        assert json.load(f) == json.loads(json.dumps(T.prepare()))
    net = reader.Reader.load()
    texts = [r['text'] for r in T.prepare()['texts'][:4]]
    with torch.inference_mode():
        plain = [(a, n) for _, a, n in net(texts)]
    monkeypatch.setattr(reader, 'splitter', reader.splitter)               # put back afterwards
    monkeypatch.setattr(reader.words, 'uses', reader.words.uses)
    T.use_prepared()
    got, times = T.read(net, texts, 4, 'cpu')
    x = T.same(plain, got)
    assert x['differ'] == 0 and x['of'] > 40 and x['largest difference'] < 1e-4 and min(times.values()) > 0
    T.lesson(net, texts[:2])
    assert net.bert.encoder.layer[0].attention.self.query.weight.grad.abs().max() > 0


def test_same_sees_a_change():
    one = [([('active', 3, 1, 5, .9, 1.0)], {1: (0, .8)})]
    assert T.same(one, one) == {'differ': 0, 'of': 2, 'largest difference': 0.0}
    assert T.same(one, [([('active', 3, 1, 6, .9, 1.0)], {1: (0, .5)})])['differ'] == 1
    assert T.same(one, [([], {})])['differ'] == 2

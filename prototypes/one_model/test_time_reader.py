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
    got, times = T.read(net, texts, 4)
    x = T.compare(plain, got)
    assert x.pop('of') > 40 and x.pop('largest difference') < 1e-4 and set(x.values()) == {0} and min(times.values()) > 0
    T.lesson(net, texts[:2])
    T.check_gradients(net)
    before = {k: p.detach().clone() for k, p in net.named_parameters()}
    T.check_unchanged(net, before)
    before['pronoun'] += 1
    with pytest.raises(ValueError):
        T.check_unchanged(net, before)
    net.pronoun.grad[0] = float('nan')
    with pytest.raises(T.NotFinite):
        T.check_gradients(net)
    net.zero_grad()


ONE = [([('active', 3, 1, 5, .9, 1.0)], {1: (0, .8)})]


def act(*x):
    return [([('active', *x)], {1: (0, .8)})]


@pytest.mark.parametrize('two, want', [
    (ONE, {}), (act(3, 1, 6, .9, 1.0), {'changed': 1}), (act(4, 1, 5, .9, 1.0), {'missing': 1, 'added': 1}), ([([], {})], {'missing': 2}),
    ([(ONE[0][0] * 2, ONE[0][1])], {'added': 1}), ([(ONE[0][0], {1: (2, .8)})], {'changed': 1}), (act(3, 1, 5, .7, 1.0), {'largest difference': pytest.approx(.2)})])
def test_compare(two, want):
    assert T.compare(ONE, two) == {'of': 2, 'changed': 0, 'missing': 0, 'added': 0, 'largest difference': 0.0} | want


def test_repeats_and_nan():
    twice = [(ONE[0][0] * 2, ONE[0][1])]
    assert T.compare(twice, ONE)['missing'] == 1 and T.compare(twice, twice)['of'] == 3
    with pytest.raises(T.NotFinite):
        T.compare(ONE, act(3, 1, 5, float('nan'), 1.0))


class Full(Exception):
    pass


@pytest.fixture
def pretend_gpu(monkeypatch, tmp_path):
    """No GPU here: its counters give fixed numbers and BERT stays on the CPU, so that every step of the script runs once."""
    c = torch.cuda
    for name, value in {'synchronize': None, 'empty_cache': None, 'reset_peak_memory_stats': None, 'get_device_name': 'pretend', 'memory_allocated': 5 << 20,
                        'memory_reserved': 6 << 20, 'max_memory_allocated': 7 << 20, 'max_memory_reserved': 8 << 20, 'mem_get_info': (5 << 30, 6 << 30)}.items():
        monkeypatch.setattr(c, name, lambda *_, value=value: value)
    monkeypatch.setattr(c, 'set_per_process_memory_fraction', lambda x: None)
    monkeypatch.setattr(c, 'OutOfMemoryError', Full)
    to = torch.nn.Module.to
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *a, **k: self if a == ('cuda',) else to(self, *a, **k))
    monkeypatch.setattr(T, 'HAS_GPU', True)
    monkeypatch.setattr(T, 'MANY', 3)
    monkeypatch.setattr(T, 'TOGETHER', (1, 2, 3))
    monkeypatch.setattr(T, 'SIZES', (1, 2, 4))
    monkeypatch.setattr(T, 'TRIALS', {'CPU': 1, 'GPU': 1})
    monkeypatch.setattr(reader, 'splitter', reader.splitter)
    monkeypatch.setattr(reader.words, 'uses', reader.words.uses)
    monkeypatch.setattr(T.sys, 'argv', ['time_reader.py', str(tmp_path / 'out.json')])
    return tmp_path / 'out.json'


def test_whole_run(pretend_gpu, monkeypatch):
    """Batches of 2 paragraphs run out of memory in training and batches of 3 when reading on the GPU."""
    attend = reader.Reader.attend

    def limited(self, ids, mask):
        if len(ids) > (1 if torch.is_grad_enabled() else 2) and reader.on_gpu:
            raise Full
        return attend(self, ids, mask)
    monkeypatch.setattr(reader, 'on_gpu', False, raising=False)
    measured = T.measured
    monkeypatch.setattr(T, 'measured', lambda work, empty=False: (setattr(reader, 'on_gpu', True), measured(work, empty))[1])
    monkeypatch.setattr(reader.Reader, 'attend', limited)
    T.main()
    out = json.loads(pretend_gpu.read_text())
    assert out['finished'] and out['commit'] and out['limit for PyTorch, MiB'] == 5 * 1024 - 300
    rows = {(r['device'], r['texts together']): r for r in out['reading']}
    assert len(rows) == 9 and rows['GPU', 3]['status'] == 'out of memory' and rows['GPU', 2]['memory of each trial, MiB'][0]['peak reserved'] == 8
    assert out['full precision reads the same everywhere'] and rows['GPU', 2]['whole, median'] > 0
    for r in out['reading']:
        for x in r.get('against the reference', []):
            assert x['of'] > 30 and x['changed'] + x['missing'] + x['added'] <= (0 if r['device'] != 'GPU, half precision' else 9)
    assert [r['status'] for r in out['training'][:3]] == ['ran', 'out of memory', 'skipped: a smaller batch ran out of memory']
    assert len(out['training']) == 8 and out['training'][-1]['memory from an empty store, MiB']


def test_too_little_room(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (1 << 30, 6 << 30))
    with pytest.raises(SystemExit):
        T.cap()

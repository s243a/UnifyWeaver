import pickle
import types

import numpy as np
import pytest

from links import by_word, pieces, reason, rollout


def test_by_word_keeps_each_row_a_distribution():
    a = np.random.default_rng(0).dirichlet(np.ones(6), size=6)      # [CLS] a b1 b2 c [SEP]
    out = by_word(a, [[1], [2, 3], [4]])
    assert out.shape == (3, 4)
    assert np.allclose(out.sum(1), 1)
    assert np.isclose(out[1, 0], (a[2, 1] + a[3, 1]) / 2)           # mean over the pieces looking
    assert np.isclose(out[0, 1], a[1, 2] + a[1, 3])                 # sum over the pieces looked at
    assert np.isclose(out[0, 3], a[1, 0] + a[1, 5])                 # markers


def test_rollout_is_a_sum_over_paths():
    rng = np.random.default_rng(1)
    layers = [rng.dirichlet(np.ones(4), size=(2, 4)) for _ in range(3)]
    m = [(np.eye(4) + x.mean(0)) / 2 for x in layers]
    paths = sum(m[2][0, k] * m[1][k, j] * m[0][j, 3] for k in range(4) for j in range(4))
    out = rollout(layers)
    assert np.isclose(out[0, 3], paths)
    assert np.allclose(out.sum(1), 1)


def test_pieces_follow_offsets():
    import spacy
    doc = spacy.blank('en')('Ann exports tea')
    e = types.SimpleNamespace(offsets=[(0, 0), (0, 3), (4, 8), (8, 11), (12, 15), (0, 0)])
    assert pieces(doc, e) == [[1], [2, 3], [4]]


def test_reasons():
    import spacy
    from spacy.tokens import Doc
    v = spacy.blank('en').vocab
    d = Doc(v, words=['Ann', 'saw', 'old', 'Bob', '.', 'Ann', 'left', 'him'], heads=[1, 1, 3, 1, 1, 6, 6, 6],
            deps=['nsubj', 'ROOT', 'amod', 'dobj', 'punct', 'nsubj', 'ROOT', 'dobj'], lemmas=['Ann', 'see', 'old', 'Bob', '.', 'Ann', 'leave', 'he'])
    assert [reason(d, 0, j) for j in (0, 1, 4, 5, 8)] == ['itself', 'grammar partner', 'punctuation', 'same word again', 'marker']
    assert reason(d, 7, 3) == 'other, another sentence'
    assert reason(d, 1, 2) == 'neighbour'


def test_weights_reader_refuses_code_and_bad_shapes(tmp_path):
    torch = pytest.importorskip('torch')
    import bert
    file = tmp_path / 'w'
    file.write_bytes(pickle.dumps(print))
    with file.open('rb') as f, pytest.raises(ValueError, match='not allowed'):
        bert._TensorsOnly(f).load()
    raw = torch.arange(6.)
    assert bert.tensor(raw, 0, (2, 3), (3, 1)).tolist() == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(RuntimeError):
        bert.tensor(raw, 1, (2, 3), (3, 1))


def test_pinned_files_only(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    import bert
    (tmp_path / 'vocab.txt').write_text('x')
    monkeypatch.setenv('BERT_DIR', str(tmp_path))
    with pytest.raises(ValueError, match='pinned'):
        bert.pinned('vocab.txt')

"""The training code, on made-up attention, and the shape of the whole model with a stand-in for BERT."""
import types

import pytest

torch = pytest.importorskip('torch')
from model import START, PronounLinks, score, start_weights  # noqa: E402
from train import pack, right, train  # noqa: E402


def row(head, good):
    """Two nouns. Head 10-2 always likes the first, the given head likes the right one."""
    a = [[.01, .01] for _ in range(144)]
    a[START] = [.3, .2]
    a[head][good] = .5
    return {'set': 'fit', 'names': ['x', 'y'], 'good': [good == 0, good == 1], 'attention': a}


def test_training_finds_the_head_that_knows():
    a, good, exists = pack([row(7, i % 2) for i in range(12)])
    assert int(right(score(start_weights(), a, exists), good).sum()) == 6
    w = train(a, good, exists, pull=.001)
    assert int(right(score(w, a, exists), good).sum()) == 12
    assert w.abs().argmax() in (7, START) and w[7] > .1


def test_whole_model_equals_the_parts_and_passes_gradients_back():
    pieces, scale = 5, torch.nn.Parameter(torch.ones(()))

    class Bert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale, self.a = scale, torch.rand(12, 1, 12, pieces, pieces).softmax(-1)

        def forward(self, ids, output_attentions):
            return types.SimpleNamespace(attentions=[x * self.scale for x in self.a])

    bert, w = Bert(), start_weights() + .1
    looks = torch.tensor([0, 0, 0, .5, .5], dtype=torch.float64)
    nouns = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0]], dtype=torch.float64)
    z = PronounLinks(bert, w)(torch.zeros(1, pieces, dtype=torch.long), looks, nouns)
    a = bert.a[:, 0].reshape(144, pieces, pieces).double()[:, 3:].mean(1)
    want = score(w, torch.stack([a[:, 0], a[:, 1] + a[:, 2]], 1)[None], torch.ones(1, 2, dtype=torch.bool))[0]
    assert torch.allclose(z, want)
    z[0].backward()
    assert scale.grad != 0

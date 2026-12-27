"""The generated gate is the Prolog gate, and it starts as the one in ../fallback_rules/name_types.pl."""
import json
import re
import shutil

import pytest

torch = pytest.importorskip('torch')
if not shutil.which('swipl'):
    pytest.skip('needs swipl', allow_module_level=True)
import train  # noqa: E402

FACTS = """conflict(0, he, 0.45, 0.0, link, fit).
conflict(1, he, 0.004, 1.0, type, fit).
conflict(2, she, 0.15, 0.0, type, fit).
conflict(3, it, 0.3, 0.0, link, test).
"""


def test_start_and_training(tmp_path):
    (tmp_path / 'facts.pl').write_text(FACTS)
    train.swipl('generate', f'{tmp_path}/facts.pl', str(tmp_path))
    model, data = train.load(tmp_path)
    x, teacher = train.tensors(data)
    start = model.Student()(**x).detach()
    assert start.tolist() == data['start']['logits']
    with open(f'{train.HERE}/../fallback_rules/name_types.pl', encoding='utf-8') as f:
        bias, slope = map(float, re.search(r'^gate\((.*), (.*)\)\.', f.read(), re.M).groups())
    want = bias + slope * x['strength'][:, 0]
    assert torch.allclose(start[:, 0], want) and not start[:, 1].any()

    student = train.train(model, x, teacher, [0, 1, 2])
    assert model.loss_fn(student, student(**x)[:3], teacher[:3]) < data['start']['loss']
    assert student.w_backed < 0 and student.w_she < 0
    (tmp_path / 'fitted.pl').write_text(model.fitted_facts(student, 'gate'))
    train.swipl('evaluate', f'{tmp_path}/facts.pl', f'{tmp_path}/fitted.pl', f'{tmp_path}/after.json')
    after = json.loads((tmp_path / 'after.json').read_text())
    assert torch.allclose(student(**x).detach(), torch.tensor(after['logits'], dtype=torch.float64), atol=1e-12)

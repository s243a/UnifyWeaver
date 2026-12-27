#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train the gate that gate_spec.pl declares, on the conflicts of ../fallback_rules/run/type_conflicts.jsonl.

WNDB=<WordNet 3.0 folder> python train.py [--test]
Checks that the generated PyTorch equals SWI-Prolog before and after training. Trains on "fit"; --test reports "test".
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../fallback_rules')
import word_types  # noqa: E402


def facts(rows):
    out = []
    for q, r in enumerate(rows):
        kinds = word_types.shares(r['name'])
        backed = float(r['parser'] in kinds)
        out.append(f"conflict({q}, {r['pronoun']}, {r['attention']:.6f}, {backed}, "
                   f"{'link' if r['link right'] else 'type'}, {r['set']}).")
    return '\n'.join(out) + '\n'


def swipl(*args, main=f'{HERE}/gate_main.pl'):
    done = subprocess.run(['swipl', main, *args], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=60)
    if done.returncode or done.stderr:
        sys.exit(done.stderr or done.stdout)


def load(folder):
    spec = importlib.util.spec_from_file_location('gate_model', f'{folder}/model.py')
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    with open(f'{folder}/data.json') as f:
        data = json.load(f)
    assert model.SPEC_HASH == data['hash']
    return model, data


def tensors(data):
    as_t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    return {k: as_t(v) for k, v in data['features'].items()}, as_t(data['teacher'])


def train(model, x, teacher, rows):
    """The declared loss, minimised over the given rows from the declared starting values."""
    student = model.Student()
    best = torch.optim.LBFGS(student.parameters(), max_iter=200, line_search_fn='strong_wolfe', tolerance_grad=1e-10)
    some = {k: v[rows] for k, v in x.items()}

    def closure():
        best.zero_grad()
        loss = model.loss_fn(student, student(**some), teacher[rows])
        loss.backward()
        return loss
    best.step(closure)
    return student


def report(name, logits, right, rows):
    trust = logits.softmax(-1)[rows, 0]
    y = right[rows]
    loss = -torch.where(y, trust, 1 - trust).log().mean()
    return f'{name:28} right {int(((trust > .5) == y).sum())} of {len(rows)}, log loss {loss:.3f}'


def conflicts():
    with open(f'{HERE}/../fallback_rules/run/type_conflicts.jsonl', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    part = {s: [i for i, r in enumerate(rows) if r['set'] == s] for s in ('fit', 'test')}
    return rows, part, torch.tensor([r['link right'] for r in rows])


def main():
    rows, part, right = conflicts()
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(facts(rows))
        swipl('generate', f'{d}/facts.pl', d)
        model, data = load(d)
        x, teacher = tensors(data)
        start = model.Student()(**x).detach()
        print('start, PyTorch against SWI: largest difference', float((start - torch.tensor(data['start']['logits'], dtype=torch.float64)).abs().max()))
        left_out = start.clone()
        for i in part['fit']:
            left_out[i] = train(model, x, teacher, [j for j in part['fit'] if j != i])(**x).detach()[i]
        print(report('fit, start', start, right, part['fit']))
        print(report('fit, trained, leave one out', left_out, right, part['fit']))
        student = train(model, x, teacher, part['fit'])
        trained = student(**x).detach()
        with open(f'{HERE}/run/fitted.pl', 'w') as f:
            f.write(model.fitted_facts(student, 'gate'))
        swipl('evaluate', f'{d}/facts.pl', f'{HERE}/run/fitted.pl', f'{d}/after.json')
        with open(f'{d}/after.json') as f:
            after = json.load(f)
    print('trained, PyTorch against SWI: largest difference', float((trained - torch.tensor(after['logits'], dtype=torch.float64)).abs().max()))
    print({n: round(float(getattr(student, n).detach()), 2) for n, _, _ in model.PARAMS})
    if '--test' in sys.argv:
        print(report('test, start', start, right, part['test']))
        print(report('test, trained', trained, right, part['test']))
        for i in part['test']:
            if (trained[i, 0] > 0) != (start[i, 0] > 0) or (trained[i, 0] > 0) != right[i]:
                r = rows[i]
                print(f"  {r['title']}: {r['pronoun']} -> {r['name']} ({r['parser']}), trust {start[i].softmax(-1)[0]:.2f} -> "
                      f"{trained[i].softmax(-1)[0]:.2f}, link {'right' if right[i] else 'wrong'}")


if __name__ == '__main__':
    main()

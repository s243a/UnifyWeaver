# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Load the small learned files. Tensors and plain values only, on the CPU, and the committed ones by their hash."""
import hashlib
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = {'use_layer': {'mean': (768,), 'sd': (768,), 'weight': (10, 768), 'bias': (10,), 'classes': (10,)}, 'whose': {'weights': (308,)}}


def data(path):
    """Practice data that these scripts wrote. No hash, but nothing in the file can run."""
    return torch.load(path, weights_only=True, map_location='cpu')


def learned(path, kind):
    with open(f'{HERE}/artifacts.json') as f:
        pinned = json.load(f)
    name = os.path.relpath(os.path.realpath(path), os.path.realpath(os.path.join(HERE, '..')))
    if name in pinned:
        with open(path, 'rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != pinned[name]:
                raise ValueError(f'{name} is not the pinned file')
    x = data(path)
    for k, shape in SHAPES[kind].items():
        if k not in x or tuple(x[k].shape) != shape or not torch.isfinite(x[k]).all():
            raise ValueError(f'{name}: {k} should have the shape {shape} and finite numbers')
    return x

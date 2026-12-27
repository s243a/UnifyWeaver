# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The scorer refuses to guess. Needs what reader.py imports, but no model files."""
import pytest

pytest.importorskip('torch')
from check_actions import together  # noqa: E402

ACT = ['no_object', 2, 1, 'none', .5]


def test_parts_are_joined_by_article():
    assert together([{'a': [['x', [ACT]]]}, {'a': [['y', []]]}], ['x', 'y']) == {'a': {'x': [ACT], 'y': []}}


@pytest.mark.parametrize('parts, ids', [
    ([{'a': [['x', []]]}, {'a': [['x', []]]}], ['x']),                     # twice
    ([{'a': [['x', []]]}], ['x', 'y']),                                    # missing
    ([{'a': [['x', []], ['z', []]]}], ['x']),                              # unknown
    ([{'a': [['x', []]]}], ['x', 'x']),                                    # repeated in the texts
    ([{'a': [['x', []]]}, {'b': [['y', []]]}], ['x', 'y']),                # other layers
    ([{'a': [['x', [ACT, ACT]]]}], ['x'])])                                # two actions for one verb
def test_refuses(parts, ids):
    with pytest.raises(ValueError):
        together(parts, ids)

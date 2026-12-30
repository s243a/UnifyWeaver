# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402
import gates  # noqa: E402
import topics  # noqa: E402


def made(n, planted, seed=1):
    """Readings by two rules. With planted, the second rule is right in topic 0 and wrong in the others."""
    rng, out = random.Random(seed), []
    for i in range(n):
        t, rule = rng.randrange(5), rng.choice(['clause', 'noun_action'])
        p = .5 if rule == 'clause' or not planted else .9 if t == 0 else .1
        cos = [.6 if j == t else .1 for j in range(5)]
        out.append({'relation': f'a{i % 60}', 'by': [[rule, rule, 'right', 'right', 'x', 'y']], 'to': [], 'topic': cos, 'kind': 'countries',
                    'label': {'by': 'yes' if rng.random() < p else 'no', 'to': 'no'}, 'model': {'by': 0., 'to': 0.}})
    return gates.items(out)


def test_a_share_is_split_between_topics():
    z = topics.shares([.5, .5, .1, .1, .1], .05)
    assert sum(z) == pytest.approx(1) and z[0] == z[1] > .49


def test_only_a_read_direction_with_an_answer_counts():
    some = made(4, False)
    r = some[0][0]
    assert all(w == 'by' for _, w in some)
    r['label']['by'] = 'unsure'
    assert gates.items([r]) == []


def test_with_an_endless_pull_every_topic_has_the_general_gates():
    some = made(400, True)
    a, b = (gates.cross(some, 'general', .05, 1., 1.), gates.cross(some, 'switches', .05, 1e9, 1e9))
    assert abs(a - b).max() < 1e-4


def test_switches_find_a_rule_that_only_fits_one_topic():
    some = made(1500, True)
    lost = {a: gates.cross(some, a, .05, 3., 3.) for a in gates.ARMS}
    assert gates.interval(lost['general'] - lost['switches'], some)[0] > .02
    assert gates.interval(lost['level'] - lost['switches'], some)[0] > .02


def test_where_topics_say_nothing_the_switches_show_no_clear_gain():
    some = made(1500, False)
    gain = gates.cross(some, 'general', .05, 3., 30.) - gates.cross(some, 'switches', .05, 3., 30.)
    assert gates.interval(gain, some)[0] < 0 and abs(gain.mean()) < .02


def test_no_action_is_on_both_sides_of_a_split():
    some = made(300, False)
    f = gates.folds(some, 10, 0)
    assert all(len({int(f[i]) for i, (r, _) in enumerate(some) if r['relation'] == k}) == 1 for k in {r['relation'] for r, _ in some})


def test_the_fit_is_at_its_lowest_point():
    some = made(300, True)
    x, kinds = gates.matrix(some, 'switches', .05)
    y = np.array([float(r['label'][w] == 'yes') for r, w in some])
    b = gates.fit(x, y, kinds, 3., 10.)
    hold = np.array([{'start': .01, 'base': gates.BASE, 'level': 3., 'switch': 10.}[k] for k in kinds])
    p = 1 / (1 + np.exp(-x @ b))
    assert abs(x.T @ (y - p) - hold * b).max() < 1e-6


def test_the_test_actions_were_never_judged_and_are_not_practised_on():
    a, b = actions.of('practice'), actions.of('test')
    assert not set(a) & set(b)

# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The strength of Prolog's readings in PyTorch, and the loss on them. Needs torch only.

A reading is [rule, verb, subject, object, strength, uses], uses = [[place, use, share], ...], as table.pl gives it with
`readings`. Its strength is the smallest share. After a helper ("was built") the grammar lets the past form's share
count for the participle too, so a use can be the sum of two shares.
"""
import torch

ANY, PAST, PART = '?', 'verb(past)', 'verb(part)'
SHARP = 0.25                                                               # below 1, a weak reading still gets a lesson. Best of 0.12 to 4 in practice
OTHER = .1                                                                 # for a word that can only be a verb, so that a weak right reading is raised


def says(reading, answer):
    """Does the reading say what the answer (subject, object) says? A borrowed subject isn't known yet, so only its object counts."""
    s, o = (x - 1 if isinstance(x, int) else None for x in reading[2:4])
    return o == answer[1] and (reading[2] == 'borrowed' or answer[0] in (ANY, s))


def labels(readings, answer):
    """Which readings of one verb are right. With an answer that none of them says, all count: something happens here,
    though the grammar can't tell what. That is a weaker lesson: only that the word is a verb."""
    if answer is None:
        return [False] * len(readings)
    ok = [says(r, answer) for r in readings]
    return ok if any(ok) else [True] * len(ok)


def split(reading, shares, classes):
    """What a reading rests on: ([(place, class, class or -1)], the smallest share that isn't up to the layer).

    shares: {use: share} for each place, or None where the word has no choice.
    """
    out, low = [], 1.0
    for i, c, s in reading[5]:
        g = shares(i) if i else None                                       # place 0: a skipped clause's weakest share, a fixed cap
        if g is None or c not in classes:
            low = min(low, s)
        elif abs(g.get(c, 0) - s) < 1e-4:
            out.append((i, classes.index(c), -1))
        elif c == PART and abs(g.get(c, 0) + g.get(PAST, 0) - s) < 1e-4:
            out.append((i, classes.index(c), classes.index(PAST)))
        else:
            low = min(low, s)                                              # a fixed discount of the grammar's
    if reading[4] < min([low] + [s for _, _, s in reading[5]]) - 1e-6:
        low = min(low, reading[4])                                         # a cap where past and participle tie
    return out, low


def strengths(P, word, a, b, reading, fixed):
    """P (word, class): shares. word, a, b, reading: one line per use that a reading rests on. fixed: one per reading."""
    s = P[word, a] + torch.where(b >= 0, P[word, b.clamp(min=0)], 0.)
    return torch.scatter_reduce(fixed, 0, reading, s, 'amin')


def verb_loss(s, good, verb, rest, none):
    """-log(the right readings' share of the total strength), one per verb. none: the word isn't a verb here."""
    s, rest, zero = (s + 1e-4) ** SHARP, (rest + 1e-4) ** SHARP, torch.zeros(len(rest))
    ours, total = zero.index_add(0, verb, s * good), zero.index_add(0, verb, s)
    return (total + rest).log() - torch.where(none, rest, ours).log()

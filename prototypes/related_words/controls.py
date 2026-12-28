#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Pairs of a frame and an action whose answer is plain, written before their closeness was looked at.

    MNLI_DIR=... python3 controls.py run/controls.json

same: A did it to B. other: B did it to A. neither: a different action, the opposite, or only the wish.
SENTENCES go the whole way, from the sentence over Prolog's frames to the gate. No gate or rule was changed to make a control pass.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import related  # noqa: E402  (first: ../attention_links has a file of the same name)
CONTROLS = {
    'same': [('beat', 'A defeated B.'), ('beat', 'A won against B.'), ('beat', "This is about A's victory over B."), ('buy', 'A acquired B.'), ('buy', 'A purchased B.'),
             ('colonize', 'A was a colonizer of B.'), ('support', 'A backed B.'), ('fund', 'A financed B.'), ('criticize', 'A blasted B.'), ('export', 'A shipped goods to B.'),
             ('lend', 'A gave B a loan.'), ('invade', 'A sent an invasion force into B.'), ('own', 'A was the owner of B.'), ('donate', 'A gave aid to B.')],
    'other': [('beat', 'A lost to B.'), ('beat', 'A fell to B.'), ('colonize', 'A was a colony of B.'), ('own', 'A was a subsidiary of B.'), ('own', "A was B's subsidiary."),
              ('lend', 'A borrowed money from B.'), ('fund', 'A received funding from B.'), ('buy', 'A was a purchase of B.'), ('export', 'A imported goods from B.'),
              ('surrender', 'A accepted the surrender of B.')],
    'neither': [('beat', 'A played against B.'), ('beat', 'A met B.'), ('buy', 'A sued B.'), ('buy', 'A sold B.'), ('support', 'A opposed B.'), ('invade', 'A bordered B.'),
                ('invade', 'A criticized B.'), ('own', 'A partnered with B.'), ('own', 'A competed with B.'), ('colonize', 'A traded with B.'), ('criticize', 'A praised B.'),
                ('fund', 'A audited B.'), ('lend', 'A signed a treaty with B.'), ('defend', 'A attacked B.'), ('liberate', 'A occupied B.'), ('export', 'A visited B.'),
                ('beat', 'A wanted to defeat B.'), ('buy', 'A considered buying B.'), ('invade', 'A threatened B.'), ('recognize', 'A ignored B.')]}


SENTENCES = [                                    # sentence, action, what it says of Italy
    ('Italy defeated Spain in the final.', 'beat', ['by']), ('Italy was defeated by Spain in the final.', 'beat', ['to']), ('Italy lost to Spain in the final.', 'beat', ['to']),
    ('Spain lost to Italy in the final.', 'beat', ['by']), ("Italy's victory over Spain was a surprise.", 'beat', ['by']), ("Spain's victory over Italy was a surprise.", 'beat', ['to']),
    ('The bombardment of Italy by Spain lasted a week.', 'attack', ['to']), ('Italy and Greece defeated Spain.', 'beat', ['by']), ("Italy, Spain's ally, defeated Greece.", 'beat', ['by']),
    ('Spain borrowed money from Italy.', 'lend', ['by']), ('Italy was a colony of Spain.', 'conquer', ['to']), ('Italy managed to defeat Spain.', 'beat', ['by']),
    ('Italy did not defeat Spain.', 'beat', []), ('Italy failed to defeat Spain.', 'beat', []), ('Italy refused to back Spain.', 'support', []), ('Italy planned to defeat Spain.', 'beat', []),
    ('Italy hoped to defeat Spain.', 'beat', []), ('Italy might defeat Spain.', 'beat', []), ('Italy threatened to bombard Spain.', 'attack', []), ('Italy almost defeated Spain.', 'beat', []),
    ('If Italy defeats Spain, it advances.', 'beat', []), ('Neither Italy nor Greece defeated Spain.', 'beat', []), ('Italy has yet to defeat Spain.', 'beat', []),
    ('Italy denied that it had bombarded Spain.', 'attack', []), ('Italy denied bombarding Spain.', 'attack', []), ('Reports claimed that Italy had bombarded Spain.', 'attack', []),
    ('Italy called on Greece to bombard Spain.', 'attack', []), ('Greece prevented Italy from bombarding Spain.', 'attack', []), ('Italy played against Spain.', 'beat', []),
    ('Italy bordered Spain.', 'invade', []), ('Italy opposed Spain.', 'support', []), ('A chef from Italy defeated a cook from Spain.', 'beat', [])]


def says(same, other):
    """Which way is meant more."""
    return 'neither' if max(same, other) <= 0 else 'same' if same > other else 'other'


def lifts(same, other):
    """Every way that gets evidence. The two are judged apart, so it can be both."""
    return {(False, False): 'neither', (True, False): 'same', (False, True): 'other', (True, True): 'both'}[same > 0, other > 0]


def mean(said):
    return [[round((said[i] + said[i + 2]) / 2, 3), round((said[i + 1] + said[i + 3]) / 2, 3)] for i in range(0, len(said), 4)]


def main(target):
    import closeness
    import frames
    import seek
    import spacy
    import wording
    actions, model, nlp = seek.actions(), wording.Entail(os.environ['MNLI_DIR']), spacy.load('en_core_web_md')
    bare = [(want, a, f) for want, some in CONTROLS.items() for a, f in some]
    out = {'frames': [[want, a, f, *v] for (want, a, f), v in zip(bare, mean(model([t for _, a, f in bare for t in closeness.asked(actions, a, f)])), strict=True)]}
    found = frames.find([(nlp(s), 'ital(y|ian)', actions[a][1], actions[a][0]) for s, a, _ in SENTENCES])
    jobs = sorted({(a, f['frame']) for (_, a, _), some in zip(SENTENCES, found, strict=True) for f in some if related.eligible(f)})
    table = {}
    for (a, f), v in zip(jobs, mean(model([t for a, f in jobs for t in closeness.asked(actions, a, f)])), strict=True):
        table.setdefault(a, {})[f] = v
    out['sentences'] = [[s, a, want, related.closest(some, table.get(a, {}))] for (s, a, want), some in zip(SENTENCES, found, strict=True)]
    with open(target, 'w') as f:
        json.dump(out, f, indent=0, ensure_ascii=False)
    show(out)


def show(out):
    for name, answer in (('the way that is meant more', says), ('every way that gets evidence', lifts)):
        good = [r for r in out['frames'] if answer(*r[3:]) == r[0]]
        print(f'{name}: {len(good)} of {len(out["frames"])}', [[*r[:3], answer(*r[3:])] for r in out['frames'] if r not in good])
    good = [r for r in out['sentences'] if sorted(r[3]) == sorted(r[2])]
    print(f'whole sentences: {len(good)} of {len(out["sentences"])}', *([r for r in out['sentences'] if r not in good]), sep='\n   ')


if __name__ == '__main__':
    main(*sys.argv[1:])

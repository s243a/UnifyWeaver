#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Whole sentences whose answer is plain, written before their closeness was looked at. No rule was changed to make one pass.

    NAMES=... WNDB=... MNLI_DIR=... python3 controls.py run/controls.json

The last column says which ways the sentence supports: "by" is Italy doing it, "to" is Italy having it done.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all)
import meaning  # noqa: E402

SENTENCES = [
    ('Italy took part in the Six Nations.', 'seize', []), ('Italy took the town of Nice from France.', 'seize', []), ('Italy took control of Albania in 1939.', 'control', ['by']),
    ('Italy took over Albania in 1939.', 'control', ['by']), ('Italy won the right to host Spain.', 'beat', []), ('Italy won 2-1 against Spain.', 'beat', ['by']),
    ('Italy lost its best player before the match against Spain.', 'beat', []), ('Italy lost 2-1 to Spain.', 'beat', ['to']), ('Italy gave Spain a loan of two million lire.', 'lend', ['by']),
    ('Italy gave Spain a warning.', 'lend', []), ('Italy received a loan from Spain.', 'lend', ['to']), ('Italy received a warning from Spain.', 'lend', []),
    ('Italy lost its colony of Libya to Britain.', 'beat', []), ('Italian troops marched into Albania.', 'invade', ['by']), ('Italian tourists travelled to Albania.', 'invade', []),
    ("Italy's prime minister met the king of Albania.", 'invade', []), ('Italy sent its army into Albania.', 'invade', ['by']), ('Italy sent its regrets to Albania.', 'invade', []),
    ('Italy bought grain from Argentina.', 'export', ['to']), ('Argentina sold grain to Italy.', 'export', ['to']), ('Argentina sold its embassy in Italy.', 'export', []),
    ('Italy made peace with Austria.', 'attack', []), ('Italy made an air raid on Malta.', 'attack', ['by']), ('Italy opened fire on Greek ships.', 'attack', ['by']),
    ('Italy opened an embassy in Greece.', 'attack', []), ('Italy paid for the reconstruction of Albanian schools.', 'fund', ['by']), ('Italy paid tribute to the victims in Spain.', 'fund', []),
    ('Italy put money into Albanian railways.', 'fund', ['by'])]


def main(target):
    import fuller
    import spacy
    import wording
    actions, model, nlp = seek.actions(), wording.Entail(os.environ['MNLI_DIR']), spacy.load('en_core_web_md')
    found = [meaning.eligible(x) for x in fuller.find([(nlp(s), 'ital(y|ian)', actions[a][1], actions[a][0]) for s, a, _ in SENTENCES])]
    jobs = sorted({t for (_, a, _), some in zip(SENTENCES, found, strict=True) for f in some
                   for t in (*meaning.asked(actions, a, f), *meaning.closeness.asked(actions, a, f['frame']))})
    said, out = dict(zip(jobs, model(jobs), strict=True)), []
    for (s, a, want), some in zip(SENTENCES, found, strict=True):
        bare = {f['frame']: meaning.mean(said, meaning.closeness.asked(actions, a, f['frame'])) for f in some}
        own = {meaning.key(f): meaning.mean(said, meaning.asked(actions, a, f)) for f in some if f['full']}
        out.append([s, a, want, [f['full'] for f in some], meaning.closest([[f['frame'], f['side'], meaning.related.level(f), meaning.key(f)] for f in some], bare, own)])
    meaning.write(target, out)
    show(out)


def show(out):
    for kind in ('bare', 'fuller'):
        good = [r for r in out if sorted(r[4][kind]) == sorted(r[2])]
        print(f'{kind}: {len(good)} of {len(out)}', *([*r[:4], r[4][kind]] for r in out if r not in good), sep='\n   ')


if __name__ == '__main__':
    main(*sys.argv[1:])

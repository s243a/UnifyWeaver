#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Whole sentences whose answer is plain, written before their closeness was looked at. No rule was changed to make one pass.
The first three first asked for "fund", which is about organizations, so that no country could fit. They now ask for "aid".

    NAMES=... WNDB=... MNLI_DIR=... python3 controls.py run/controls.json

The last column says which ways the sentence supports: "by" is Italy doing it, "to" is Italy having it done.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all)
import closer  # noqa: E402

SENTENCES = [
    ('Italy has given $3 billion to Ukraine.', 'aid', ['by']), ('France has given more than $2 million to Italy.', 'aid', ['to']), ('Italy won $3 million in a lottery in Spain.', 'aid', []),
    ('Italy exported $5 million in goods to Kenya.', 'export', ['by']), ('Kenya exported $5 million in goods to Italy.', 'export', ['to']), ('Italy spent $5 million on a museum in Kenya.', 'export', []),
    ('Italy owes France $3 billion.', 'owe', ['by']), ('Italy lent Greece $3 billion.', 'lend', ['by']), ('Exports to Italy from Pakistan are rice.', 'export', ['to']),
    ('Exports from Italy to Pakistan include cars.', 'export', ['by']), ('Tourists from Italy to Pakistan pay for a visa.', 'export', []), ('The road from Italy to Austria is closed.', 'invade', []),
    ('After a win over Spain, Italy met France in the final.', 'beat', ['by']), ('After a defeat to Spain, Italy left the tournament.', 'beat', ['to']),
    ('After a match in Spain, Italy left the tournament.', 'beat', []), ('Italian soldiers were deployed to Somalia.', 'send troops', ['by']),
    ('French soldiers were stationed in Italy.', 'send troops', ['to']), ('Italian singers were invited to Somalia.', 'send troops', []), ('Two Italians were arrested in Germany.', 'arrest', ['to']),
    ('Two Germans were arrested in Italy.', 'arrest', ['by']), ('Two Italians were born in Germany.', 'arrest', []), ('Products from Italy were shipped to Japan.', 'export', ['by']),
    ('Products from Italy were banned in Japan.', 'ban', ['to']), ('Kenya had troops deployed in Italy.', 'send troops', ['to'])]

# Asked for by dot before the new test, and written before their closeness was looked at: sentences where the added rules could go wrong.
TRAPS = [
    ("After France's defeat to Spain, Italy played Greece.", 'beat', []), ('After a defeat to Spain by France, Italy played Greece.', 'beat', []),
    ('With a win over Spain in sight, Italy lost a player.', 'beat', []), ('Italian prisoners were shipped to Kenya by the British.', 'export', []),
    ('Italian goods were sold in Kenya by a French company.', 'export', []), ('Two French tourists were arrested in Italy by Interpol.', 'arrest', []),
    ('Italian soldiers were killed in Spain.', 'kill', []), ('Italian students were taught in Germany.', 'arrest', []), ('Two Italians were arrested in Germany.', 'arrest', ['to']),
    ('Italian players were beaten in a bar in Spain.', 'beat', []), ('Italy spent $5 million in Kenya.', 'export', []), ('Italy paid $3 million for a house in Kenya.', 'aid', []),
    ('Italy received $3 million from Spain.', 'aid', ['to']), ('Italy imported $5 million in goods from Kenya.', 'export', ['to']), ('News from Italy to Spain travels fast.', 'export', [])]


def main(target):
    import more
    import spacy
    import wording
    actions, model, nlp = seek.actions(), wording.Entail(os.environ['MNLI_DIR']), spacy.load('en_core_web_md')
    found = [closer.usable(x) for x in more.find([(nlp(s), 'ital(y|ian)', actions[a][1], actions[a][0]) for s, a, _ in SENTENCES + TRAPS])]
    jobs = sorted({t for (_, a, _), some in zip(SENTENCES + TRAPS, found, strict=True) for f in some
                   for t in (*closer.meaning.asked(actions, a, f), *closer.closeness.asked(actions, a, f['frame']))})
    said, out = dict(zip(jobs, model(jobs), strict=True)), []
    for (s, a, want), some in zip(SENTENCES + TRAPS, found, strict=True):
        (_, _, frames), = closer.put_together([('', '', a, some)], said)[0]
        got = closer.closest(frames, *(t.get(a, {}) for t in closer.put_together([('', '', a, some)], said)[1:]))
        out.append([s, a, want, [[f['full'], f['rule']] for f in some], {k: got[k] for k in ('fuller', 'more')}])
    closer.meaning.write(target, out)
    show(out)


def right(out, kind):
    return [r for r in out if sorted(r[4][kind]) == sorted(r[2])]


def show(out):
    n = len(SENTENCES)
    for who, some in (('plain sentences', out[:n]), ('traps', out[n:])):
        for kind in ('fuller', 'more'):
            good = right(some, kind)
            print(f'{who}, {kind}: {len(good)} of {len(some)}', *(json.dumps([*r[:4], r[4][kind]]) for r in some if r not in good), sep='\n   ')


if __name__ == '__main__':
    main(*sys.argv[1:])

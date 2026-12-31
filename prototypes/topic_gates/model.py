#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How strongly does the model say that a sentence implies each statement? No label is read.

    MNLI_DIR=... python3 model.py CAND_DIR PAIRS.json OUT.json K N       # every Nth pair from the Kth, to OUT.json.K
    python3 model.py join OUT.json N
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402


def main(cand, pairs, target, k, n):
    sys.path[:0] = [f'{HERE}/../who_did_what', f'{HERE}/../other_wordings']
    import relations
    import wording
    relations.TEST, relations.PRACTICE = actions.everything(), {}
    asked = [(f"{p['id']} {r['id']}", way, r['text'], said) for p in actions.read(pairs)[int(k)::int(n)] for way, said in relations.statements(p['relation'], p['x']).items()
             for r in actions.read(f"{cand}/{p['id']}.json")['top']]
    out = {}
    for (key, way, *_), s in zip(asked, wording.Entail(os.environ['MNLI_DIR'])([a[2:] for a in asked]), strict=True):
        out.setdefault(key, {})[way] = round(float(s), 4)
    actions.write(f'{target}.{k}', out)
    print(len(out), 'sentences')


if __name__ == '__main__':
    if sys.argv[1] == 'join':
        actions.write(sys.argv[2], {k: v for i in range(int(sys.argv[3])) for k, v in sorted(actions.read(f'{sys.argv[2]}.{i}').items())})
    else:
        main(*sys.argv[1:])

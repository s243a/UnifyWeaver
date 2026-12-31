#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New pairs of searches. No test of a search list used their actions, and no sentence of theirs was judged before.

    python3 seek.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 seek.py seen CAND_DIR ...                        # run/seen_texts.json, hashes of the texts judged since the last test of a list, beside the older ones
    python3 seek.py pick counts.json wide.json
    python3 seek.py scan RELEVER_DIR wide.json WORK_DIR
    python3 seek.py rank ENCODER_DIR QUICK_DIR wide.json WORK_DIR CAND_DIR K N   # every Nth name from the Kth
    python3 seek.py model wide.json CAND_DIR OUT.json K N    # the language model's score, both ways round
    python3 seek.py keep wide.json CAND_DIR OUT.json ...     # pairs.json and run/model.json

The steps are those of ../more_frames/seek.py, with the actions that ../topic_gates and ../kind_check wrote. Import this file first of all.
"""
import collections
import importlib.util
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/../{path}.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


sys.path[:0] = [f'{HERE}/../topic_gates']
last = load('more_seek_of_lists', 'more_frames/seek')
kind = load('kind_actions_of_lists', 'kind_check/kind_actions')
topic = kind.actions
OLD_SENTENCES, OLD = last.judged, last.actions()
# An action of another kind of party ("accuse/company") is left out when the action itself was used in a list.
NEW = {k: v for k, v in {**topic.NEW, **topic.MORE, **kind.NEW}.items() if k.split('/')[0] not in OLD}
WANTED, EACH, SEED, LEAST, BIGGEST, DEPTH, KEPT = 640, 12, 20270201, 3, 10000, 20, 330
OFTEN = 5                                                                 # one name in so many pairs at most; what costs time is its sentences, not its pairs
VOTES = ('topic_gates/run/practice_votes', 'topic_gates/run/test_votes', 'direction_check/run/votes', 'kind_check/run/votes')


def read(path):
    with open(path) as f:
        return json.load(f)


def actions():
    """Every action so far, these included."""
    return {**OLD, **topic.everything(), **kind.NEW}


def others():
    """Actions that a list used before."""
    return set(OLD)


def judged():
    """Every sentence that was judged before, whatever for."""
    return OLD_SENTENCES() | {k.split(' ')[1] for f in ('more_frames/run/votes', *VOTES) for k in read(f'{HERE}/../{f}.json')['A']}


# The older scripts do the work, with these actions, this seed and these files in place of their own.
digest, before = last.digest, last.before
fuller, related = last.last, last.last.last
for each in (last, fuller, related):
    each.HERE, each.NEW, each.WANTED, each.EACH, each.SEED, each.LEAST = HERE, NEW, WANTED, EACH, SEED, LEAST
before.NEW, before.WANTED, before.EACH, before.SEED, before.LEAST = NEW, WANTED, EACH, SEED, LEAST
before.others, before.judged, fuller.OLD_TEXTS = others, judged, f'{HERE}/../more_frames/run/seen_texts.json'


def lines(path, rows):
    with open(path, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')


def draw(rows):
    """As in ../who_did_what/pick_pairs.py: a pair of every action, then a second, and so on. Only names with few enough sentences."""
    names, rng, used, out = topic.kinds(), random.Random(f'{SEED}'), collections.Counter(), []
    groups = {k: sorted(n for a, n, b, c, m in rows if a == k and min(b, c) >= LEAST and m <= BIGGEST and n in names[NEW[k][1]]) for k in sorted(NEW)}
    order = sorted(groups)
    rng.shuffle(order)
    for k in order:
        rng.shuffle(groups[k])
    for _ in range(EACH):
        for k in order:
            n = min((n for n in groups[k] if used[n] < OFTEN and (k, n) not in out), key=lambda n: used[n], default=None)
            if n and len(out) < WANTED:
                used[n] += 1
                out.append((k, n))
    return sorted(out)


def roster(counts):
    known = topic.anchors()
    return [{'id': f's{i:03}', 'relation': k, 'x': n, 'anchor': known.get(n) or re.escape(n.lower())} for i, (k, n) in enumerate(draw(counts))]


def pick(counts, target):
    rows = roster(read(counts))
    lines(target, rows)
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')


def rank(*args):
    fuller.DEPTH = DEPTH
    fuller.rank(*args)


def model(pairs, cand, target, k, n):
    """The score of every sentence with both statements of its pair."""
    before.use()
    import wording
    from relations import statements
    jobs = [(p['id'], r['id'], w, r['text'], s) for p in read(pairs) for r in read(f"{cand}/{p['id']}.json")['top'] for w, s in statements(p['relation'], p['x']).items()][int(k)::int(n)]
    said = wording.Entail(os.environ['MNLI_DIR'])([j[3:] for j in jobs])
    with open(target, 'w') as f:
        json.dump([[*j[:3], s] for j, s in zip(jobs, said, strict=True)], f)


def twenty(cand, pair):
    """The sentences of one pair. Stops unless they are twenty, each with its own id and text, a finite cosine and the order that it gives."""
    top = read(f'{cand}/{pair}.json')['top']
    if not len(top) == len({r['id'] for r in top}) == len({digest(r['text']) for r in top}) == DEPTH:
        raise SystemExit(f'{pair}: not {DEPTH} different sentences')
    if not all(type(r['cosine']) is float and math.isfinite(r['cosine']) for r in top) or [r['id'] for r in top] != [r['id'] for r in sorted(top, key=lambda r: (-r['cosine'], r['id']))]:
        raise SystemExit(f'{pair}: a cosine is missing or the order is another')
    return top


def kept(every, cand, parts):
    """(the kept pairs, their scores, the best score of every pair). Kept are the pairs in which the language model likes some sentence best.
    It never saw a label, and Prolog has no say. So the lists where only Prolog would find something are left out."""
    said, best, ids = {}, {}, [p['id'] for p in every]
    if len(set(ids)) != len(ids):
        raise SystemExit('a pair stands there twice')
    for part in parts:
        for p, s, w, v in read(part):
            if w in said.setdefault(f'{p} {s}', {}):
                raise SystemExit('a sentence was scored twice')
            said[f'{p} {s}'][w] = v
            best[p] = max(best.get(p, v), v)
    if set(said) != {f"{p} {r['id']}" for p in ids for r in twenty(cand, p)} or any(set(v) != {'by', 'to'} or not all(type(x) is float and math.isfinite(x) for x in v.values()) for v in said.values()):
        raise SystemExit('not every sentence, also of the pairs that are left out, has its two finite scores')
    mine = set(sorted(best, key=lambda p: (-best[p], p))[:KEPT])
    return [p for p in every if p['id'] in mine], {k: v for k, v in said.items() if k.split(' ')[0] in mine}, [[p, best[p]] for p in sorted(best)]


def keep(pairs, cand, *parts):
    mine, said, best = kept(read(pairs), cand, parts)
    lines(f'{HERE}/pairs.json', mine)
    lines(f'{HERE}/run/best.json', best)
    with open(f'{HERE}/run/model.json', 'w') as f:
        json.dump(said, f, indent=0, sort_keys=True)
    print(len(mine), 'pairs kept of', len(best), 'with a best score of', round(sorted((v for _, v in best), reverse=True)[len(mine) - 1], 3), 'or more')


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'count': lambda *a: before.use()[1].count(*a), 'pick': pick, 'seen': fuller.seen, 'scan': related.scan, 'rank': rank, 'model': model, 'keep': keep}[what](*rest)

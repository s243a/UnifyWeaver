#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The sentences of every earlier test, so that none comes back under another id.

    python3 list_earlier.py write EARLIER_DIR     # run/seen_texts.json, before the new sentences are ranked

EARLIER_DIR has a folder of candidates for each name in EARLIER. Where the earlier test wrote down hashes of its sentences, the texts must still have them.
"""
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402

SEEN = f'{HERE}/run/seen_texts.json'
# {folder of candidates: where the test wrote down its sentences, or None}
EARLIER = {'sentence_structure_practice': None, 'sentence_structure_test': None, 'other_wordings': ('other_wordings', 'shortlist'), 'who_did_what_practice': None, 'who_did_what': ('who_did_what', 'shortlist'),
           'noun_rules': ('noun_rules', 'texts'), 'other_party': ('other_party', 'texts'), 'other_party_all': None, 'other_party_noun': None, 'rule_gates': ('rule_gates', 'texts'),
           'related_words': ('related_words', 'texts'), 'fuller_frames': ('fuller_frames', 'texts'), 'more_frames': ('more_frames', 'texts'), 'topic_gates_practice': ('topic_gates', 'practice_texts'),
           'topic_gates': ('topic_gates', 'texts'), 'direction_check': ('direction_check', 'texts'), 'kind_check': ('kind_check', 'texts')}


def written(folder, part):
    """{(pair, sentence): the start of the sha256 of its text}, from any of the shapes that frozen.json had."""
    out = {}
    for k, v in seek.read(f'{HERE}/../{folder}/frozen.json')[part].items():
        if isinstance(v, dict):
            out |= {(k, s): h for s, h in v.items()}
        elif isinstance(v, list) and v and isinstance(v[0], list):
            out |= {(k, s): h for s, _, h in v}
        else:
            out[tuple(k.split(' '))] = v[1] if isinstance(v, list) else v
    return out


def same(texts, pinned):
    """The keys whose text isn't there or isn't the one that the test wrote down."""
    return [k for k, h in pinned.items() if len(h) < 16 or k not in texts or not hashlib.sha256(texts[k].encode()).hexdigest().startswith(h)]


def look(folder):
    """(the normalized hashes of all earlier sentences, how many each test had, how many of them are pinned). Stops when a text is not the frozen one."""
    out, counts = set(), {}
    for name, where in EARLIER.items():
        texts = {(os.path.basename(p)[:-5], r['id']): r['text'] for p in sorted(glob.glob(f'{folder}/{name}/*.json')) for r in seek.read(p)['top']}
        pinned = written(*where) if where else {}
        if not texts or same(texts, pinned):
            raise SystemExit(f'{name}: not the sentences of that test')
        out |= {seek.digest(t) for t in texts.values()}
        counts[name] = [len(texts), len(pinned)]
    return out, counts


def check(folder):
    """Stops unless run/seen_texts.json is exactly what the earlier tests give, together with the hashes that they carried on."""
    seen, counts = look(folder)
    seen |= set(seek.read(seek.fuller.OLD_TEXTS))
    if sorted(seen) != seek.read(SEEN):
        raise SystemExit('run/seen_texts.json is not what the earlier tests give')
    return {'texts': len(seen), 'sentences and how many of them were pinned': counts}


def write(folder):
    seen, counts = look(folder)
    seek.topic.write(SEEN, sorted(seen | set(seek.read(seek.fuller.OLD_TEXTS))))
    print(len(seek.read(SEEN)), counts)


if __name__ == '__main__':
    {'write': write}[sys.argv[1]](*sys.argv[2:])

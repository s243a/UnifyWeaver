#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The one scoring of the test, on the machine that has practice's numbers. Each step once.

    BERT_DIR=... python3 score_once.py numbers WORK COMMIT     the sentences' numbers and BERT's fits, kept in STATE
    BERT_DIR=... python3 score_once.py score WORK COMMIT       run/real_result.json

Frozen before the test was read. Both steps ask that the votes are committed and that WORK is the reading they came
from. The numbers are made as vectors.py made practice's, which are used again as they are. BERT is bert-base-uncased,
its two files pinned in ../attention_links/bert.py (BERT_DIR has weights.bin and vocab.txt), and nothing in it is
trained. CPU, nothing from the network, no sentence in what comes back.

A part that settings.json stops isn't scored, and the result says why. The other one still is."""
import vectors as made_before  # noqa: I001  first: it sets the threads, before numpy and torch
import json
import os
import sys

import fit_bert
import real
import score
import score_pairs

R, AFTER, STATE = real.reading, real.after, made_before.STATE
RESULT, SETTLED, PRACTICE, MADE = (f'{real.HERE}/run/{n}.json' for n in ('real_result', 'settled', 'practice_votes', 'practice_vectors'))
NUMBERS = f'{STATE}/real_numbers_made.json'
sys.path.append(os.path.normpath(f'{real.HERE}/../attention_links'))


class Words:
    """BERT's word pieces under the names that fit_bert.py asks for."""
    def __init__(self, tokenizer):
        self.of = tokenizer
        self.cls_token_id, self.sep_token_id, self.mask_token_id = (tokenizer.token_to_id(t) for t in ('[CLS]', '[SEP]', '[MASK]'))

    def encode(self, text, add_special_tokens):
        return self.of.encode(text, add_special_tokens=add_special_tokens).ids


def read(path):
    return json.loads(R.data(path))


def practice_numbers():
    """Practice's, if they are those that the penalties came from."""
    text = R.data(f'{STATE}/vectors.json')
    if not R.sha(text) == read(MADE)['made']['vectors'] == read(SETTLED)['from']['vectors'] or read(MADE)['settled'] != R.sha(R.data(SETTLED)) or read(SETTLED)['from']['practice_votes.json'] != R.sha(R.data(PRACTICE)):
        raise SystemExit("not practice's numbers, votes and penalties")
    return json.loads(text)


def inputs(work, commit):
    """All that goes in, by hash, or a stop. Nothing is written."""
    if os.path.exists(RESULT):
        raise SystemExit('scored before')
    R.at(commit)
    for path in (R.READY, AFTER.VOTES, AFTER.RECEIPTS):
        AFTER.committed(path)
    R.pinned(work)
    R.check(work)
    audit = R.data(f'{work}/audit.json')
    if read(AFTER.RECEIPTS)['audit'] != R.sha(audit):
        raise SystemExit('the votes are from another reading')
    if json.loads(audit)['files'] != R.hashes(work):
        raise SystemExit('the audit is of other files')
    if made_before.versions() != made_before.VERSIONS:
        raise SystemExit(f'other versions: {made_before.versions()}')
    folder = made_before.model_folder()
    if {f: R.sha(R.data(f'{folder}/{f}')) for f in made_before.FILES} != made_before.FILES:
        raise SystemExit('not the pinned model')
    if extra := {f for f in os.listdir(folder) if f.endswith(('.json', '.safetensors', '.bin', '.txt', '.py', '.model'))} - set(made_before.FILES) - {'modules.json', 'sentence_bert_config.json'}:
        raise SystemExit(f'files that could change how the model loads: {sorted(extra)}')
    import bert
    for name in bert.SHA256:
        bert.pinned(name)
    practice_numbers()
    texts = real.sentences(work)
    return texts, {'commit': commit, **{os.path.basename(p): R.sha(R.data(p)) for p in (R.READY, AFTER.VOTES, AFTER.RECEIPTS, PRACTICE, SETTLED, MADE)}, 'audit': R.sha(audit),
                   'sentences': R.sha(json.dumps(texts)), 'readings': len(texts), 'versions': made_before.VERSIONS, 'models': {'e5-small-v2': made_before.FILES, 'bert-base-uncased': bert.SHA256}}


def numbers(work, commit):
    texts, what = inputs(work, commit)
    import bert
    import torch
    import transformers
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = made_before.model_folder()
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval()
    masked, words = bert.model(), Words(bert.tokenizer())
    if {(p.device.type, p.dtype) for m in (model, masked) for p in m.parameters()} != {('cpu', torch.float32)}:
        raise SystemExit('a model is not on the CPU in float32')
    made_before.tokens(texts.values(), tokenizer, model.config.max_position_embeddings)
    made_before.begin('real_numbers', {'inputs': what})
    vectors = dict(zip(texts, made_before.embed(list(texts.values()), model, tokenizer)))
    made_before.sound(vectors, texts)
    fit = {p['sentence']: fit_bert.fit(masked, words, p) for p in score_pairs.PAIRS}
    R.new(NUMBERS, {'inputs': what, 'vectors': vectors, 'fit': fit})
    R.new(f'{STATE}/real_numbers_end.json', {'numbers': R.sha(R.data(NUMBERS)), 'ended': R.now()})
    print(len(vectors), 'sentences have their numbers, and', len(fit), 'pairs their fit')


def stopped(check):
    """Why settings.json doesn't let a part be scored, or None."""
    try:
        check()
    except SystemExit as e:
        return str(e)
    return None


def once(work, commit):
    texts, what = inputs(work, commit)
    try:
        text, end = R.data(NUMBERS), read(f'{STATE}/real_numbers_end.json')
    except FileNotFoundError:
        raise SystemExit('numbers has not ended well on this machine') from None
    made = json.loads(text)
    if end['numbers'] != R.sha(text) or made['inputs'] != what:
        raise SystemExit('not the numbers that were made from this')
    made_before.sound(made['vectors'], texts)
    practice, test, penalty = read(PRACTICE), read(AFTER.VOTES), read(SETTLED)['penalty']
    score.decided('test', test['A'])                       # a vote that is missing or too many stops all of it
    if {r: set(v) for r, v in test['B'].items() if r in 'AB'} != dict.fromkeys('AB', {p['sentence'] for p in score_pairs.PAIRS if p['part'] == 'test'}):
        raise SystemExit('A and B answer every sentence of the test, and nothing else')
    why = {'A': stopped(lambda: score.checked('test', test['A'])), 'B': stopped(lambda: score_pairs.settled('test', test['B']))}
    made_before.begin('real_score', {'inputs': what, 'numbers': R.sha(text)})
    out = {'A': {'not scored': why['A']} if why['A'] else score.report(practice['A'], test['A'], {**practice_numbers(), **made['vectors']}, penalty),
           'B': {'not scored': why['B']} if why['B'] else score_pairs.report(practice['B'], test['B'], read(f'{real.HERE}/noun_kinds.json'), made['fit'])}
    R.new(RESULT, {**out, 'from': {**what, 'numbers': R.sha(text), 'penalty': penalty}, 'began': read(f'{STATE}/real_score.json')['began'], 'ended': R.now()})
    print('scored once: bring back run/real_result.json')


if __name__ == '__main__':
    {'numbers': numbers, 'score': once}[sys.argv[1]](*sys.argv[2:])

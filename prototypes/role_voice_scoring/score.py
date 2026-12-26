# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer the role and voice pairs with each arm in README.md, once.

    python3 score.py record MINILM_DIR MNLI_DIR   # write inputs.json, before the run
    python3 score.py check MINILM_DIR MNLI_DIR    # inputs, versions and counts, no answers
    python3 score.py run MINILM_DIR MNLI_DIR      # write run/, or stop if it exists
"""
import collections
import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

import arms
import report

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
COUNTS = {'yes': 71, 'no': 62, 'open': 111, 'depends': 10}
MODEL_SAYS = {'0': 'CONTRADICTION', '1': 'NEUTRAL', '2': 'ENTAILMENT'}
AS_ANSWER = {'ENTAILMENT': 'yes', 'CONTRADICTION': 'no', 'NEUTRAL': 'open'}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def folder_sha(path):
    """One hash for every file in a folder, names included."""
    digest = hashlib.sha256()
    for folder, below, files in os.walk(path):
        below[:] = sorted(d for d in below if d != '__pycache__')
        for f in sorted(files):
            full = os.path.join(folder, f)
            digest.update(f'{os.path.relpath(full, path)} {sha(full)}\n'.encode())
    return digest.hexdigest()


def export():
    return subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt',
                           os.path.join(HERE, 'export_pairs.pl')],
                          check=True, capture_output=True, text=True).stdout


def inputs(minilm, mnli):
    import en_core_web_sm
    repo = ['tests/fixtures/role_voice_pairs.pl'] + [
        f'prototypes/sentence_structure_test/{f}' for f in ('parse_roles.py', 'retrieve.py',
                                                            'manifest.py')] + [
        f'prototypes/role_voice_scoring/{f}' for f in ('arms.py', 'score.py', 'report.py',
                                                       'export_pairs.pl')] + [
        f'src/unifyweaver/grammar/{f}' for f in ('bounded_grammar.pl', 'bounded_grammar_rules.pl',
                                                 'bounded_lexicon.pl')]
    out = {p: sha(os.path.join(ROOT, p)) for p in repo}
    out['exported pairs and roles'] = hashlib.sha256(export().encode()).hexdigest()
    out |= {f'MiniLM/{f}': sha(os.path.join(minilm, f)) for f in ('model.onnx', 'tokenizer.json')}
    out |= {f'MNLI/{f}': sha(os.path.join(mnli, f))
            for f in ('config.json', 'model.safetensors', 'vocab.json', 'merges.txt')}
    out['en_core_web_sm files'] = folder_sha(os.path.dirname(en_core_web_sm.__file__))
    return out | {p: importlib.metadata.version(p) for p in (
        'spacy', 'en_core_web_sm', 'numpy', 'onnxruntime', 'tokenizers', 'torch', 'transformers',
        'safetensors')}


def load():
    data = json.loads(export())
    pairs, sentences = data['pairs'], {s['text']: s for s in data['sentences']}
    assert len({p['id'] for p in pairs}) == len(pairs) == 127
    assert collections.Counter(g for *_, g in directions(pairs)) == COUNTS
    assert {p[side] for p in pairs for side in 'ab'} == set(sentences)
    assert len(report.SWAPPED) == 18 and len(report.VOICE) == 12
    of = {p['id']: p for p in pairs}
    assert all(of[i]['forward'] == of[i]['backward'] == 'open' for i in report.SWAPPED)
    assert all(of[i]['forward'] == of[i]['backward'] == 'yes' for i in report.VOICE)
    return pairs, sentences


def directions(pairs):
    for p in pairs:
        yield p, 'forward', p['a'], p['b'], p['forward']
        yield p, 'backward', p['b'], p['a'], p['backward']


def trained_model(folder, todo):
    """RoBERTa-large trained on MultiNLI: entailment, contradiction, neutral."""
    import torch
    from safetensors.torch import load_file
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer
    config = json.load(open(os.path.join(folder, 'config.json')))
    assert config['id2label'] == MODEL_SAYS
    tokenizer = RobertaTokenizer(os.path.join(folder, 'vocab.json'),
                                 os.path.join(folder, 'merges.txt'))
    model = RobertaForSequenceClassification(RobertaConfig(**config)).eval()
    left = model.load_state_dict(load_file(os.path.join(folder, 'model.safetensors')),
                                 strict=False)
    assert not left.missing_keys, left.missing_keys
    # The classifier reads the first token itself, so the model has no use for the pooler.
    assert set(left.unexpected_keys) == {'roberta.pooler.dense.weight',
                                         'roberta.pooler.dense.bias'}
    out = []
    for start in range(0, len(todo), 32):
        part = todo[start:start + 32]
        batch = tokenizer([a for a, _ in part], [b for _, b in part],
                          padding=True, return_tensors='pt')
        with torch.no_grad():
            logits = model(**batch).logits
        assert logits.shape == (len(part), 3) and logits.isfinite().all()
        out += [AS_ANSWER[MODEL_SAYS[str(i)]] for i in logits.argmax(1).tolist()]
    return out


def cosines(folder, pairs):
    import retrieve  # from the G2 test; arms.py put its folder on the path
    texts = sorted({p[s] for p in pairs for s in 'ab'})
    vectors = dict(zip(texts, retrieve.Encoder(folder)(texts), strict=True))
    return {p['id']: float(vectors[p['a']] @ vectors[p['b']]) for p in pairs}


def answers(pairs, sentences, mnli):
    """The arms get sentences only. The gold answer is added after every arm has spoken."""
    import spacy
    nlp = spacy.load('en_core_web_sm')
    read = {s: arms.read(nlp(s)) for s in sentences}
    asked = [(a, b) for _, _, a, b, _ in directions(pairs)]
    said = []
    for (a, b), model in zip(asked, trained_model(mnli, asked), strict=True):
        x, y, s, t = read[a], read[b], sentences[a], sentences[b]
        said.append({
            'always open': 'open',
            'words': arms.by_words(x, y),
            'spaCy roles': arms.with_roles(x, y, x[2], y[2]),
            'our parser': arms.with_roles(x, y, s['parser'], t['parser']),
            'written roles': arms.with_roles(x, y, s['written'], t['written']),
            'trained model': model,
            'both parsed': s['parser'] is not None and t['parser'] is not None})
    rows = [{'id': p['id'], 'group': p['group'], 'given': bool(p['given']), 'way': way,
             'gold': gold, **row}
            for (p, way, _, _, gold), row in zip(directions(pairs), said, strict=True)]
    assert len(rows) == 254
    assert all(r[arm] in report.ANSWERS for r in rows for arm in report.ARMS)
    return rows


def main(mode, minilm, mnli):
    pairs, sentences = load()
    found = inputs(minilm, mnli)
    path, run = os.path.join(HERE, 'inputs.json'), os.path.join(HERE, 'run')
    if mode == 'record':
        assert not os.path.exists(run), 'already scored'
        with open(path, 'w') as f:
            f.write(json.dumps(found, indent=1) + '\n')
    expected = json.load(open(path))
    wrong = [k for k in found.keys() | expected.keys() if found.get(k) != expected.get(k)]
    if wrong:
        sys.exit(f'inputs differ from inputs.json: {sorted(wrong)}')
    print('inputs match;', COUNTS)
    if mode != 'run':
        return
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, check=True,
                            capture_output=True, text=True).stdout.strip()
    os.mkdir(run)  # stops here if the test was run before
    rows, cosine = answers(pairs, sentences, mnli), cosines(minilm, pairs)
    text = report.report(rows, cosine)
    files = {'answers.jsonl': ''.join(json.dumps(r) + '\n' for r in rows),
             'cosines.json': json.dumps(cosine, indent=1) + '\n', 'result.txt': text}
    for name, body in files.items():
        with open(os.path.join(run, name), 'x') as f:
            f.write(body)
    receipt = {'commit': commit, 'inputs.json': sha(path),
               'finished': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),
               **{name: hashlib.sha256(body.encode()).hexdigest() for name, body in files.items()}}
    with open(os.path.join(run, 'receipt.json'), 'x') as f:
        f.write(json.dumps(receipt, indent=1) + '\n')
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])

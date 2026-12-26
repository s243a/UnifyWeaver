# SPDX-License-Identifier: MIT OR Apache-2.0
"""Score the arms in README.md on the role and voice pairs.

    python3 score.py check MINILM_DIR MNLI_DIR    # inputs, versions and denominators only
    python3 score.py run MINILM_DIR MNLI_DIR      # writes run/answers.jsonl and run/result.txt
"""
import collections
import hashlib
import importlib.metadata
import json
import os
import pickle
import subprocess
import sys
import types

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
SCENES = ('chase', 'follow', 'see', 'help', 'phone', 'visit')
ANSWERS = ('yes', 'no', 'open')
ARMS = ('always open', 'words', 'words + spaCy roles', 'words + our parser',
        'words + written roles', 'trained model')
ROLE_SET = tuple(f'{s}_{p}' for s in SCENES for p in ('swap', 'swap_passive', 'negated_swap'))
VOICE_SET = tuple(f'{s}_{p}' for s in SCENES for p in ('voice', 'negated_voice'))


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def inputs(minilm, mnli):
    repo = ('tests/fixtures/role_voice_pairs.pl',
            'prototypes/sentence_structure_test/parse_roles.py',
            'prototypes/role_voice_scoring/arms.py',
            'prototypes/role_voice_scoring/export_pairs.pl',
            'src/unifyweaver/grammar/bounded_grammar.pl',
            'src/unifyweaver/grammar/bounded_grammar_rules.pl',
            'src/unifyweaver/grammar/bounded_lexicon.pl')
    out = {p: sha(os.path.join(ROOT, p)) for p in repo}
    out |= {f'MiniLM/{f}': sha(os.path.join(minilm, f)) for f in ('model.onnx', 'tokenizer.json')}
    out |= {f'MNLI/{f}': sha(os.path.join(mnli, f))
            for f in ('config.json', 'pytorch_model.bin', 'vocab.json', 'merges.txt')}
    out |= {p: importlib.metadata.version(p) for p in
            ('spacy', 'en_core_web_sm', 'numpy', 'onnxruntime', 'tokenizers', 'torch',
             'transformers')}
    return out


def load():
    text = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt',
                           os.path.join(HERE, 'export_pairs.pl')],
                          check=True, capture_output=True, text=True).stdout
    data = json.loads(text)
    return data['pairs'], {s['text']: s for s in data['sentences']}


def directions(pairs):
    for p in pairs:
        yield p, 'forward', p['a'], p['b'], p['forward']
        yield p, 'backward', p['b'], p['a'], p['backward']


def denominators(pairs):
    gold = [g for *_, g in directions(pairs)]
    ids = {p['id'] for p in pairs}
    assert set(ROLE_SET + VOICE_SET) <= ids
    assert (len(pairs), len(gold), gold.count('depends')) == (127, 254, 10)
    count = collections.Counter(gold)
    return ', '.join(f'{a} {count[a]}' for a in ANSWERS + ('depends',))


class OnlyTensors(pickle.Unpickler):
    """The model file is an old pickle, which could run code. Allow tensors and nothing else."""
    def find_class(self, module, name):
        if (module, name) in {('collections', 'OrderedDict'),
                              ('torch._utils', '_rebuild_tensor_v2'),
                              ('torch', 'FloatStorage'), ('torch', 'LongStorage')}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'{module}.{name} is not allowed')


def weights(path):
    import torch
    reader = types.ModuleType('only_tensors')
    reader.Unpickler, reader.load = OnlyTensors, lambda f, **k: OnlyTensors(f, **k).load()
    return torch.load(path, map_location='cpu', weights_only=False, pickle_module=reader)


def trained_model(folder, todo):
    """RoBERTa-large trained on MultiNLI: entailment, contradiction, neutral."""
    import torch
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer
    config = json.load(open(os.path.join(folder, 'config.json')))
    say = {'ENTAILMENT': 'yes', 'CONTRADICTION': 'no', 'NEUTRAL': 'open'}
    tokenizer = RobertaTokenizer(os.path.join(folder, 'vocab.json'),
                                 os.path.join(folder, 'merges.txt'))
    model = RobertaForSequenceClassification(RobertaConfig(**config)).eval()
    left = model.load_state_dict(weights(os.path.join(folder, 'pytorch_model.bin')), strict=False)
    assert not left.missing_keys, left.missing_keys
    print('weights not used:', left.unexpected_keys)
    out = []
    for start in range(0, len(todo), 32):
        batch = tokenizer([a for a, _ in todo[start:start + 32]],
                          [b for _, b in todo[start:start + 32]],
                          padding=True, return_tensors='pt')
        with torch.no_grad():
            best = model(**batch).logits.argmax(1).tolist()
        out += [say[config['id2label'][str(i)]] for i in best]
    return out


def cosines(folder, pairs):
    sys.path.insert(0, os.path.join(HERE, '..', 'sentence_structure_test'))
    import retrieve
    texts = sorted({p[s] for p in pairs for s in 'ab'})
    vectors = dict(zip(texts, retrieve.Encoder(folder)(texts)))
    return {p['id']: float(vectors[p['a']] @ vectors[p['b']]) for p in pairs}


def answers(pairs, sentences, mnli):
    import spacy
    nlp = spacy.load('en_core_web_sm')
    read = {s: arms.read(nlp(s)) for s in sentences}
    rows = list(directions(pairs))
    trained = trained_model(mnli, [(a, b) for _, _, a, b, _ in rows])
    for (p, way, a, b, gold), model in zip(rows, trained):
        x, y, s, t = read[a], read[b], sentences[a], sentences[b]
        yield {'id': p['id'], 'group': p['group'], 'way': way, 'gold': gold,
               'always open': 'open',
               'words': arms.by_words(x, y),
               'words + spaCy roles': arms.with_roles(x, y, x[2], y[2]),
               'words + our parser': arms.with_roles(x, y, s['parser'], t['parser']),
               'words + written roles': arms.with_roles(x, y, s['written'], t['written']),
               'trained model': model}


def right(rows, arm):
    return sum(r[arm] == r['gold'] for r in rows)


def report(rows, cosine, pairs):
    single = [r for r in rows if r['gold'] != 'depends']
    lines = ['Right out of the directions with one answer', '']

    def table(title, parts):
        lines.append(f'{title:<34}' + ''.join(f'{a.replace("words + ", "+ "):>17}' for a in ARMS))
        for label, part in parts:
            if part:
                lines.append(f'{label + f" ({len(part)})":<34}'
                             + ''.join(f'{right(part, a):>17}' for a in ARMS))
        lines.append('')

    table('All', [('all', single)])
    table('By answer', [(a, [r for r in single if r['gold'] == a]) for a in ANSWERS])
    table('Decision sets', [(n, [r for r in single if r['id'] in ids])
                            for n, ids in (('swapped roles', ROLE_SET), ('voice', VOICE_SET))])
    table('By group', [(g, [r for r in single if r['group'] == g])
                       for g in dict.fromkeys(r['group'] for r in rows)])
    nine = ('voice', 'negated_voice', 'swap', 'swap_passive', 'negated', 'negated_passive',
            'negated_swap', 'agent_left_out', 'nobody_did')
    table('By scene, its nine pairs', [
        (s, [r for r in single if r['id'] in {f'{s}_{p}' for p in nine}]) for s in SCENES])
    given = {p['id'] for p in pairs if p['given']}
    table('Extra fact given, not shown', [('given', [r for r in single if r['id'] in given])])

    lines.append('Against words alone: fixed, broken')
    for arm in ARMS[2:]:
        fixed = sum(r[arm] == r['gold'] != r['words'] for r in single)
        broken = sum(r['words'] == r['gold'] != r[arm] for r in single)
        lines.append(f'  {arm:<24}{fixed:>4}{broken:>4}')
    roles = right([r for r in single if r['id'] in ROLE_SET], 'words + spaCy roles')
    voice = right([r for r in single if r['id'] in VOICE_SET], 'words + spaCy roles')
    lines += ['', f'Mechanism check: swapped roles {roles} of 36 (needs 30), voice {voice} of 24 '
              f'(needs 22): {"pass" if roles >= 30 and voice >= 22 else "fail"}', '']

    unsure = [r for r in rows if r['gold'] == 'depends']
    lines.append('What the arms say on the 10 "depends" directions (no arm can answer "depends")')
    for arm in ARMS:
        said = collections.Counter(r[arm] for r in unsure)
        less = collections.Counter(r[arm] for r in unsure if r['id'] != 'unclear_it_dog')
        lines.append(f'  {arm:<24}' + ', '.join(f'{a} {said[a]}' for a in ANSWERS)
                     + '; without unclear_it_dog ' + ', '.join(f'{a} {less[a]}' for a in ANSWERS))

    lines += ['', 'Cosine of the two sentences (MiniLM), one number a pair, no cut-off']
    for label, part in (('voice', VOICE_SET), ('swapped', [i for i in ROLE_SET if 'neg' not in i]),
                        ('negated', [f'{s}_negated' for s in SCENES])):
        values = sorted(cosine[i] for i in part)
        lines.append(f'  {label:<10}{len(values):>3} pairs, {values[0]:.3f} to {values[-1]:.3f}, '
                     f'mean {sum(values) / len(values):.3f}')
    beats = [cosine[f'{s}_voice'] > cosine[f'{s}_{p}'] for s in SCENES
             for p in ('swap', 'swap_passive', 'negated', 'negated_passive')]
    lines.append(f'  same claim scores above the swap in {sum(beats[0::4]) + sum(beats[1::4])} of 12, '
                 f'above the denial in {sum(beats[2::4]) + sum(beats[3::4])} of 12')
    same = [cosine[p['id']] for p in pairs if p['forward'] == p['backward'] == 'yes']
    rest = [cosine[p['id']] for p in pairs if not p['forward'] == p['backward'] == 'yes']
    wins = sum((x > y) + (x == y) / 2 for x in same for y in rest) / len(same) / len(rest)
    lines.append(f'  same claim ({len(same)}) above other pairs ({len(rest)}): {wins:.3f} of the time, '
                 '0.5 is chance')
    return '\n'.join(lines) + '\n'


def main(mode, minilm, mnli):
    found = inputs(minilm, mnli)
    path = os.path.join(HERE, 'inputs.json')
    if mode == 'record':
        json.dump(found, open(path, 'w'), indent=1)
    expected = json.load(open(path))
    wrong = [k for k in found.keys() | expected.keys() if found.get(k) != expected.get(k)]
    if wrong:
        sys.exit(f'inputs differ from inputs.json: {sorted(wrong)}')
    pairs, sentences = load()
    print('inputs match;', denominators(pairs))
    if mode != 'run':
        return
    rows = list(answers(pairs, sentences, mnli))
    cosine = cosines(minilm, pairs)
    os.makedirs(os.path.join(HERE, 'run'), exist_ok=True)
    with open(os.path.join(HERE, 'run', 'answers.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    text = report(rows, cosine, pairs)
    open(os.path.join(HERE, 'run', 'result.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])

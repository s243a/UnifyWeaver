#!/usr/bin/env python3
"""Hash every input of the test, so that a run on other files stops.

    python3 manifest.py RELEVER_DIR MODEL_DIR > inputs.json
"""
import glob
import hashlib
import importlib.metadata as versions
import json
import os
import sys

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGES = ('numpy', 'onnxruntime', 'tokenizers', 'spacy', 'en-core-web-md')
SETTINGS = {'depth': 50, 'words_per_sentence': [8, 70], 'max_tokens': 256, 'pooling': 'mean',
            'cosine_decimals': 5, 'ties': 'lower sentence id', 'seed': 20261225}


def sha(*paths):
    h = hashlib.sha256()
    for path in paths:
        with open(path, 'rb') as f:
            while block := f.read(1 << 20):
                h.update(block)
    return h.hexdigest()


def label_files(root, event):
    found = sorted(glob.glob(f'{root}/data/labels/{int(event):04d}/*'))
    assert found, f'no RELEVER labels for query {event}'
    return found


def build(root, model):
    halves = {h: arms.load_words(f'{HERE}/words_{h}.json') for h in ('development', 'test')}
    return {
        'settings': SETTINGS,
        'packages': {p: versions.version(p) for p in PACKAGES},
        'files': {
            'model.onnx': sha(f'{model}/model.onnx'),
            'tokenizer.json': sha(f'{model}/tokenizer.json'),
            'queries.json': sha(f'{root}/data/queries/queries.json'),
            'corpus': sha(*sorted(glob.glob(f'{root}/data/corpus/*.gz'))),
            **{f'judged paragraphs, {h}': sha(*(p for e in sorted(w, key=int)
                                               for p in label_files(root, e)))
               for h, w in halves.items()},
            **{f'words_{h}.json': sha(f'{HERE}/words_{h}.json') for h in halves}}}


if __name__ == '__main__':
    print(json.dumps(build(*sys.argv[1:]), indent=1))

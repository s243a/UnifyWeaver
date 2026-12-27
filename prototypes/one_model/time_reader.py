#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How long the one model takes, step by step, and how much GPU memory it needs.

BERT_DIR=... python time_reader.py out.json                     # a few minutes. Needs torch, transformers, tokenizers and swipl
BERT_DIR=... python time_reader.py out.json --devices cpu       # without a GPU
WNDB=... python time_reader.py --prepare                        # needs spacy and WordNet: writes timing_texts.json again

timing_texts.json holds 16 made-up paragraphs and one long text of five of them, already cut into words, with the uses that the word table gives each word.
So neither spaCy nor WordNet is needed where the timing runs, and those two steps are not in the times.
"""
import json
import os
import statistics
import subprocess
import sys
import time

import torch

import reader
from reader import HERE, Reader, tables

FILE = f'{HERE}/timing_texts.json'
MANY = 64                                                                  # texts in one measurement
TOGETHER = (1, 8, 32)


class Word:
    def __init__(self, i, text, idx):
        self.i, self.text, self.idx, self.lower_ = i, text, idx, text.lower()

    def __len__(self):
        return len(self.text)


class Sentence(list):
    @property
    def start(self):
        return self[0].i


class Doc(list):
    """As much of a spaCy document as reader.py uses."""

    def __init__(self, row):
        super().__init__(Word(i, *x) for i, x in enumerate(row['words']))
        cuts = [*row['starts'], len(self)]
        self.sents = [Sentence(self[a:b]) for a, b in zip(cuts, cuts[1:])]


def prepare():
    with open(FILE, encoding='utf-8') as f:
        texts = [r['text'] for r in json.load(f)['texts']]
    rows, uses = [], {}
    for x in texts:
        d = reader.splitter()(x)
        rows.append({'text': x, 'words': [[t.text, t.idx] for t in d], 'starts': [s.start for s in d.sents]})
        for s in d.sents:
            for t in s:
                w = t.text.replace('’', "'")
                uses[f'{w} {int(t.i == s.start)}'] = sorted(reader.words.uses(w, t.i == s.start))         # the table's own order changes from run to run
    return {'texts': rows, 'uses': uses}


def use_prepared():
    with open(FILE, encoding='utf-8') as f:
        data = json.load(f)
    docs = {r['text']: Doc(r) for r in data['texts']}
    table = {k: [(a, b) for a, b in v] for k, v in data['uses'].items()}
    reader.splitter = lambda: docs.__getitem__
    reader.words.uses = lambda w, first=False: table[f'{w} {int(first)}']
    return list(docs)


def wait(device):
    if device == 'cuda':
        torch.cuda.synchronize()


@torch.inference_mode()
def read(net, texts, together, device):
    """(what was read, seconds for each step)"""
    clock, times = time.perf_counter, {}
    a = clock()
    seen = [t for k in range(0, len(texts), together) for t in net.look_together(texts[k:k + together])]
    wait(device)
    b = clock()
    lines = [s for t in seen for s in t.lines()]
    c = clock()
    rows = iter(tables(lines))
    d = clock()
    for t in seen:
        t.table([next(rows) for _ in t.sentences])
    out = [net.finish(t) for t in seen]
    e = clock()
    times = {'BERT': b - a, 'word uses': c - b, 'Prolog': d - c, 'votes': e - d}
    return out, times


def same(one, two):
    """How many actions and pronouns differ, and the largest difference in a strength or trust."""
    other, far = 0, 0.0
    for (acts, links), (acts2, links2) in zip(one, two, strict=True):
        x, y = {a[1]: a for a in acts}, {a[1]: a for a in acts2}
        for v in x.keys() | y.keys():
            if v not in x or v not in y or x[v][:4] != y[v][:4]:
                other += 1
            else:
                far = max(far, *(abs(p - q) for p, q in zip(x[v][4:], y[v][4:])))
        for i in links.keys() | links2.keys():
            if links.get(i, (None,))[0] != links2.get(i, (None,))[0]:
                other += 1
            else:
                far = max(far, abs(links[i][1] - links2[i][1]))
    return {'differ': other, 'of': sum(len(a) + len(n) for a, n in one), 'largest difference': far}


def lesson(net, texts):
    """A made-up loss that sends a gradient through the word uses and the attention into all of BERT. Nothing is learned."""
    loss = 0
    for t in net.look_together(texts):
        loss = loss - t.scores.amax(-1).clamp(min=1e-6).log().mean() - (net.pronoun @ (t.attention[:, 1:, 0] + .001).log()).mean()
    loss.backward()


def peak(work):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    work()
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 2 ** 20)


def training(net, texts, sizes=(1, 2, 4, 8, 16, 32)):
    rows = []
    for n in sizes:
        some = (texts * n)[:n]
        try:
            lesson(net, some)                                              # the first one makes room for the gradients
            took = []
            for _ in range(5):
                net.zero_grad(set_to_none=False)
                torch.cuda.synchronize()
                a = time.perf_counter()
                lesson(net, some)
                torch.cuda.synchronize()
                took.append(time.perf_counter() - a)
            rows.append({'texts': n, 'seconds': statistics.median(took), 'MiB': peak(lambda: lesson(net, some))})
        except torch.cuda.OutOfMemoryError:
            rows.append({'texts': n, 'seconds': None, 'MiB': None})
            break
        finally:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        print('training', rows[-1], flush=True)
    return rows


def machine():
    out = {'torch': torch.__version__, 'threads': torch.get_num_threads(), 'cores': os.cpu_count(),
           'swipl': subprocess.run(['swipl', '--version'], capture_output=True, text=True).stdout.strip()}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out |= {'GPU': torch.cuda.get_device_name(), 'free MiB at start': free // 2 ** 20, 'total MiB': total // 2 ** 20}
    return out


def main():
    if '--prepare' in sys.argv:
        texts = prepare()
        with open(FILE, 'w', encoding='utf-8') as f:
            json.dump(texts, f, ensure_ascii=False, separators=(',', ':'))
            f.write('\n')
        return
    devices = sys.argv[sys.argv.index('--devices') + 1].split(',') if '--devices' in sys.argv else ['cpu', 'cuda', 'cuda half']
    out = {'machine': machine(), 'reading': [], 'training': {}}
    print(out['machine'], flush=True)
    if any(d.startswith('cuda') for d in devices):
        # On Windows and WSL a full GPU spills into ordinary memory and only gets slow. This makes it fail instead.
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(max(.1, (free - 300 * 2 ** 20) / total))
    *unique, long = use_prepared()
    texts = (unique * MANY)[:MANY]
    out['words'], out['sentences'] = sum(len(reader.splitter()(x)) for x in texts), sum(len(reader.splitter()(x).sents) for x in texts)
    one = [[('ran', [('verb(past)', 1)])]]
    tables(one)
    took = []
    for _ in range(7):
        a = time.perf_counter()
        tables(one)
        took.append(time.perf_counter() - a)
    out['Prolog start'] = statistics.median(took)
    print(f"{MANY} texts, {out['sentences']} sentences, {out['words']} words. Starting Prolog takes {out['Prolog start'] * 1000:.0f} ms", flush=True)
    net = Reader.load()
    first = None
    for name in devices:
        device = name.split()[0]
        net.bert.to(device).to(torch.float16 if 'half' in name else torch.float32)
        read(net, unique[:4], 2, device)                                   # the first call is slow
        for together in TOGETHER:
            runs = [read(net, texts, together, device) for _ in range(3 if device == 'cpu' else 7)]
            first = first or runs[0][0]
            row = {'device': name, 'together': together, **{k: statistics.median(t[k] for _, t in runs) for k in runs[0][1]},
                   'against the first': same(first, runs[-1][0])}
            row['all'] = statistics.median(sum(t.values()) for _, t in runs)
            if device == 'cuda':
                with torch.inference_mode():
                    row['MiB'] = peak(lambda: net.look_together(texts[:together]))
            out['reading'].append(row)
            print(row, flush=True)
        if name == 'cuda':
            out['training'] = {'paragraphs': training(net, unique)}
            out['training'][f'a text of {len(reader.splitter()(long))} words'] = training(net, [long])
    with open(sys.argv[1], 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main()

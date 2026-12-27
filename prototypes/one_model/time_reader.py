#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How long the one model takes, step by step, and how much GPU memory it needs.

BERT_DIR=... python time_reader.py out.json                     # a few minutes. Needs torch, transformers, tokenizers and swipl
BERT_DIR=... python time_reader.py out.json --cpu               # the CPU alone
WNDB=... python time_reader.py --prepare                        # needs spacy and WordNet: writes timing_texts.json again

timing_texts.json holds 16 made-up paragraphs and one long text of five of them, already cut into words, with the uses that the word table gives each word.
So neither spaCy nor WordNet is needed where the timing runs, and those two steps are not in the times.
"""
import functools
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time

import torch

import reader
from reader import HERE, Reader, tables

FILE = f'{HERE}/timing_texts.json'
HAS_GPU = torch.cuda.is_available()
MANY = 64                                                                  # texts in one measurement
TOGETHER = (1, 8, 32)
SIZES = (1, 2, 4, 8, 16, 32)                                               # paragraphs in one training step
TRIALS = {'CPU': 3, 'GPU': 7}
SEED = 0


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


class NotFinite(ValueError):
    pass


def lap(times, name, start, gpu):
    """Add the time since start to times[name]. The GPU is asked to finish first, or its time would land in the next step."""
    if gpu:
        torch.cuda.synchronize()
    now = time.perf_counter()
    times[name] = times.get(name, 0) + now - start
    return now


@torch.inference_mode()
def read(net, texts, together, gpu=False):
    """(what was read, seconds for each step). The steps are those of Reader.forward."""
    times, seen = {}, []
    at = time.perf_counter()
    for k in range(0, len(texts), together):
        docs, codes, ids, mask = net.encode(texts[k:k + together])
        at = lap(times, 'word pieces and padding', at, gpu)
        out = net.attend(ids, mask)
        at = lap(times, 'BERT, with the copy in', at, gpu)
        got = net.to_words(docs, codes, out)
        del out
        at = lap(times, 'pieces to words, with the copy back', at, gpu)
        seen += [net.score(*x) for x in got]
        at = lap(times, 'word-use layer', at, gpu)
    if not all(t.scores.isfinite().all() and t.attention.isfinite().all() for t in seen):
        raise NotFinite('BERT gave numbers that are not finite')
    at = time.perf_counter()                                               # the check isn't part of reading
    lines = [s for t in seen for s in t.lines()]
    at = lap(times, "each word's uses", at, gpu)
    rows = iter(tables(lines))
    at = lap(times, 'Prolog', at, gpu)
    for t in seen:
        t.table([next(rows) for _ in t.sentences])
    done = [net.finish(t) for t in seen]
    lap(times, 'votes', at, gpu)
    return done, times


def compare(one, two):
    """Every action and pronoun of one against two, with repeats counted, and the largest difference in a strength or trust."""
    out = {'of': 0, 'changed': 0, 'missing': 0, 'added': 0, 'largest difference': 0.0}
    for a, b in zip(one, two, strict=True):
        left, right = by_place(a), by_place(b)
        for place in left.keys() | right.keys():
            x, y = left.get(place, []), right.get(place, [])
            out['of'] += len(x)
            for said, numbers in list(x):
                match = next((z for z in y if z[0] == said), None)
                if match:
                    out['largest difference'] = max([out['largest difference'], *(abs(p - q) for p, q in zip(numbers, match[1]))])
                    x.remove((said, numbers))
                    y.remove(match)
            out['changed'] += min(len(x), len(y))
            out['missing'] += max(0, len(x) - len(y))
            out['added'] += max(0, len(y) - len(x))
    return out


def by_place(read_):
    """{verb or pronoun: [(what was read there, its strengths)]}"""
    acts, links = read_
    out = {}
    for rule, v, s, o, *numbers in acts:
        out.setdefault(('verb', v), []).append(((rule, s, o), numbers))
    for i, (noun, trust) in links.items():
        out.setdefault(('pronoun', i), []).append((noun, [trust]))
    if not all(math.isfinite(n) for some in out.values() for _, numbers in some for n in numbers):
        raise NotFinite('a strength or trust is not finite')
    return out


def lesson(net, texts):
    """A made-up loss that sends a gradient through the word uses and the attention into BERT. Nothing useful is learned."""
    loss = 0
    for t in net.look_together(texts):
        loss = loss - t.scores.amax(-1).clamp(min=1e-6).log().mean() - (net.pronoun @ (t.attention[:, 1:, 0] + .001).log()).mean()
    loss.backward()


def check_gradients(net):
    """Every gradient is finite, and the attention of every layer gets one."""
    for name, p in net.named_parameters():
        if p.grad is not None and not p.grad.isfinite().all():
            raise NotFinite(f'{name} got a gradient that is not finite')
    for i, layer in enumerate(net.bert.encoder.layer):
        g = layer.attention.self.query.weight.grad
        if g is None or not g.abs().max() > 0:
            raise ValueError(f'the gradient does not reach layer {i + 1}')


def check_unchanged(net, before):
    for name, p in net.named_parameters():
        if not torch.equal(p.detach().cpu(), before[name]):
            raise ValueError(f'{name} changed at a learning rate of 0')


MIB = 2 ** 20


def memory():
    free, total = torch.cuda.mem_get_info()
    return {'allocated': torch.cuda.memory_allocated() // MIB, 'reserved': torch.cuda.memory_reserved() // MIB, 'driver free': free // MIB, 'driver total': total // MIB}


def measured(work, empty=False):
    """Memory before the work and its highest point during it. Reserved is what PyTorch holds, allocated what it uses of that.

    empty: give back what PyTorch holds first. Not for timed work, which would then ask the driver for it again.
    """
    if empty:
        torch.cuda.empty_cache()
    before = memory()
    torch.cuda.reset_peak_memory_stats()
    result = work()
    torch.cuda.synchronize()
    return result, {'before': before, 'peak allocated': torch.cuda.max_memory_allocated() // MIB, 'peak reserved': torch.cuda.max_memory_reserved() // MIB, 'after': memory()}


def padded(net, texts, together):
    """[(texts, longest, word pieces without padding)] for each batch"""
    n = [len(net.tok.encode(x).ids) for x in texts]
    return [[len(b), max(b), sum(b)] for b in (n[k:k + together] for k in range(0, len(n), together))]


@torch.inference_mode()
def whole(net, texts, together, gpu):
    """Seconds for Reader.forward as anyone would call it, waiting for the GPU only before and after."""
    if gpu:
        torch.cuda.synchronize()
    a = time.perf_counter()
    net(texts, together)
    if gpu:
        torch.cuda.synchronize()
    return time.perf_counter() - a


SHOWN = ('device', 'texts together', 'status', 'whole, median', 'steps, median', 'same readings as the reference', 'memory from an empty store, MiB')


def reading(net, texts, name, reference, rows, save):
    """Time every batch size on one device. A size that runs out of memory is noted, and larger ones are not tried."""
    gpu = name.startswith('GPU')
    full = False
    for together in TOGETHER:
        row = {'device': name, 'texts together': together}
        rows.append(row)
        if full:
            row['status'] = 'skipped: a smaller batch ran out of memory'
            continue
        try:
            read(net, texts if gpu else texts[:together], together, gpu)   # the first run of a shape is slow
            work, runs, spent = functools.partial(read, net, texts, together, gpu), [], []
            for _ in range(TRIALS['GPU' if gpu else 'CPU']):
                run, m = measured(work) if gpu else (work(), None)
                runs.append(run)
                spent.append(m)
            reference = reference or runs[0][0]
            against = [compare(reference, r) for r, _ in runs]
            row |= {'status': 'ran', 'batches (texts, longest, pieces)': padded(net, texts, together),
                    'whole, seconds': [whole(net, texts, together, gpu) for _ in runs], 'steps, each trial': [t for _, t in runs],
                    'same readings as the reference': all(x['changed'] + x['missing'] + x['added'] == 0 for x in against), 'against the reference': against}
            row['whole, median'] = statistics.median(row['whole, seconds'])
            row['steps, median'] = {k: statistics.median(t[k] for _, t in runs) for k in runs[0][1]}
            if gpu:
                row['memory of each trial, MiB'] = spent
                row['memory from an empty store, MiB'] = measured(work, empty=True)[1]
        except torch.cuda.OutOfMemoryError:
            row['status'], full = 'out of memory', True
            torch.cuda.empty_cache()
        except NotFinite as e:
            if 'half' not in name:                                         # at half precision this is a result, not a fault
                raise
            row['status'] = f'not finite: {e}'
        save()
        print({k: v for k, v in row.items() if k in SHOWN}, flush=True)
    return reference


def training(net, texts, what, optimizer, rows, save):
    """Forward and backward at full precision. With optimizer: BERT in training mode and an AdamW step too, at a rate of 0."""
    torch.manual_seed(SEED)                                                # for dropout
    before = {k: p.detach().cpu().clone() for k, p in net.named_parameters()}
    opt = torch.optim.AdamW(net.bert.parameters(), lr=0.0) if optimizer else None
    net.bert.train(optimizer)
    full = False
    for n in SIZES if len(texts) > 1 else (1,):
        some = (texts * n)[:n]
        row = {'what': what, 'texts': n, 'longest and pieces': padded(net, some, n)[0][1:]}
        rows.append(row)
        if full:
            row['status'] = 'skipped: a smaller batch ran out of memory'
            continue

        def step():
            net.zero_grad(set_to_none=False)
            lesson(net, some)
            if opt:
                opt.step()
        try:
            step()                                                         # makes room for the gradients and the optimizer's state
            check_gradients(net)
            row['status'], row['trials'] = 'ran', []
            for _ in range(TRIALS['GPU']):
                torch.cuda.synchronize()
                a = time.perf_counter()
                step()
                torch.cuda.synchronize()
                row['trials'].append(time.perf_counter() - a)
            row['seconds'] = statistics.median(row['trials'])
            _, row['memory from an empty store, MiB'] = measured(step, empty=True)
            check_gradients(net)
        except torch.cuda.OutOfMemoryError:
            row.pop('trials', None)
            row['status'], full = 'out of memory', True
            torch.cuda.empty_cache()
        save()
        print({k: v for k, v in row.items() if k != 'trials'}, flush=True)
    check_unchanged(net, before)
    net.zero_grad(set_to_none=True)
    net.bert.eval()
    del opt
    torch.cuda.empty_cache()


def said(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        return ''


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def receipt():
    import bert
    import tokenizers
    import transformers
    learned = ('one_model/run/rules_layer.pt', 'clause_rules/run/whose.pt', 'trained_heads/run/weights.json')
    cpu = next((x.split(':')[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')), '') if os.path.exists('/proc/cpuinfo') else ''
    out = {'commit': said('git', 'rev-parse', 'HEAD'), 'changed files': said('git', 'status', '--porcelain', '--untracked-files=no', '.'),
           'texts': digest(FILE), 'BERT': bert.SHA256, 'learned': {x: digest(f'{HERE}/../{x}') for x in learned},
           'python': sys.version.split()[0], 'torch': torch.__version__, 'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__,
           'swipl': said('swipl', '--version'), 'CPU': cpu, 'cores': os.cpu_count(), 'threads': torch.get_num_threads(),
           'allocator settings': {k: os.environ[k] for k in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF') if k in os.environ}}
    if HAS_GPU:
        out |= {'GPU': torch.cuda.get_device_name(), 'driver': said('nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'), 'at the start, MiB': memory()}
    return out


def cap():
    """Let PyTorch take what the driver has free, less 300 MiB. It limits PyTorch's own store only, so WSL may still page."""
    free, total = torch.cuda.mem_get_info()
    room = free - 300 * MIB
    if room < 1500 * MIB:
        raise SystemExit(f'only {free // MIB} MiB of GPU memory is free: close what uses it first')
    torch.cuda.set_per_process_memory_fraction(room / total)
    return room // MIB


def main():
    if '--prepare' in sys.argv:
        texts = prepare()
        with open(FILE, 'w', encoding='utf-8') as f:
            json.dump(texts, f, ensure_ascii=False, separators=(',', ':'))
            f.write('\n')
        return
    gpu = '--cpu' not in sys.argv
    if gpu and not HAS_GPU:
        raise SystemExit('PyTorch sees no GPU. --cpu times the CPU alone')
    out = {'what': 'a timing experiment on made-up texts: no accuracy, and no general speedup', **receipt(), 'seed for dropout': SEED, 'reference': 'the CPU at full precision, one paragraph at a time, first trial', 'reading': [], 'training': []}
    if gpu:
        out['limit for PyTorch, MiB'] = cap()

    def save():
        with open(sys.argv[1], 'w') as f:
            json.dump(out, f, indent=1)
            f.write('\n')
    *unique, long = use_prepared()
    texts = (unique * MANY)[:MANY]
    out['texts read'], out['words'] = len(texts), sum(len(reader.splitter()(x)) for x in texts)
    out['sentences'] = sum(len(reader.splitter()(x).sents) for x in texts)
    one = [[('ran', [('verb(past)', 1)])]]
    took = []
    for _ in range(8):
        a = time.perf_counter()
        tables(one)
        took.append(time.perf_counter() - a)
    out['one word through Prolog, seconds'] = took[1:]                     # not to be taken off the times below
    save()
    print(json.dumps({k: v for k, v in out.items() if k not in ('BERT', 'learned')}), flush=True)
    net = Reader.load()
    reference = reading(net, texts, 'CPU', None, out['reading'], save)
    if gpu:
        net.bert.to('cuda')
        reading(net, texts, 'GPU', reference, out['reading'], save)
        for optimizer, how in ((False, 'eval mode, no optimizer'), (True, 'training mode, with an AdamW step on all of BERT')):
            for some, name in ((unique, 'paragraphs'), ([long], 'one long text')):
                training(net, some, f'{name}: made-up loss, full precision, {how}', optimizer, out['training'], save)
        import bert
        del net
        bert.model.cache_clear()                                           # the pinned weights again, not those that went through training
        torch.cuda.empty_cache()
        net = Reader.load()
        net.bert.half().to('cuda')
        reading(net, texts, 'GPU, half precision', reference, out['reading'], save)
    out['full precision reads the same everywhere'] = all(r.get('same readings as the reference') for r in out['reading'] if r['status'] == 'ran' and 'half' not in r['device'])
    out['finished'] = True
    save()


if __name__ == '__main__':
    main()

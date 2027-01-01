# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The same readouts with little memory: BERT's saved states stay on disk, and only a few
hundred sentences at a time are in memory, or on the graphics card.

pair_run.fit holds every state of a setting, standardised, for the whole fit. Here each
training step reads the sentences in chunks, adds up the gradients of all chunks, and only
then moves the weights. That is the same step on all sentences at once, apart from rounding,
and not mini-batch training. When the card has no room for a chunk, the chunk is halved and
the step is begun again, so no sentence is counted twice, and the record says when. A card that is
full anywhere else stops the run.

For the real pairs test. The pilot (pair_run.py at its pinned commit) doesn't use it.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import softplus

import pair_plan as P
import pair_run as R

LABELS = ("right", "wrong", "role", "word", "sense")


def whole_number(size):
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"a chunk holds at least one sentence, not {size!r}")
    return size


def finite(what, *tensors):
    if not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError(f"{what} is not finite")


class Lazy:
    """The sentences of one setting and split: their labels in memory, their states where they are."""

    def __init__(self, sents, H, setting, splits, words):
        self.at = np.array([i for i, s in enumerate(sents) if s.setting == setting and s.split in splits])
        self.sents, self.all = [sents[i] for i in self.at], H
        bare = R.Rows(self.sents, np.zeros((len(self.at), 5, 1, 1), np.float32), setting, splits, words)
        self.labels = {k: getattr(bare, k) for k in LABELS}

    def part(self, a, b, device):
        h = torch.from_numpy(np.ascontiguousarray(self.all[self.at[a:b]])).to(device)
        return SimpleNamespace(H=h.permute(2, 0, 1, 3), n=torch.arange(len(h), device=device)[:, None],
                               **{k: v[a:b].to(device) for k, v in self.labels.items()})


class LazyScale(R.Scale):
    """R.Scale's numbers from two passes over the chunks, summed in float64."""

    def __init__(self, rows, size, device="cpu"):
        if {s.split for s in rows.sents} != {"train"}:
            raise ValueError("the scale comes from training families only")
        whole_number(size)
        cut = {"people": lambda h: h[:, :, 1:].flatten(1, 2), "target": lambda h: h[:, :, 0]}
        total, square = {}, {}
        for into, centred in ((total, False), (square, True)):
            for a in range(0, len(rows.at), size):
                h = rows.part(a, a + size, "cpu").H.double()
                for k, f in cut.items():
                    z = f(h) - total[k][0] / total[k][1] if centred else f(h)
                    s, n = into.get(k, (0.0, 0))
                    into[k] = s + (z ** 2 if centred else z).sum(1, keepdim=True), n + z.shape[1]
                R.GUARD()
        self.stats = {}
        for k in cut:
            sd = (square[k][0] / square[k][1]).sqrt().float()
            self.stats[k] = ((total[k][0] / total[k][1]).float().to(device),
                             sd.clamp_min(1e-6 * sd.mean(-1, keepdim=True) + 1e-12).to(device))
            finite("the scale", *self.stats[k])


def over(arm, prm, rows, scale, size, device, grad=False):
    """Each layer's mean loss over all questions; with grad, its gradient is added to prm's."""
    total, n = 0.0, len(rows.at)
    for a in range(0, n, size):
        part = rows.part(a, a + size, device)
        with torch.set_grad_enabled(grad):
            loss = softplus(-R.margins(arm, prm, R.prepare(arm, part, scale), part)).mean(1) * (part.H.shape[1] / n)
        if grad:
            loss.sum().backward()
        total = total + loss.detach()
        R.GUARD()
    return total


def fit(arm, seed, train, select, scale, n_words, *, size=512, device="cpu", lr=P.LR, limit=P.LIMIT, patience=P.PATIENCE):
    """pair_run.fit, chunk by chunk, with the same record and the chunk size that fitted."""
    t0 = time.time()
    if {s.split for s in train.sents} != {"train"} or {s.split for s in select.sents} != {"select"}:
        raise ValueError("a readout is fitted on training families and stopped on selecting ones, on no other")
    _, _, L, width = train.all.shape
    whole_number(size)
    full = []
    prm = {k: w.to(device).requires_grad_() for k, w in R.start(arm, L, width, n_words, seed).items()}
    opt = torch.optim.Adam(list(prm.values()), lr=lr)
    copy = lambda: {k: w.detach().clone() for k, w in prm.items()}  # noqa: E731
    own, one = copy(), copy()
    low, epoch, low_all, epoch_all = torch.full((L,), float("inf")), torch.zeros(L, dtype=torch.long), float("inf"), 0

    def whole(rows, grad, t):
        nonlocal size
        while True:
            try:
                opt.zero_grad()
                return over(arm, prm, rows, scale, size, device, grad).cpu()
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                full.append({"epoch": t, "training": grad, "chunk": size})
                size = size // 2
            torch.cuda.empty_cache()
    for t in range(1, limit + 1):
        finite("a training loss", whole(train, True, t))
        finite("a gradient", *(w.grad for w in prm.values()))
        opt.step()
        loss = whole(select, False, t)
        finite("a selection loss", loss)
        better = (loss < low - P.BETTER) & (t - epoch <= patience)
        low[better], epoch[better] = loss[better], t
        with torch.no_grad():
            for k, w in prm.items():
                own[k][better.to(device)] = w[better.to(device)]
        if float(loss.mean()) < low_all:
            low_all, epoch_all, one = float(loss.mean()), t, copy()
        if (t - epoch >= patience).all():
            break
    home = lambda d: {k: w.cpu() for k, w in d.items()}  # noqa: E731
    return {"epochs": epoch.tolist(), "last_epoch": t, "one_epoch": epoch_all, "settled": (t - epoch >= patience).tolist(),
            "selection_loss": [round(float(q), 5) for q in low], "seconds": round(time.time() - t0, 1), "chunk": size, "full card": full,
            "device": str(device), "type": str(prm[next(iter(prm))].dtype)}, \
        {"own": home(own), "one": home(one)}


def margins(arm, prm, rows, scale, *, size=512, device="cpu"):
    """pair_run.margins of every question, chunk by chunk, back in normal memory."""
    prm = {k: w.to(device) for k, w in prm.items()}
    out = []
    for a in range(0, len(rows.at), whole_number(size)):
        part = rows.part(a, a + size, device)
        with torch.no_grad():
            out.append(R.margins(arm, prm, R.prepare(arm, part, scale), part).cpu())
        R.GUARD()
    return torch.cat(out, 1)

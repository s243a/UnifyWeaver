# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sentences to the grammar kernel's rows, with array steps on any device.

``grammar_chart_encode/3`` does this in Prolog, one sentence at a time. Here
the whole batch is one array of bytes, and splitting it into words, lower-casing
them and looking them up are a fixed number of PyTorch steps, so it runs on the
GPU beside the kernel. The rows are the same (``tests/test_grammar_chart.py``
holds the two against each other).

Only ASCII text is split here. A sentence with any other character goes to the
Prolog encoder, which knows Unicode's letters and spaces.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Sequence, Tuple

import numpy as np

UNKNOWN = 2         # a word that is not in the word table; 1 is past the end
_SPACE, _WORD, _OTHER = 0, 1, 2


def _classes() -> np.ndarray:
    kind = np.full(256, _OTHER, np.uint8)
    kind[[9, 10, 11, 12, 13, 32]] = _SPACE
    for c in range(128):
        if chr(c).isalnum() or chr(c) in "'-":
            kind[c] = _WORD
    return kind


class TextEncoder:
    """``encoder(sentences)`` gives ``[batch, 2 + max_words]`` rows with K = 0."""

    def __init__(self, export: Mapping[str, Any], options: str = "[]", device: str = "cpu") -> None:
        import torch

        self.torch, self.device, self.options = torch, torch.device(device), options
        self.max_words = int(export["max_words"])
        words = [str(w).encode() for w, _ in export["words"]]
        self.numbers = torch.tensor([int(k) for _, k in export["words"]], dtype=torch.int64,
                                    device=self.device)
        self.width = max([len(w) for w in words] + [1])
        blocks = -(-self.width // 7)
        self.kind = torch.as_tensor(_classes(), device=self.device)
        # A word is its bytes, lower-cased, seven to a number, and its length.
        table = np.zeros((len(words), self.width), np.uint8)
        for k, w in enumerate(words):
            table[k, :len(w)] = np.frombuffer(w, np.uint8)
        packed = self._pack(torch.as_tensor(table, device=self.device))
        lengths = torch.tensor([len(w) for w in words], dtype=torch.int64, device=self.device)
        self.keys = torch.cat([packed, lengths[:, None]], 1)
        # Look a word up by one mixed number, then compare all of it. The
        # multipliers are tried until no two words of the table share theirs.
        rng = np.random.default_rng(0)
        while True:
            self.mix = torch.as_tensor(rng.integers(1, 2 ** 62, blocks + 1) | 1, device=self.device)
            mixed, self.order = torch.sort((self.keys * self.mix).sum(1))
            if len(words) < 2 or bool((mixed[1:] != mixed[:-1]).all()):
                self.mixed = mixed
                break

    def _pack(self, chars: Any) -> Any:
        """``[n, width]`` bytes as ``[n, blocks]`` integers of seven bytes."""
        torch = self.torch
        parts = []
        for at in range(0, self.width, 7):
            total = torch.zeros(len(chars), dtype=torch.int64, device=chars.device)
            for j in range(at, min(at + 7, self.width)):
                total = total * 256 + chars[:, j].to(torch.int64)
            parts.append(total)
        return torch.stack(parts, 1)

    def __call__(self, sentences: Sequence[str]) -> Any:
        text = " ".join(sentences)
        if text.isascii():
            return self.rows(*self.load(text, sentences))
        plain = [s if s.isascii() else "" for s in sentences]
        rows = self(plain)
        self._others(sentences, rows)
        return rows

    def load(self, text: str, sentences: Sequence[str]) -> Tuple[Any, Any]:
        """The joined text and where each sentence starts, on the device."""
        torch = self.torch
        data = torch.frombuffer(bytearray(text.encode("ascii") + b" "), dtype=torch.uint8)
        lengths = np.fromiter(map(len, sentences), np.int64, len(sentences))
        starts = np.concatenate([[0], np.cumsum(lengths + 1)])[:-1]
        return data.to(self.device), torch.as_tensor(starts).to(self.device)

    def rows(self, data: Any, starts: Any) -> Any:
        """``data``: ASCII bytes, with a space after each sentence. ``starts``:
        where each sentence begins."""
        torch, n = self.torch, len(starts)
        kind = self.kind[data.to(torch.int64)]
        inside = kind == _WORD
        before = torch.nn.functional.pad(inside[:-1], (1, 0))
        first = (inside & ~before) | (kind == _OTHER)
        at = torch.nonzero(first).squeeze(1)
        sentence = torch.searchsorted(starts, at, right=True) - 1
        # A word ends before the next byte that isn't part of one.
        after = torch.nn.functional.pad(inside[1:], (0, 1))
        last = torch.nonzero((inside & ~after) | (kind == _OTHER)).squeeze(1)
        length = last - at + 1
        # The full stop at the very end of a sentence is not a word.
        final = torch.ones(len(at), dtype=torch.bool, device=data.device)
        if len(at) > 1:
            final[:-1] = sentence[1:] != sentence[:-1]
        keep = ~(final & (data[at] == ord(".")))
        at, sentence, length = at[keep], sentence[keep], length[keep]

        count = torch.bincount(sentence, minlength=n)
        begin = torch.cumsum(count, 0) - count
        place = torch.arange(len(at), device=data.device) - begin[sentence]
        near = place < self.max_words
        out = torch.ones((n, 2 + self.max_words), dtype=torch.int64, device=data.device)
        out[:, 0] = 0
        out[:, 1] = count
        out[sentence[near], 2 + place[near]] = self._numbers(data, at[near], length[near])
        return out

    def _numbers(self, data: Any, at: Any, length: Any) -> Any:
        torch = self.torch
        if len(self.keys) == 0 or len(at) == 0:
            return torch.full((len(at),), UNKNOWN, dtype=torch.int64, device=data.device)
        step = torch.arange(self.width, device=data.device)
        chars = data[(at[:, None] + step).clamp(max=len(data) - 1)]
        upper = (chars >= ord("A")) & (chars <= ord("Z"))
        chars = torch.where(upper, chars + 32, chars) * (step < length[:, None])
        key = torch.cat([self._pack(chars), length[:, None]], 1)
        found = torch.searchsorted(self.mixed, (key * self.mix).sum(1)).clamp(max=len(self.mixed) - 1)
        row = self.order[found]
        same = (self.keys[row] == key).all(1)
        return torch.where(same, self.numbers[row], UNKNOWN)

    def _others(self, sentences: Sequence[str], rows: Any) -> None:
        from .grammar_chart import encode, quoted

        which: List[int] = [k for k, s in enumerate(sentences) if not s.isascii()]
        codes = encode([quoted(sentences[k]) for k in which], self.options)
        rows[self.torch.as_tensor(which, device=rows.device), 1:] = self.torch.as_tensor(
            codes, dtype=self.torch.int64, device=rows.device)

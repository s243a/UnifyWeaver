# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Read parse K of a nested sentence level by level, with a limit on the passes.

    reader = LevelReader()                              # compiles two kernels
    reading = reader.start(rows, passes=2)              # rows as for GrammarChart
    reading.unfinished()                                # which rows need more passes
    reader.go_on(reading, passes=2)                     # from where it stopped

``GrammarChart(options="[nested(true)]")`` follows a parse through every
possible depth in straight-line code. Here the first pass counts the parses of
the whole sentence and opens the outermost level: which pattern, and which
noun phrases stand where. Each further pass opens all the phrases that the one
before it found. An opened phrase gives its own words their places in the tree,
and the phrases of its clause for the next pass.

**A phrase is a row of its own.** Its words, moved to the front, have the same
parses in the same order as they have inside the sentence, so the second kernel
is a chart of the phrase alone and knows nothing of what surrounds it.

**Stopping early loses nothing that was said.** Status and counts come from the
first pass. At any limit they are those of the one-launch kernel, where a count
at or above 2^20 is a lower bound. ``unfinished`` is a third thing beside
them: the parse exists and is known, but some of its phrases are not open yet.
``Reading`` keeps those, each with its words, its kind, which of its parses is
meant and where it goes in the tree, so ``go_on`` needs nothing worked out
again. Never read the missing words of such a row as "not there".

A reading belongs to its rules, word table and limits (``made_from``). Another
reader goes on with it only if all of those are the same.

``Reading`` also keeps which phrase each word belongs to and which phrase each
one stands in. ``grammar_facts.NestedFactReader`` reads who did what from that.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .grammar_chart import GrammarChart, compare, grammar_id, show
from .ptx_rows import ROW_OK, Refused

TAG_BASE = 4096
KIND_BASE = 32


@dataclass
class Phrases:
    """Phrases that are known but not open, one per element."""

    row: Any            # which row of the reading
    start: Any          # first word
    length: Any         # number of words
    kind: Any           # which phrases of the grammar are counted, from 1
    k: Any              # which of the phrase's parses is meant
    place: Any          # where its places in the tree start

    def __len__(self) -> int:
        return len(self.row)

    def and_then(self, more: "Phrases") -> "Phrases":
        import torch

        return Phrases(*(torch.cat([getattr(self, f.name), getattr(more, f.name)]) for f in fields(self)))


@dataclass
class Reading:
    """``answers`` has the columns of the one-launch kernel, ``names``. In a
    row that is finished they are the same numbers."""

    rows: Any           # the kernel's input rows
    answers: Any
    names: List[str]
    phrases: Phrases    # what is still to open
    passes: int         # how many were used
    made_from: str      # the hash of the rules, word table and limits
    opened: Phrases     # every phrase that was opened, outer ones first
    parent: Any         # the phrase that each of those stands in: its number in ``opened``, or -1
    phrase_of: Any      # [row, word]  the innermost opened phrase around the word, or -1

    def unfinished(self) -> Any:
        """One bool per row."""
        import torch

        out = torch.zeros(len(self.rows), dtype=torch.bool, device=self.rows.device)
        out[self.phrases.row] = True
        return out

    @property
    def finished(self) -> bool:
        return not len(self.phrases)


class LevelReader:
    """``options`` name a grammar with nested phrases. ``run`` turns a chart
    into the function that runs its kernel on a tensor of rows and gives
    ``(outputs, bad, status)``: by default the PyTorch op on a GPU, and the
    simulator on a CPU."""

    def __init__(self, options: str = "[nested(true)]", device: str = "cpu", rules: Optional[str] = None,
                 run: Optional[Callable[[GrammarChart], Callable[..., Any]]] = None,
                 exports: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]] = None) -> None:
        import torch

        self.torch, self.device = torch, torch.device(device)
        self.options, self.rules = options, rules
        if exports is None:
            self.sentence, self.phrase = (GrammarChart(options=_with(options, f"one_level({what})"), rules=rules)
                                          for what in ("sentence", "phrase"))
        else:
            self.sentence, self.phrase = (GrammarChart(e) for e in exports)
        a, b = self.sentence.export, self.phrase.export
        same = ("words", "max_words", "max_rank", "ids")
        if (a.get("one_level", {}).get("what"), b.get("one_level", {}).get("what")) != ("sentence", "phrase") \
                or grammar_id(a) != grammar_id(b) or any(a[n] != b[n] for n in same) \
                or any(a["one_level"][n] != b["one_level"][n] for n in ("kinds", "nested_place", "made_from")):
            raise Refused("domain_error(two_kernels_of_one_grammar, exports)")
        self.grammar = a.get("grammar")
        self.max_words = self.sentence.max_words
        self.nested_place = int(a["one_level"]["nested_place"])
        self.made_from = str(a["one_level"]["made_from"])
        self._kinds = len(a["one_level"]["kinds"])
        self.names = [n for n in self.sentence.names if not n.startswith("inner_")]
        run = run or (lambda chart: chart.op if self.device.type == "cuda" else self._simulated(chart))
        self._sentence_op, self._phrase_op = run(self.sentence), run(self.phrase)

    def _simulated(self, chart: GrammarChart) -> Callable[..., Any]:
        def run(rows: Any) -> Any:
            return tuple(self.torch.as_tensor(t).to(rows.device) for t in chart.run_cpu(rows.cpu().numpy()))

        return run

    def start(self, rows: Any, passes: Optional[int] = None) -> Reading:
        """The first pass and up to ``passes - 1`` more, or as many as it
        takes. ``rows`` are ``[K, length, word 1 .. word n]``. A row whose K
        is not a parse has pattern 0 and nothing to open."""
        if passes is not None and passes < 1:
            raise ValueError("the first pass is needed for the counts")
        torch = self.torch
        rows = torch.as_tensor(rows)
        if rows.dtype not in (torch.int32, torch.int64) or rows.dim() != 2 or rows.shape[1] != 2 + self.max_words:
            raise TypeError(f"rows must be whole numbers, [batch, {2 + self.max_words}]")
        rows = rows.to(self.device, torch.int64, copy=True)         # the caller may change theirs
        reading = self._begin(rows, self._launch(self._sentence_op, self.sentence, rows))
        return self.go_on(reading, None if passes is None else passes - 1)

    def every_parse(self, rows: Any, passes: Optional[int] = None) -> Tuple[Any, Reading, Any]:
        """``(first, reading, sentence)`` for sentences given as rows with
        K = 0. ``first`` has one row of numbers per sentence, of which the
        counts are for use: its words are not read. ``reading`` has one row
        per parse, by sentence and then by K, and ``sentence`` says whose. A
        sentence without a parse has none. Every parse or an error, as
        ``GrammarChart.enumerate`` says."""
        torch = self.torch
        if passes is not None and passes < 1:
            raise ValueError("the first pass is needed for the counts")
        rows = torch.as_tensor(rows).to(self.device, torch.int64, copy=True)
        rows[:, 0] = 0
        first, sentence, k, more = self.sentence.enumerate(
            rows, lambda x: tuple(self._sentence_op(x)))
        has = torch.nonzero(first[:, self.names.index("trees")] > 0).squeeze(1)
        sentence, k = torch.cat([has, sentence]), torch.cat([torch.zeros_like(has), k])
        order = torch.argsort(sentence * self.sentence.max_rank + k)
        sentence, out = sentence[order], torch.cat([first[has], more])[order]
        wanted = rows[sentence]
        wanted[:, 0] = k[order]
        reading = self._begin(wanted, self._whole(out))
        return (self._whole(first)[:, :len(self.names)],
                self.go_on(reading, None if passes is None else passes - 1), sentence)

    def _begin(self, rows: Any, out: Any) -> Reading:
        """A reading whose first pass gave ``out``."""
        torch = self.torch
        each = torch.arange(len(rows), device=self.device)
        waiting = self._found(self.sentence, out, each, torch.zeros_like(each))
        none = torch.zeros(0, dtype=torch.int64, device=self.device)
        reading = Reading(rows, out[:, :len(self.names)].clone(), list(self.names), waiting, 1, self.made_from,
                          Phrases(*[none] * 6), none, torch.full_like(rows[:, 2:], -1))
        self._check(reading, waiting)
        return reading

    def go_on(self, reading: Reading, passes: Optional[int] = None) -> Reading:
        """Up to ``passes`` more passes, in place. Each opens every phrase
        that is waiting, and has to wait for the host: to look at the checks
        and to learn how many phrases come next."""
        torch = self.torch
        if passes is not None and passes < 0:
            raise ValueError("the number of passes can't be negative")
        if reading.made_from != self.made_from or reading.names != self.names:
            raise Refused("domain_error(reading_of_this_grammar, reading)")
        self._check(reading, reading.phrases)
        at = torch.arange(self.max_words, device=self.device)
        first_tag = self.names.index("tag_0")
        done = 0
        while len(reading.phrases) and (passes is None or done < passes):
            p = reading.phrases
            inside = at < p.length[:, None]
            source = (p.start[:, None] + at).clamp(max=self.max_words - 1)
            words = torch.where(inside, reading.rows[p.row, 2:].gather(1, source), 1)
            out = self._launch(self._phrase_op, self.phrase, torch.cat(
                [p.k[:, None], p.length[:, None], words, p.kind[:, None]], 1))
            tag = self.phrase.names.index("tag_0")
            tags = out[:, tag:tag + self.max_words]
            each = torch.arange(len(p), device=self.device)
            found = self._found(self.phrase, out, each, p.start)
            parent, found.row = found.row, p.row[found.row]
            wrong = (out[:, self.phrase.names.index("trees")] <= p.k).any() | ((tags != 0) & ~inside).any() \
                | (found.start + found.length > (p.start + p.length)[parent]).any() \
                | (found.length >= p.length[parent]).any()
            if bool(wrong):
                raise ValueError("a phrase doesn't fit what the level above it said")
            self._check(reading, found)
            i, j = torch.nonzero(tags, as_tuple=True)
            reading.answers[p.row[i], first_tag + p.start[i] + j] = \
                tags[i, j] + TAG_BASE * (p.place[i] - self.nested_place)
            i, j = torch.nonzero(inside, as_tuple=True)
            reading.parent = torch.cat([reading.parent, reading.phrase_of[p.row, p.start]])
            reading.phrase_of[p.row[i], p.start[i] + j] = len(reading.opened) + i
            reading.opened = reading.opened.and_then(p)
            reading.phrases = found
            reading.passes += 1
            done += 1
        return reading

    def show(self, inputs: Sequence[str], reading: Reading) -> List[str]:
        """The results as text, as ``GrammarChart.show`` gives them. The rows
        of ``reading`` are the parses K = 0, 1, ... of each input in turn.
        Raises if one isn't read to the end."""
        return show(inputs, self._by_sentence(inputs, reading), self.options, self.rules, self.sentence.export)

    def compare(self, inputs: Sequence[str], reading: Reading) -> Dict[str, Any]:
        """Hold a finished reading against ``parse_sentence/3``."""
        return compare(inputs, self._by_sentence(inputs, reading), self.options, self.rules, self.sentence.export)

    def _by_sentence(self, inputs: Sequence[str], reading: Reading) -> List[List[List[int]]]:
        if not reading.finished:
            raise ValueError(f"{int(reading.unfinished().sum())} parses are not read to the end: go_on first")
        if reading.made_from != self.made_from:
            raise Refused("domain_error(reading_of_this_grammar, reading)")
        answers: List[List[List[int]]] = []
        for k, answer in zip(reading.rows[:, 0].tolist(), reading.answers.tolist()):
            if k == 0:
                answers.append([])
            if not answers or k != len(answers[-1]):
                raise ValueError("the rows must be the parses 0, 1, ... of each input in turn")
            answers[-1].append(answer)
        if len(answers) != len(inputs):
            raise ValueError(f"{len(inputs)} inputs, and rows for {len(answers)}")
        return answers

    def _launch(self, op: Callable[..., Any], chart: GrammarChart, rows: Any) -> Any:
        out, bad, status = op(rows)
        if bool(((bad != 0) | (status != ROW_OK)).any()):
            chart._all_ok(bad.cpu().numpy(), status.cpu().numpy())
        return self._whole(out)

    def _whole(self, out: Any) -> Any:
        if out.is_floating_point() and not bool((out == out.round()).all() & out.isfinite().all()):
            raise ValueError("the kernel gave a number that isn't whole")
        return out.to(self.torch.int64)

    def _found(self, chart: GrammarChart, out: Any, row: Any, start: Any) -> Phrases:
        what, place, k = (out[:, chart.names.index(n):][:, :self.max_words]
                          for n in ("inner_0", "inner_place_0", "inner_k_0"))
        # A phrase without words, at the end of the row, has nothing to read.
        i, j = self.torch.nonzero(what % KIND_BASE, as_tuple=True)
        return Phrases(row=row[i], start=start[i] + j, length=what[i, j] % KIND_BASE,
                       kind=what[i, j] // KIND_BASE, k=k[i, j], place=place[i, j])

    def _check(self, reading: Reading, p: Phrases) -> None:
        """Every phrase lies in its sentence, is of a known kind, has a parse
        number that can be asked for, covers words that nobody has read, and
        shares none with another."""
        torch = self.torch
        if not len(p):
            return
        n = len(reading.rows)
        fine = bool(((p.row >= 0) & (p.row < n)).all())
        if fine:
            end = p.start + p.length
            order = torch.argsort(p.row * self.max_words + p.start)
            row, start, stop = p.row[order], p.start[order], end[order]
            at = torch.arange(self.max_words, device=self.device)
            tags = reading.answers[:, self.names.index("tag_0"):][:, :self.max_words]
            inside = (at >= p.start[:, None]) & (at < end[:, None])
            fine = bool(((p.start >= 0) & (p.length > 0) & (end <= reading.rows[p.row, 1])
                         & (p.kind >= 1) & (p.kind <= self._kinds) & (p.k >= 0) & (p.k < self.sentence.max_rank)
                         & (p.place >= 0) & (p.place <= self.nested_place)
                         & ~(inside & (tags[p.row] != 0)).any(1)).all()
                        & ((row[1:] != row[:-1]) | (stop[:-1] <= start[1:])).all())
        if not fine:
            raise ValueError("the phrases to open don't fit the reading")


def _with(options: str, more: str) -> str:
    inside = options.strip()[1:-1].strip()
    return f"[{inside + ', ' if inside else ''}{more}]"

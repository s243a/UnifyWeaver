# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Who did what, read from the grammar kernel's numbers with array steps.

``parse_sentence/3`` gives a Prolog tree and its facts for each parse. The
kernel's answer for parse K holds the same tree as numbers: the sentence
pattern, and for each word its place in the tree and its row of the word table.
``FactReader`` turns a batch of those into columns, on the device where they
are. It builds no tree and runs no Prolog. The lookup tables come from
``src/unifyweaver/grammar/grammar_facts.pl``, which reads them off the rules
and checks them on every shape of tree that the rules can build.

**One row is one parse.** A sentence with two parses has two rows, and nothing
here adds them up: an agent of one parse never meets the theme of another. Two
more things stay with each row, because the facts alone don't say them:

* ``status``: only ``complete`` means that these are all the parses and that no
  left-out construction fits. The rows of an ``unsupported`` sentence are no
  evidence that something was not said. ``complete`` holds for the grammar of
  the kernel: ``reader.grammar`` is None for the full one, and otherwise says
  what was left out. A search must not take one for the other.
* ``trees``: how many parses the sentence has. They are alternatives.

A sentence without a parse has no row here; its status is in the kernel's own
answer.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .grammar_chart import _reading, grammar_id
from .ptx_rows import Refused

TAG_BASE = 4096
KINDS = ("none", "determiner", "adjective", "noun", "verb")
DETERMINER, ADJECTIVE, NOUN, VERB = 1, 2, 3, 4


@dataclass
class Facts:
    """Columns, one row per parse. 0 means "none" in every column but the
    word positions, which count from 0 and are -1 where there is nothing.

    ``x`` runs over the entities (x1 is column 0), ``e`` over the events and
    ``i`` over the words of the sentence. Dictionary forms, words, determiner
    tags, modes and roles are numbers, named by the reader's lists."""

    sentence: Any           # [n]     row of the batch
    k: Any                  # [n]     parse number, as the kernel counts them
    status: Any             # [n]     the sentence's status code
    trees: Any              # [n]     how many parses the sentence has
    entity: Any             # [n, x]  dictionary form of the noun
    entity_start: Any       # [n, x]  first word of the noun phrase
    entity_head: Any        # [n, x]  its noun, also its last word
    det_word: Any           # [n, x]  word number of the determiner
    det_tag: Any            # [n, x]
    event: Any              # [n, e]  dictionary form of the verb
    event_at: Any           # [n, e]
    event_mode: Any         # [n, e]  asserted or intended
    purpose: Any            # [n, e]  which event (from 1) this one is done for
    role: Any               # [n, e, role]  which entity (from 1) fills it
    word: Any               # [n, i]  word number, for the words of a unit
    word_kind: Any          # [n, i]  index into KINDS
    word_lemma: Any         # [n, i]  dictionary form
    word_owner: Any         # [n, i]  entity from 1; events follow the entities

    def __len__(self) -> int:
        return len(self.sentence)

    def role_entity(self, role: int) -> Any:
        """``[n, e]``: the dictionary form of whoever fills ``role`` in each
        event of the same parse."""
        filled = self.role[:, :, role].long()
        found = self.entity.gather(1, (filled - 1).clamp(min=0))
        return found * (filled > 0)


class FactReader:
    """``reader(rows, numbers)`` for one row per parse, or
    ``reader.every_parse(chart, rows)`` for a batch of sentences.

    It reads with the grammar of ``export``. ``options``, ``rules`` or
    ``tables`` of another grammar are refused."""

    def __init__(self, export: Dict[str, Any], options: Optional[str] = None, device: str = "cpu",
                 rules: Optional[str] = None, tables: Optional[Dict[str, Any]] = None) -> None:
        import torch

        self.torch, self.device = torch, torch.device(device)
        self.names = list(export["output_names"])
        if "pattern" not in self.names:
            raise ValueError("a kernel that only counts says nothing about who did what")
        self.max_words = int(export["max_words"])
        self.words: List[str] = [""] * (int(export["ids"]) + 1)
        for word, number in export["words"]:
            self.words[int(number)] = str(word)
        t = tables or _reading("facts_tables", export, options, rules)
        if grammar_id(t) != grammar_id(export):
            raise Refused("domain_error(grammar_of_the_kernel, tables)")
        self.grammar: Optional[Mapping[str, Any]] = export.get("grammar")
        patterns, rows = t["patterns"], t["rows"]

        def numbered(names: Any) -> Tuple[List[str], Dict[Any, int]]:
            some = [""] + sorted({n for n in names if n is not None})
            return some, {None: 0, **{n: i for i, n in enumerate(some) if i}}

        self.lemmas, self._lemma_number = numbered(r[1] for r in rows)
        self.tags, tag = numbered(r[2] for r in rows)
        self.modes, mode = numbered(m for p in patterns for m in p["events"])
        self.roles, _ = numbered(r[1] for p in patterns for r in p["roles"])
        self.roles = self.roles[1:]
        owners = {o for p in patterns for _, o in p["places"] if o}
        self.entities = max([int(o[1:]) for o in owners if o[0] == "x"] + [0])
        self.events = max([len(p["events"]) for p in patterns] + [0])
        owner = {None: 0, **{f"x{i}": i for i in range(1, self.entities + 1)},
                 **{f"e{i}": self.entities + i for i in range(1, self.events + 1)}}
        self.places = max(len(p["places"]) for p in patterns) + 1
        count = len(patterns) + 1                       # pattern 0: no such parse
        kinds = np.zeros((count, self.places), np.int64)
        owned = np.zeros((count, self.places), np.int64)
        modes = np.zeros((count, self.events), np.int64)
        purposes = np.zeros((count, self.events), np.int64)
        roles = np.zeros((count, self.events, len(self.roles)), np.int64)
        for c, p in enumerate(patterns, 1):
            for at, (kind, who) in enumerate(p["places"], 1):
                kinds[c, at] = KINDS.index(kind or "none")
                owned[c, at] = owner[who]
            for e, m in enumerate(p["events"]):
                modes[c, e] = mode[m]
            for e, r, x in p["roles"]:
                roles[c, int(e[1:]) - 1, self.roles.index(r)] = int(x[1:])
            for e, goal in p["purposes"]:
                purposes[c, int(goal[1:]) - 1] = int(e[1:])

        def on(a: Any) -> Any:
            return torch.as_tensor(np.asarray(a, np.int64), device=self.device)

        self._kinds, self._owners = on(kinds.reshape(-1)), on(owned.reshape(-1))
        self._modes, self._purposes, self._roles = on(modes), on(purposes), on(roles)
        self._lemma = on([0] + [self._lemma_number[r[1]] for r in rows])     # rows count from 1
        self._tag = on([0] + [tag[r[2]] for r in rows])
        self._at = torch.arange(self.max_words, device=self.device)

    def lemma(self, name: str) -> int:
        """The number of a dictionary form; -1, which matches nothing, for one
        that the word table doesn't have."""
        return -1 if name is None else self._lemma_number.get(name, -1)

    def __call__(self, rows: Any, numbers: Any, sentence: Any = None, k: Any = None) -> Facts:
        """``rows``: the kernel's input, one per parse. ``numbers``: its
        answers. No step waits for the host."""
        torch, n = self.torch, len(rows)
        rows, numbers = rows.long(), numbers.long()
        at = self.names.index
        pattern = numbers[:, at("pattern")]
        tags = numbers[:, at("tag_0"):at("tag_0") + self.max_words]
        place, row = tags // TAG_BASE, tags % TAG_BASE
        index = pattern[:, None] * self.places + place
        kind, owner = self._kinds[index], self._owners[index]
        lemma, used = self._lemma[row], kind > DETERMINER
        words = rows[:, 2:]
        here = self._at.expand(n, -1)
        width = 1 + self.entities + self.events         # column 0 takes what has no owner

        def gather(which: Any, values: Any, empty: int = 0) -> Any:
            out = torch.full((n, width), empty, dtype=torch.int64, device=rows.device)
            return out.scatter_(1, owner * which, values)[:, 1:]

        main, det = kind >= NOUN, kind == DETERMINER
        lemmas, heads = gather(main, lemma), gather(main, here, -1)
        start = torch.full((n, width), self.max_words, dtype=torch.int64, device=rows.device)
        start = start.scatter_reduce_(1, owner, here, "amin")[:, 1:1 + self.entities]
        x = self.entities

        def small(t: Any) -> Any:                       # each of these is below 2^15
            return t.to(torch.int16)

        return Facts(
            sentence=torch.arange(n, device=rows.device) if sentence is None else sentence,
            k=(rows[:, 0] if k is None else k).to(torch.int32),
            status=small(numbers[:, at("status")]), trees=numbers[:, at("trees")].to(torch.int32),
            entity=small(lemmas[:, :x]), entity_head=small(heads[:, :x]),
            entity_start=small(torch.where(lemmas[:, :x] > 0, start, -1)),
            det_word=small(gather(det, words)[:, :x]),
            det_tag=small(gather(det, self._tag[row])[:, :x]),
            event=small(lemmas[:, x:]), event_at=small(heads[:, x:]),
            event_mode=small(self._modes[pattern]), purpose=small(self._purposes[pattern]),
            role=small(self._roles[pattern]), word=small(words * used), word_kind=small(kind),
            word_lemma=small(lemma * used), word_owner=small(owner))

    def every_parse(self, chart: Any, rows: Any,
                    op: Optional[Callable[..., Any]] = None) -> Tuple[Any, Facts]:
        """``(answers, facts)`` for sentences given as rows with K = 0:
        ``answers`` has one row of the kernel's numbers per sentence, and
        ``facts`` one row per parse, by sentence and then by K. Every parse or
        an error, as ``GrammarChart.enumerate`` says; like it, this waits for
        the host to know how many there are."""
        if grammar_id(chart.export) != grammar_id({"grammar": self.grammar}):
            raise Refused("domain_error(grammar_of_the_reader, chart)")
        torch = self.torch
        first, sentence, k, more = chart.enumerate(rows, op)
        has = torch.nonzero(first[:, self.names.index("trees")] > 0).squeeze(1)
        sentence = torch.cat([has, sentence])
        k = torch.cat([torch.zeros_like(has), k])
        numbers = torch.cat([first[has], more])
        order = torch.argsort(sentence * chart.max_rank + k)
        sentence, k = sentence[order], k[order]
        return first, self(rows[sentence], numbers[order], sentence, k)

    def terms(self, facts: Facts) -> List[List[List[Any]]]:
        """Each parse's facts as ``bounded_grammar.pl`` writes them, with the
        parse name left out: ``["role", "e1", "agent", "x1"]``. For people and
        tests; it runs on the host. A verb that belongs to an entity, or
        another word that belongs to an event, raises ``ValueError``."""
        f = {c.name: getattr(facts, c.name).tolist() for c in fields(facts)}
        return [self._terms_of({c: v[j] for c, v in f.items()}) for j in range(len(facts))]

    def _terms_of(self, f: Dict[str, Any]) -> List[List[Any]]:
        out: List[List[Any]] = []
        for x, lemma in enumerate(f["entity"]):
            if not lemma:
                continue
            head = f["entity_head"][x]
            out.append(["entity", f"x{x + 1}", self.lemmas[lemma]])
            out.append(["np", f"x{x + 1}", f["entity_start"][x], head + 1, head,
                        self.words[f["det_word"][x]] or "none",
                        self.tags[f["det_tag"][x]] or "unexpressed"])
        for e, lemma in enumerate(f["event"]):
            if f["event_mode"][e]:
                out.append(["event", f"e{e + 1}", self.lemmas[lemma], self.modes[f["event_mode"][e]]])
            for r, x in enumerate(f["role"][e]):
                if x:
                    out.append(["role", f"e{e + 1}", self.roles[r], f"x{x}"])
            if f["purpose"][e]:
                out.append(["purpose", f"e{f['purpose'][e]}", f"e{e + 1}"])
        units = 0
        for i, kind in enumerate(f["word_kind"]):
            if kind in (ADJECTIVE, NOUN, VERB):
                units += 1
                o = f["word_owner"][i]
                if (kind == VERB) != (o > self.entities):
                    raise ValueError(f"word {i} is a {KINDS[kind]} of the wrong thing")
                who = f"x{o}" if o <= self.entities else f"e{o - self.entities}"
                out.append(["unit", f"u{units}", who, i, i + 1, "token", self.words[f["word"][i]]])
                if kind == ADJECTIVE:
                    out.append(["modifier", who, self.lemmas[f["word_lemma"][i]], i, i + 1])
        return out


def facts_of(inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
             options: Optional[str] = None, rules: Optional[str] = None,
             export: Optional[Mapping[str, Any]] = None) -> List[List[List[List[Any]]]]:
    """G1's facts for each parse of each input, in the order of K and in the
    form of ``FactReader.terms``. Raises if they aren't, all together, what
    ``parse_sentence/3`` gives. ``export`` as in ``grammar_chart.compare``."""
    return _reading("facts", export, options, rules, inputs=list(inputs),
                    rows=[a or [] for a in answers])["facts"]

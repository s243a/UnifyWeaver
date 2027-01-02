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

``NestedFactReader`` does the same for ``nested(true)``, from a finished
reading of ``grammar_levels.LevelReader``.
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
        self._look_up(t)
        self._at = torch.arange(self.max_words, device=self.device)

    def _on(self, a: Any) -> Any:
        return self.torch.as_tensor(np.asarray(a, np.int64), device=self.device)

    def _names(self, forms: Sequence[Mapping[str, Any]], rows: Sequence[Sequence[Any]]) -> Dict[Any, int]:
        """Number the dictionary forms, tags, modes and roles. Returns the
        numbers of the modes."""
        def numbered(names: Any) -> Tuple[List[str], Dict[Any, int]]:
            some = [""] + sorted({n for n in names if n is not None})
            return some, {None: 0, **{n: i for i, n in enumerate(some) if i}}

        self.lemmas, self._lemma_number = numbered(r[1] for r in rows)
        self.tags, tag = numbered(r[2] for r in rows)
        self.modes, mode = numbered(m for p in forms for m in p["events"])
        self.roles = numbered(r[1] for p in forms for r in p["roles"])[0][1:]
        self._lemma = self._on([0] + [self._lemma_number[r[1]] for r in rows])      # rows count from 1
        self._tag = self._on([0] + [tag[r[2]] for r in rows])
        return mode

    def _look_up(self, t: Mapping[str, Any]) -> None:
        if "phrases" in t:
            raise Refused("domain_error(grammar_without_nested_phrases, tables)")
        patterns = t["patterns"]
        mode = self._names(patterns, t["rows"])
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

        self._kinds, self._owners = self._on(kinds.reshape(-1)), self._on(owned.reshape(-1))
        self._modes, self._purposes, self._roles = self._on(modes), self._on(purposes), self._on(roles)

    def lemma(self, name: str) -> int:
        """The number of a dictionary form; -1, which matches nothing, for one
        that the word table doesn't have."""
        return -1 if name is None else self._lemma_number.get(name, -1)

    def asserted(self, facts: Facts) -> Any:
        """``[n, e]``: the events that the sentence reports as having happened.
        Not one that was only intended, nor one that a relative clause uses to
        say who is meant, nor an empty column. Whether the parses are all there
        are is another question: see ``status`` and ``trees``."""
        mode = self.modes.index("asserted") if "asserted" in self.modes else -1
        return facts.event_mode == mode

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


@dataclass
class NestedFacts(Facts):
    """The columns of ``Facts`` and one more. An event of mode ``described``
    comes from a relative clause: it says which entity is meant, and the
    sentence doesn't assert it. ``describes`` says which entity that is.
    Entities are numbered by where they start, the sentence's own events come
    first, and those of the clauses follow by the position of their verbs."""

    describes: Any          # [n, e]  which entity (from 1) the event tells apart


class NestedFactReader(FactReader):
    """Who did what in sentences inside sentences.

        levels = LevelReader()
        reader = NestedFactReader(levels)
        first, facts = reader.every_parse(rows)         # rows with K = 0
        facts = reader(reading)                         # or from a finished reading

    A tree of nested phrases has no end of places, so the tables describe one
    level: what its own words are, and how its events reach its own entity and
    those of the phrases right inside it. The reading lists the phrases, and so
    which stands in which. The levels are joined by lookups, all at once and
    not one after the other.

    A reading that isn't finished is refused. An entity that nobody has read
    yet would look like a role that nobody fills. So is one whose phrases don't
    lie inside each other, or don't have the words that the tables expect.

    ``tables`` of your own have to be from the same rules, words and limits.
    That is all their hash says: nobody checks that you left the entries as
    they were."""

    def __init__(self, levels: Any, tables: Optional[Dict[str, Any]] = None) -> None:
        self.levels = levels
        export = dict(levels.sentence.export, output_names=levels.names)
        super().__init__(export, levels.options, str(levels.device), levels.rules, tables)

    def _look_up(self, t: Mapping[str, Any]) -> None:
        if t.get("made_from") != self.levels.made_from:
            raise Refused("domain_error(grammar_and_words_of_the_kernels, tables)")
        patterns, forms = t["patterns"], t["phrases"]["forms"]
        every = [*patterns, *forms]                     # form 0: no such parse
        mode = self._names(every, t["rows"])
        slots = max(f["slots"] for f in every)
        own = max(len(f["events"]) for f in every)      # events of one level
        places = [p["places"] for p in patterns] + [t["phrases"]["places"]]
        self.places = max(map(len, places)) + 1
        self._phrase_row = len(places)                  # the last row is for phrases
        kinds = np.zeros((len(places) + 1, self.places), np.int64)
        owned = np.zeros_like(kinds)                    # 1 the level's entity, 2 .. its events
        for c, some in enumerate(places, 1):
            for at, (kind, who) in enumerate(some, 1):
                kinds[c, at] = KINDS.index(kind or "none")
                owned[c, at] = 0 if who is None else 1 if who == "x" else 1 + int(who[1:])
        count = len(every) + 1
        modes, purposes = np.zeros((count, own + 1), np.int64), np.zeros((count, own + 1), np.int64)
        roles = np.zeros((count, own + 1, len(self.roles)), np.int64)
        described = np.zeros((count, own + 1), np.int64)
        form_at = np.zeros(self.places, np.int64)
        for c, f in enumerate(every, 1):
            for e, m in enumerate(f["events"], 1):
                modes[c, e] = mode[m]
            for e, r, who in f["roles"]:                # 1 the level's entity, 2 .. those inside it
                roles[c, int(e[1:]), self.roles.index(r)] = 1 if who == "x" else 1 + int(who[1:])
            for e, goal in f["purposes"]:
                purposes[c, int(goal[1:])] = int(e[1:])
            if f["describes"]:
                described[c, int(f["describes"][1:])] = 1
            if c > len(patterns):
                form_at[f["anchor"]] = c
        self._kinds, self._owners = self._on(kinds.reshape(-1)), self._on(owned.reshape(-1))
        self._modes, self._purposes, self._roles = self._on(modes), self._on(purposes), self._on(roles)
        self._described, self._form_at = self._on(described), self._on(form_at)
        self._slots = self._on([0] + [f["slots"] for f in every])
        self._events_of = self._on([0] + [len(f["events"]) for f in every])
        self._own, self._most_slots = own, slots
        self.entities = _most(patterns, forms, self.max_words, lambda f: "anchor" in f)
        self.events = _most(patterns, forms, self.max_words, lambda f: len(f["events"]))

    def __call__(self, reading: Any, sentence: Any = None) -> NestedFacts:      # type: ignore[override]
        """One row per row of ``reading``. It waits for the host once more than
        the reading did, to look at its checks."""
        torch = self.torch
        if reading.made_from != self.levels.made_from or reading.names != self.names:
            raise Refused("domain_error(reading_of_this_grammar, reading)")
        if not reading.finished:
            raise ValueError(f"{int(reading.unfinished().sum())} parses are not read to the end: go_on first")
        n, p, answers = len(reading.rows), reading.opened, reading.answers
        at = self.names.index
        each = torch.arange(n, device=self.device)
        pattern = answers[:, at("pattern")]
        tags = answers[:, at("tag_0"):at("tag_0") + self.max_words]
        words, row = reading.rows[:, 2:], tags % TAG_BASE

        # A level is a sentence (its row) or an opened phrase (n and up).
        many = n + len(p)
        parent, phrase_of = self._around(reading)
        level = torch.where(phrase_of < 0, each[:, None], n + phrase_of)
        inside = phrase_of >= 0
        whose = torch.cat([each, p.row])                # the row of a level
        from_place = torch.cat([torch.zeros_like(each), p.place])
        place = torch.where(tags > 0, tags // TAG_BASE - from_place[level], 0)
        fits = (place >= 0) & (place < self.places) & ((place > 0) == (tags > 0))
        index = torch.where(inside, self._phrase_row, pattern[:, None]) * self.places + torch.where(fits, place, 0)
        kind, owner = self._kinds[index], self._owners[index]
        wrong = [(~fits | ((tags > 0) & (kind == 0))).any()]

        def per_level(which: Any, values: Any, empty: int = 0) -> Any:
            return torch.full((many + 1,), empty, dtype=torch.int64, device=self.device).scatter_(
                0, torch.where(which, level, many).reshape(-1), values.reshape(-1))[:-1]

        # Entities, numbered in each row by where they start.
        here, mine = self._at.expand(n, -1), owner == 1
        lemma = self._lemma[row]
        noun, det, verb = kind == NOUN, kind == DETERMINER, kind == VERB
        head = per_level(noun, here, -1)
        heads = torch.zeros(many, dtype=torch.int64, device=self.device).scatter_add_(
            0, level.reshape(-1), noun.reshape(-1).to(torch.int64))
        wrong.append((heads != (torch.arange(many, device=self.device) >= n)).any())    # one to a phrase
        start = torch.full((many + 1,), self.max_words, dtype=torch.int64, device=self.device).scatter_reduce_(
            0, torch.where(mine, level, many).reshape(-1), here.reshape(-1), "amin")[:-1]
        has = torch.nonzero(head >= 0).squeeze(1)
        first = torch.zeros((n, self.max_words + 1), dtype=torch.int64, device=self.device)
        first[whose[has], start[has]] = 1
        entity = torch.zeros(many, dtype=torch.int64, device=self.device)
        entity[has] = first.cumsum(1)[whose[has], start[has]]
        wrong.append(entity.max() > self.entities if many else torch.tensor(False, device=self.device))

        # Events: the sentence's own, then those of the clauses.
        r, i = torch.nonzero(verb, as_tuple=True)
        lv, own = level[r, i], owner[r, i] - 1
        event = torch.where(inside[r, i], self._events_of[pattern][r] + (verb & inside).cumsum(1)[r, i], own)
        # A phrase is known by its first verb, whatever the later ones are.
        verb_at = torch.full((many,), self.max_words, dtype=torch.int64, device=self.device).scatter_reduce_(
            0, lv, i, "amin")[n:]
        some = verb_at < self.max_words
        anchor = torch.where(some, place[p.row, torch.where(some, verb_at, 0)], 0)
        form = torch.cat([pattern, self._form_at[anchor]])
        event_of = torch.zeros((many, self._own + 1), dtype=torch.int64, device=self.device)
        event_of[lv, own] = event
        wrong.append(((event_of > 0).sum(1) != self._events_of[form]).any())
        wrong.append((event > self.events).any())

        # What x, s1, s2, ... of a level stand for: the phrases right inside
        # it, from left to right.
        around = torch.where(parent < 0, p.row, n + parent)
        order = torch.argsort(around * self.max_words + p.start)
        sorted_around = around[order]
        slot = torch.arange(len(p), device=self.device) - torch.searchsorted(sorted_around, sorted_around)
        wrong.append((torch.zeros(many, dtype=torch.int64, device=self.device).scatter_add_(
            0, around, torch.ones_like(around)) != self._slots[form]).any())
        if bool(torch.stack([w.reshape(()) for w in wrong]).any()):
            raise ValueError("the tables don't fit what the kernels read")
        who = torch.zeros((many, 2 + self._most_slots), dtype=torch.int64, device=self.device)
        who[:, 1] = entity
        who[sorted_around, 2 + slot] = entity[n + order]

        def small(t: Any) -> Any:                       # each of these is below 2^15
            return t.to(torch.int16)

        def of_entities(levels: Any, values: Any, empty: int = 0) -> Any:
            out = torch.full((n, self.entities), empty, dtype=torch.int64, device=self.device)
            out[whose[levels], entity[levels] - 1] = values
            return small(out)

        def of_events(values: Any, empty: int = 0) -> Any:
            out = torch.full((n, self.events, *values.shape[1:]), empty, dtype=torch.int64, device=self.device)
            out[r, event - 1] = values
            return small(out)

        nr, ni = torch.nonzero(noun, as_tuple=True)
        dr, di = torch.nonzero(det, as_tuple=True)
        described = self._described[form[lv], own]
        used = kind > DETERMINER
        word_owner = torch.where(mine, entity[level], 0)
        word_owner[r, i] = self.entities + event
        return NestedFacts(
            sentence=each if sentence is None else sentence, k=reading.rows[:, 0].to(torch.int32),
            status=small(answers[:, at("status")]), trees=answers[:, at("trees")].to(torch.int32),
            entity=of_entities(level[nr, ni], lemma[nr, ni]), entity_start=of_entities(has, start[has], -1),
            entity_head=of_entities(has, head[has], -1),
            det_word=of_entities(level[dr, di], words[dr, di]),
            det_tag=of_entities(level[dr, di], self._tag[row[dr, di]]),
            event=of_events(lemma[r, i]), event_at=of_events(i, -1),
            event_mode=of_events(self._modes[form[lv], own]),
            purpose=of_events(event_of[lv, self._purposes[form[lv], own]]),
            role=of_events(who[lv].gather(1, self._roles[form[lv], own])),
            word=small(words * used), word_kind=small(kind), word_lemma=small(lemma * used),
            word_owner=small(word_owner), describes=of_events(described * entity[lv]))

    def _around(self, reading: Any) -> Tuple[Any, Any]:
        """``parent``: the phrase around each opened one, by number, or -1.
        ``phrase_of``: ``[n, i]``, the innermost phrase around each word, or -1.
        Raises unless each lies in its sentence, and wholly inside one opened
        earlier or beside it."""
        torch, p, n = self.torch, reading.opened, len(reading.rows)
        parent = torch.full((len(p),), -1, dtype=torch.int64, device=self.device)
        phrase_of = torch.full((n, self.max_words), -1, dtype=torch.int64, device=self.device)
        shapes = {tuple(getattr(p, f.name).shape) for f in fields(p)}
        fine = reading.answers.shape == (n, len(self.names)) and shapes == {(len(p),)}
        if fine and len(p):
            fine = bool(((p.row >= 0) & (p.row < n)).all()) and bool(
                ((p.start >= 0) & (p.length > 0) & (p.start + p.length <= reading.rows[p.row, 1])).all())
        if fine and len(p):
            # Each word's phrases, outer ones first: every one stands in the one before it.
            which, j = torch.nonzero(self._at < p.length[:, None], as_tuple=True)
            cell = p.row[which] * self.max_words + p.start[which] + j
            order = torch.argsort(cell * len(p) + which)
            which, cell, j = which[order], cell[order], j[order]
            same = cell[1:] == cell[:-1]
            before = torch.full_like(which, -1)
            before[1:] = torch.where(same, which[:-1], -1)
            opening = j == 0
            parent[which[opening]] = before[opening]
            last = torch.ones_like(cell, dtype=torch.bool)
            last[:-1] = ~same
            phrase_of.view(-1)[cell[last]] = which[last]
            some = parent >= 0
            outer = parent[some]
            fine = bool((before == parent[which]).all() & (p.length[some] < p.length[outer]).all()
                        & (p.start[some] >= p.start[outer]).all()
                        & (p.start[some] + p.length[some] <= p.start[outer] + p.length[outer]).all())
        if not fine:
            raise ValueError("the opened phrases don't lie inside each other")
        return parent, phrase_of

    def every_parse(self, rows: Any) -> Tuple[Any, NestedFacts]:                # type: ignore[override]
        """``(first, facts)`` for sentences given as rows with K = 0: one row
        of counts per sentence, and one row of facts per parse. Every parse or
        an error, as ``GrammarChart.enumerate`` says."""
        first, reading, sentence = self.levels.every_parse(rows)
        return first, self(reading, sentence)

    def _terms_of(self, f: Dict[str, Any]) -> List[List[Any]]:
        return super()._terms_of(f) + [["clause", f"x{x}", f"e{e}"] for e, x in enumerate(f["describes"], 1) if x]


def _most(patterns: Sequence[Mapping[str, Any]], forms: Sequence[Mapping[str, Any]], words: int,
          count: Callable[[Mapping[str, Any]], Any]) -> int:
    """The most that ``count`` can add up to over the levels of a sentence of
    up to ``words`` words. Each level has at least ``words`` of its own and
    ``slots`` phrases inside it."""
    none = -10 ** 6
    best = [none]                                       # by the number of words of a phrase

    def level(f: Mapping[str, Any], room: int) -> int:
        left = room - int(f["words"])
        if left < 0:
            return none
        shared = [0] * (left + 1)                       # after some of the slots
        for _ in range(int(f["slots"])):
            shared = [max((shared[w - v] + best[v] for v in range(1, w + 1) if v < len(best)), default=none)
                      for w in range(left + 1)]
        return int(count(f)) + shared[left]

    for w in range(1, words + 1):
        best.append(none)                               # a phrase is longer than those inside it
        best[w] = max([best[w - 1], *(level(f, w) for f in forms)])
    return max([0, *(level(f, words) for f in patterns)])


def facts_of(inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
             options: Optional[str] = None, rules: Optional[str] = None,
             export: Optional[Mapping[str, Any]] = None) -> List[List[List[List[Any]]]]:
    """G1's facts for each parse of each input, in the order of K and in the
    form of ``FactReader.terms``. Raises if they aren't, all together, what
    ``parse_sentence/3`` gives. ``export`` as in ``grammar_chart.compare``."""
    return _reading("facts", export, options, rules, inputs=list(inputs),
                    rows=[a or [] for a in answers])["facts"]

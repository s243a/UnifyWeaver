# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How far to trust each grammar rule, as gates that can be trained.

    grammar = GateGrammar("[nested(true)]")
    gates = RuleGates(grammar)                          # every gate starts open half way
    chart = WeightedChart(grammar)
    log_mass = chart(words, gates())                    # one number per sentence

A *reading* is one tree of a sentence. It weighs the product of the gates of the
rules it uses, and a rule that is used twice counts twice. ``log_mass`` is the
log of the sum over all readings, worked out in a chart without listing them.
The share of one reading is its own weight over that sum.

**What a gate is made of** (John's idea). In log-odds, a rule's gate is a sum:

    own[r]                                  the rule's own importance
    + sum over groups m of  share[r, m] * (group[m, main]
                                + group[m, k] for each clause kind k around it)
    + types[r, role, type]                  for each noun that fills a role in it
    + sum over k of  basis[r, k] * strength[k] * h_k(sentence)

- The groups are microtheories. If a group only ever added one number, the sum
  could be folded into ``own``. It earns its place by depending on where the
  rule is used: in the main clause, inside a relative clause, inside a purpose.
- **Inheritance is implication.** A group can imply another: what is in
  ``intention`` is in ``travel``. A hard implication, stated in Prolog, always
  holds. A soft one holds to a degree that is a gate of its own: a number from 0
  to 1 that can be trained (``learn_implications``), and that the clauses around
  the rule can then move. It isn't the probability that the implication is true.
  Chains multiply, and of several chains to one group the strongest counts, so
  a group that is reached twice isn't counted twice. ``share[r, m]`` is that
  degree, 1 for the groups that hold the rule directly, over the sum for all
  groups of ``r``. So a new parent doesn't only add: it takes part of the share
  of the groups that were there.
- ``basis`` holds directions in the space of rules, such as the top singular
  vectors of the table "which rules are valid for which sentence"
  (``rule_basis``). ``h`` is a linear map from a sentence's embedding to a
  place along them. ``fit_link`` fits it, and ``strength`` starts at 0, so a
  link changes nothing until training finds a use for it.

**Trust adds up, scope does not.** A rule that doesn't apply at all is switched
off: leave it out of the grammar (``without(...)``), or give ``scope``, one
yes or no per sentence and rule. No sum of importances brings it back.
``GateGrammar.scope`` makes one from the groups that are off. There a hard
implication works backwards: with ``acts_on`` off, ``passive_voice`` is off. A
soft one doesn't.

**A gate never touches the status.** ``complete``, ``unsupported`` and
``no_parse`` come from the exact parser. Low trust is not a missing parse, and a
sentence whose readings all weigh nothing is one to abstain on (``verdict``).

Only sums of these parts are seen in the data, so single numbers in ``own``,
``group``, ``types`` and the implications mean little by themselves. ``penalty``
picks small ones among those that fit equally well, and doesn't tell which is true.
This is a CPU reference with no claim that gates help: that takes judged
sentences of this grammar, which don't exist yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn.functional import logsigmoid

from .grammar_chart import _swipl, quoted
from .ptx_rows import Refused

OFF = float("-inf")
# No gate's log-odds may go beyond this. A reading uses fewer rules than it has
# words, so its weight can't overflow and pass for a rule that is switched off.
LARGEST = 1e9


class GateGrammar:
    """The chart and the names, from ``src/unifyweaver/grammar/grammar_gates.pl``.

    ``rules`` is a whole grammar as text, in place of the bounded grammar."""

    def __init__(self, options: str = "[]", rules: Optional[str] = None) -> None:
        self._request = {"options": options, **({} if rules is None else {"rules": rules})}
        tables = _swipl("gate_tables", self._request)
        if "refused" in tables:
            raise Refused(tables["refused"])
        self._read(tables)

    @classmethod
    def from_tables(cls, tables: Mapping[str, Any]) -> "GateGrammar":
        """A chart written out by hand, in the form of ``grammar_gate_tables/2``."""
        made = cls.__new__(cls)
        made._read(tables)
        return made

    def _read(self, tables: Mapping[str, Any]) -> None:
        self.rules: List[str] = [r["name"] for r in tables["rules"]]
        self.groups: List[str] = tables["groups"]
        self.types: List[str] = tables["types"]
        self.roles: List[str] = tables["roles"]
        self.clauses: List[str] = tables["clauses"]
        self.root: int = tables["root"]
        self.words: int = tables["words"]
        self.direct = torch.zeros(len(self.rules), len(self.groups), dtype=torch.float64)
        for r, rule in enumerate(tables["rules"]):
            for name in rule["groups"]:
                self.direct[r, self.groups.index(name)] = 1
        at = self.groups.index
        # (group, parent, where a soft one starts, or None for a hard one)
        self.implies: List[Tuple[int, int, Optional[float]]] = [(at(a), at(b), s) for a, b, s in tables["implies"]]
        self.needs: List[List[int]] = [[at(g) for g in needed] for _, *needed in tables["needs"]]
        self.symbols: Dict[int, Mapping[str, Any]] = {s["id"]: s for s in tables["symbols"]}

    def encode(self, sentences: Sequence[str]) -> List[Optional[List[int]]]:
        """Word numbers per sentence, or None where the host refuses the text."""
        rows = _swipl("encode", {**self._request, "inputs": [quoted(s) for s in sentences]})["rows"]
        return [None if r is None else r[1:1 + r[0]] for r in rows]

    def scope(self, off: Sequence[Sequence[str]]) -> Tensor:
        """Which rules are there, given the groups that are off for each sentence:
        (sentence, rule). A rule is gone if a group that holds it is off, or
        hard-implies one that is off."""
        out = torch.ones(len(off), len(self.rules), dtype=torch.bool)
        for n, names in enumerate(off):
            gone = {self.groups.index(name) for name in names}
            for m, needed in enumerate(self.needs):
                if m in gone or gone & set(needed):
                    out[n] &= self.direct[:, m] == 0
        return out

    def readings(self, sentences: Sequence[str]) -> List["Sentence"]:
        """What SWI-Prolog finds by listing every parse. The chart isn't used."""
        found = _swipl("gate_readings", {**self._request, "inputs": [quoted(s) for s in sentences]})
        return [Sentence(f["status"], f["trees"], [
            Reading(r["tree"], [Use(u["rule"], tuple(u["inside"]), tuple((a, b) for a, b in u["types"]))
                                for u in r["uses"]])
            for r in f["readings"]]) for f in found["readings"]]


@dataclass(frozen=True)
class Use:
    """One use of a gated rule."""

    rule: str
    inside: Tuple[str, ...]             # the kinds of clause around it
    types: Tuple[Tuple[str, str], ...]  # (role, logical type)


@dataclass
class Reading:
    tree: str
    uses: List[Use]


@dataclass
class Sentence:
    status: str                         # the exact parser's word
    trees: int                          # how many it found; `readings` may stop at max_parses
    readings: List[Reading]


class RuleGates(nn.Module):
    """The numbers behind the gates. Call it for the gates of a batch.

    The degrees of soft implications stay where Prolog starts them, unless
    ``learn_implications`` is on. Data shows a degree only together with the
    parent's numbers, so learning both is a comparison to run, not a default.

    ``start`` gives some rules a trust between 0 and 1 to begin with. A rule at
    or above ``fixed_from`` stays at 1 and isn't trained: how optional a rule is
    decides whether it has a gate at all. The others start from their trust, or
    from ``default``.
    """

    def __init__(self, grammar: GateGrammar, start: Mapping[str, float] = {}, fixed_from: float = 1.0,
                 default: float = 0.5, basis: Optional[Tensor] = None, learn_implications: bool = False) -> None:
        super().__init__()
        unknown = set(start) - set(grammar.rules)
        if unknown:
            raise Refused(f"no such gated rule: {sorted(unknown)}")
        trust = [start.get(r, default) for r in grammar.rules]
        if not all(0 < t <= 1 for t in trust):
            raise Refused("a trust is above 0 and at most 1; to switch a rule off, leave it out or use scope")
        fixed = [t >= fixed_from or t == 1 for t in trust]
        rules, real = len(grammar.rules), dict(dtype=torch.float64)
        begin = torch.tensor([0.0 if f else t for t, f in zip(trust, fixed)], **real)
        self.grammar = grammar
        self.register_buffer("direct", grammar.direct)
        self.register_buffer("trained", ~torch.tensor(fixed, dtype=torch.bool))
        self.register_buffer("begin", torch.where(self.trained, torch.logit(begin, eps=1e-300), 0.0))
        self.own = nn.Parameter(torch.zeros(rules, **real))         # on top of `begin`
        self.group = nn.Parameter(torch.zeros(len(grammar.groups), 1 + len(grammar.clauses), **real))
        # One gate for each soft implication: main, and by the clauses around.
        soft = [s for *_, s in grammar.implies if s is not None]
        self.register_buffer("implied", torch.logit(torch.tensor(soft, **real)))
        self.implication = nn.Parameter(torch.zeros(len(soft), 1 + len(grammar.clauses), **real),
                                        requires_grad=learn_implications)
        self.types = nn.Parameter(torch.zeros(rules, len(grammar.roles), len(grammar.types), **real))
        basis = torch.zeros(rules, 0, **real) if basis is None else basis.detach().to(torch.float64)
        if basis.dim() != 2 or basis.shape[0] != rules:
            raise Refused(f"a basis is (rule, direction) with {rules} rules, not {tuple(basis.shape)}")
        _finite("the basis", basis)
        self.register_buffer("basis", basis)
        self.strength = nn.Parameter(torch.zeros(basis.shape[1], **real))
        self.link: Optional[Link] = None

    def forward(self, sentences: Optional[Tensor] = None, scope: Optional[Tensor] = None) -> "Gates":
        """``sentences`` are embeddings, one row each, for the link. ``scope``
        is a bool per sentence and rule: False means the rule isn't there. Either
        may have one row for all sentences."""
        for name, numbers in self.named_parameters():
            _finite(name, numbers)
        here = (self.begin + self.own)[None]
        if sentences is not None:
            if self.link is None:
                raise Refused("there is no link from embeddings to the rules; see fit_link")
            _table("embeddings", sentences, self.link.matrix.shape[0])
            here = here + (self.link(sentences) * self.strength) @ self.basis.T
        if scope is not None:
            _table("scope", scope, len(self.grammar.rules))
            if scope.dtype != torch.bool:
                raise Refused("scope is yes or no: a bool tensor")
        return Gates(self, here, scope)

    def _active(self, numbers: Tensor, inside: Sequence[str]) -> Tensor:
        """The sum of the columns main and ``inside`` of a table (any, 1 + clause kind)."""
        return numbers[:, [0] + [1 + self.grammar.clauses.index(k) for k in inside]].sum(1)

    def share(self, inside: Sequence[str] = ()) -> Tensor:
        """How much of each group a rule gets, used inside those clauses:
        (rule, group), rows that add up to 1."""
        odds = self.implied + self._active(self.implication, inside)
        _fits("a soft implication", odds)
        soft = iter(torch.sigmoid(odds).unbind())
        arrows = [(a, b, next(soft) if s is not None else 1.0) for a, b, s in self.grammar.implies]
        columns = list(self.direct.unbind(1))
        for _ in self.grammar.groups:       # a chain is no longer than that
            reached = list(columns)
            for a, b, degree in arrows:
                reached[b] = torch.maximum(reached[b], columns[a] * degree)
            columns = reached
        degrees = torch.stack(columns, 1)
        return degrees / degrees.sum(1, keepdim=True).clamp(min=1)

    def penalty(self, own: float = 1.0, group: float = 1.0, types: float = 1.0, strength: float = 1.0,
                implication: float = 1.0) -> Tensor:
        """Squares, to add to a loss. It settles what the data can't: whether a
        number belongs to a rule or to its groups. A soft implication is drawn
        back to where it started."""
        return (own * self.own.square().sum() + group * self.group.square().sum()
                + types * self.types.square().sum() + strength * self.strength.square().sum()
                + implication * self.implication.square().sum())


class Gates:
    """The gates of one batch, as logs. ``here`` is (sentence or 1, rule)."""

    def __init__(self, numbers: RuleGates, here: Tensor, scope: Optional[Tensor]) -> None:
        # All taken now, so that later changes to the numbers don't get in.
        self.grammar, self.here, self.scope = numbers.grammar, here, scope
        self.types, self.trained = numbers.types, numbers.trained
        kinds = self.grammar.clauses
        self.groups = {inside: numbers.share(inside) @ numbers._active(numbers.group, inside)
                       for size in range(len(kinds) + 1) for inside in combinations(kinds, size)}
        if scope is not None and 1 != len(here) != len(scope) != 1:
            raise Refused(f"{len(here)} embeddings with {len(scope)} rows of scope")
        self.sentences = max(len(here), 1 if scope is None else len(scope))     # 1: the same for any

    def log(self, rule: str, inside: Sequence[str], roles: Sequence[Tuple[str, int]], dims: int) -> Tensor:
        """Log gates, (sentence or 1, then one axis per noun type). ``roles``
        says which axis, from 0, is the type of which role."""
        r = self.grammar.rules.index(rule)
        value = (self.here[:, r] + self.groups[tuple(k for k in self.grammar.clauses if k in inside)][r]).reshape([-1] + [1] * dims)
        for role, axis in roles:
            shape = [1] * (1 + dims)
            shape[1 + axis] = -1
            value = value + self.types[r, self.grammar.roles.index(role)].reshape(shape)
        _fits(f"the gate of {rule}", value)
        value = logsigmoid(value) if self.trained[r] else torch.zeros_like(value)
        if self.scope is not None:
            allowed = self.scope[:, r].reshape([-1] + [1] * dims)
            value = torch.where(allowed, value, OFF)
        return value

    def reading(self, uses: Sequence[Use], sentence: int = 0) -> Tensor:
        """The log weight of one reading of a sentence, from its uses."""
        if not 0 <= sentence < self.sentences and not (self.sentences == 1 and sentence >= 0):
            raise Refused(f"there is no sentence {sentence} among {self.sentences}")
        total = self.here.new_zeros(())
        for use in uses:
            log = self.log(use.rule, use.inside, [(role, n) for n, (role, _) in enumerate(use.types)], len(use.types))
            log = log[sentence if len(log) > 1 else 0]
            total = total + log[tuple(self.grammar.types.index(t) for _, t in use.types)]
        return total


def _finite(what: str, x: Tensor) -> None:
    if not bool(torch.isfinite(x).all()):
        raise Refused(f"{what}: not all numbers are finite")


def _fits(what: str, odds: Tensor) -> None:
    if not bool((odds.abs() <= LARGEST).all()):         # false for a nan too
        raise Refused(f"{what}: log-odds beyond {LARGEST:g}, or no number")


def _table(what: str, x: Tensor, columns: int) -> None:
    if x.dim() != 2 or x.shape[1] != columns or len(x) == 0:
        raise Refused(f"{what}: one row per sentence and {columns} columns, not {tuple(x.shape)}")
    if x.dtype != torch.bool:
        _finite(what, x)


def _add_up(values: List[Tensor]) -> Tensor:
    """Log of a sum, with a gradient of 0 and not nan where nothing is there."""
    if len(values) == 1:
        return values[0]
    return _sum_over(torch.stack(torch.broadcast_tensors(*values)), 0)


def _sum_over(x: Tensor, axis: Any) -> Tensor:
    there = x != OFF                    # a nan is there, and must come out as one
    some = there.any(dim=axis, keepdim=True) if isinstance(axis, int) else there.amax(dim=axis, keepdim=True)
    out = torch.logsumexp(torch.where(some, x, 0.0), dim=axis)
    return torch.where(some.reshape(out.shape), out, OFF)


class WeightedChart:
    """Adds up the readings of each sentence, in logs.

    A cell is a phrase, its number of words, and the kinds of clause around it.
    The last part is what an exact count doesn't need: the same noun phrase can
    weigh one thing in the main clause and another inside a purpose, and two
    readings of one sentence may have it in different places. A cell holds all
    sentences, all first words and all types of its noun at once.
    """

    def __init__(self, grammar: GateGrammar) -> None:
        self.grammar = grammar
        types = len(grammar.types)
        self.fills: Dict[int, Tensor] = {}
        for id_, symbol in grammar.symbols.items():
            if "word" in symbol:
                typed = any(t is not None for _, t, _ in symbol["word"])
                table = torch.zeros(grammar.words + 1, types if typed else 1, dtype=torch.float64)
                for word, type_, count in symbol["word"]:
                    table[word, grammar.types.index(type_) if typed else 0] += count
                self.fills[id_] = table.log()

    def __call__(self, sentences: Sequence[Sequence[int]], gates: Gates) -> Tensor:
        """The log of each sentence's summed weight; -inf if it has none.
        ``sentences`` are word numbers, as from ``GateGrammar.encode``.

        ``gates`` must be for this grammar, and for these sentences: one row each,
        or one row for all."""
        if gates.grammar is not self.grammar:
            raise Refused("these gates belong to another grammar")
        if gates.sentences not in (1, len(sentences)):
            raise Refused(f"gates for {gates.sentences} sentences, and {len(sentences)} sentences")
        if any(s is None or any(not isinstance(w, Integral) or not 1 <= w <= self.grammar.words for w in s)
               for s in sentences):
            raise Refused("a sentence that the host refused, or something that is no word number of the table")
        longest = max((len(s) for s in sentences), default=0)
        # Word 1 is "no word", and fills no place.
        words = torch.tensor([list(s) + [1] * (longest - len(s)) for s in sentences], dtype=torch.long)
        run = _Run(self, words.reshape(len(sentences), longest), gates)
        out = [torch.full((), OFF, dtype=torch.float64) for _ in sentences]
        for length in sorted({len(s) for s in sentences}):
            cell = run.cell(self.grammar.root, (), length)
            if cell is not None:
                whole = cell[:, 0, 0]
                for n, s in enumerate(sentences):
                    if len(s) == length:
                        out[n] = whole[n if len(whole) > 1 else 0]
        mass = torch.stack(out) if out else torch.zeros(0, dtype=torch.float64)
        if bool((mass.isnan() | (mass == -OFF)).any()):
            raise ArithmeticError("the chart gave a weight that is no number")
        return mass


class _Run:
    def __init__(self, chart: WeightedChart, words: Tensor, gates: Gates) -> None:
        self.symbols, self.fills, self.clauses = chart.grammar.symbols, chart.fills, chart.grammar.clauses
        self.words, self.gates = words, gates
        self.longest = words.shape[1]
        self.cells: Dict[Tuple[int, Tuple[str, ...], int], Optional[Tensor]] = {}
        self.starts: Dict[Tuple[int, int, int, Tuple[str, ...], int], Optional[Tensor]] = {}

    def cell(self, id_: int, inside: Tuple[str, ...], width: int) -> Optional[Tensor]:
        """(sentence, first word, type), or None where no phrase can be."""
        symbol = self.symbols[id_]
        if not symbol["min"] <= width <= min(symbol["max"], self.longest):
            return None
        key = (id_, inside, width)
        if key not in self.cells:
            if "word" in symbol:
                self.cells[key] = self.fills[id_][self.words]
            else:
                found = [v for n in range(len(symbol["alternatives"]))
                         if (v := self.alternative(id_, n, inside, width)) is not None]
                self.cells[key] = _add_up(found) if found else None
        return self.cells[key]

    def alternative(self, id_: int, n: int, inside: Tuple[str, ...], width: int) -> Optional[Tensor]:
        alt = self.symbols[id_]["alternatives"][n]
        value = self.start(id_, n, len(alt["parts"]), inside, width)
        if value is None:
            return None
        dims = alt["vars"]
        if alt["rule"] is not None:
            gate = self.gates.log(alt["rule"], inside, alt["roles"], dims)
            value = value + gate[:, None]
        # Every axis but the phrase's own type has done its work.
        rest = [2 + v for v in range(dims) if v != alt["out"]]
        value = _sum_over(value, rest) if rest else value
        return value if alt["out"] is not None else value[..., None]

    def start(self, id_: int, n: int, parts: int, inside: Tuple[str, ...], width: int) -> Optional[Tensor]:
        """The first parts of an alternative over ``width`` words:
        (sentence, first word, one axis per noun type of the alternative)."""
        alt = self.symbols[id_]["alternatives"][n]
        if parts == 0:
            return self.words.new_zeros([1, self.longest + 1] + [1] * alt["vars"], dtype=torch.float64) \
                if width == 0 else None
        key = (id_, n, parts, inside, width)
        if key not in self.starts:
            part = alt["parts"][parts - 1]
            around = tuple(k for k in self.clauses if k in inside or k in part["inside"])
            symbol, places = self.symbols[part["symbol"]], self.longest - width + 1
            sums = []
            for last in range(symbol["min"], min(symbol["max"], width) + 1):
                before = self.start(id_, n, parts - 1, inside, width - last)
                if before is None:
                    continue
                cell = self.cell(part["symbol"], around, last)
                if cell is None:
                    continue
                cell = cell[:, width - last:width - last + places]
                shape = [cell.shape[2] if v == part["var"] else 1 for v in range(alt["vars"])]
                if part["var"] is None and cell.shape[2] > 1:
                    cell = _sum_over(cell, 2)
                sums.append(before[:, :places] + cell.reshape(list(cell.shape[:2]) + shape))
            self.starts[key] = _add_up(sums) if sums else None
        return self.starts[key]


def verdict(status: str, log_mass: float) -> str:
    """What to do with a sentence. The status is the exact parser's and stays.

    ``rank`` its readings, ``abstain`` because no reading is trusted at all, or
    the status itself where the parser has no full list of readings.

    The mass itself is no confidence: it grows with the number of readings and
    shrinks with the number of rules in them. And the share of an only reading is
    1 whatever its gates are. Saying "none of these" needs a part of its own."""
    if math.isnan(log_mass) or log_mass == -OFF:
        raise Refused(f"{log_mass} is not the log of a weight")
    if status != "complete":
        return status
    return "rank" if log_mass > OFF else "abstain"


# ---------------------------------------------------------------------------
# John's basis: which rules are valid for which sentence
# ---------------------------------------------------------------------------

def valid_rules(grammar: GateGrammar, sentences: Sequence[Sentence]) -> Tensor:
    """(sentence, rule): 1 if some reading of the sentence uses the rule.

    Only for sentences with a full list: `complete` with every reading given, or
    `no_parse`, which is a true row of zeros. With any other status, or a list
    cut at ``max_parses``, a 0 could mean "not looked", so those are refused."""
    for n, s in enumerate(sentences):
        if s.status not in ("complete", "no_parse") or len(s.readings) != s.trees:
            raise Refused(f"sentence {n} has no full list of readings: {s.status}, {len(s.readings)} of {s.trees}")
    out = torch.zeros(len(sentences), len(grammar.rules), dtype=torch.float64)
    for n, sentence in enumerate(sentences):
        for reading in sentence.readings:
            for use in reading.uses:
                out[n, grammar.rules.index(use.rule)] = 1
    return out


def rule_basis(valid: Tensor, k: int) -> Tuple[Tensor, Tensor]:
    """The top ``k`` right singular vectors of the table, as columns (rule, k),
    and the share of the variation that each accounts for.

    The mean is taken off first: how often a rule is valid overall belongs to its
    own importance. The largest entry of each vector is made positive. Like
    everything that is fitted, this is for the training sentences only."""
    if valid.dim() != 2 or len(valid) < 2:
        raise Refused(f"a table of sentences and rules, not {tuple(valid.shape)}")
    _finite("the table of valid rules", valid)
    _, sizes, rows = torch.linalg.svd(valid - valid.mean(0), full_matrices=False)
    most = int((sizes > 1e-9 * max(float(sizes.max()), 1e-300)).sum())
    if not 1 <= k <= most:
        raise Refused(f"these sentences give {most} directions, not {k}")
    basis = rows[:k].T
    sign = torch.sign(basis.gather(0, basis.abs().argmax(0, keepdim=True)))
    return basis * sign, sizes[:k].square() / sizes.square().sum()


class Link(nn.Module):
    """From a sentence's embedding to its place along the basis."""

    def __init__(self, matrix: Tensor, mean: Tensor) -> None:
        super().__init__()
        self.matrix = nn.Parameter(matrix, requires_grad=False)
        self.register_buffer("mean", mean)

    def forward(self, sentences: Tensor) -> Tensor:
        return (sentences.to(torch.float64) - self.mean) @ self.matrix


def fit_link(gates: RuleGates, sentences: Tensor, valid: Tensor, ridge: float = 1.0) -> Link:
    """Learn to foresee, from an embedding alone, where a sentence lies along the
    basis: ridge regression on the table that the basis came from.

    Use the same training sentences as for the basis, and no others. The matrix
    is then held still, and training sets ``strength``. To train it too, turn on
    ``link.matrix.requires_grad``."""
    if gates.basis.shape[1] == 0:
        raise Refused("these gates have no basis")
    _table("the table of valid rules", valid, gates.basis.shape[0])
    if sentences.dim() != 2 or len(sentences) != len(valid) or not (ridge > 0 and math.isfinite(ridge)):
        raise Refused(f"embeddings {tuple(sentences.shape)} for {len(valid)} sentences, ridge {ridge}")
    _finite("embeddings", sentences)
    x = sentences.to(torch.float64)
    mean = x.mean(0)
    x = x - mean
    place = (valid - valid.mean(0)) @ gates.basis
    matrix = torch.linalg.solve(x.T @ x + ridge * torch.eye(x.shape[1], dtype=torch.float64), x.T @ place)
    gates.link = Link(matrix, mean)
    return gates.link

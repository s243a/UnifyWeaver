# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How specific is a parent category? Its *span*: the distinct categories below
it, however many levels down, as a column for descendants.pl.

The links are followed from parent to child. Categories that reach each other
(a strongly connected component, SCC) count none of each other, so they all
have the same span. Only the counting sees components: the links, the lists of
children and the weights stay those of the graph.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import categories as C


def components(n: int, down: Dict[int, List[int]]) -> List[List[int]]:
    """Tarjan's SCCs of the nodes 1..n, each after every one that it reaches."""
    index, low, stack, on = [0] * (n + 1), [0] * (n + 1), [], [False] * (n + 1)
    out: List[List[int]] = []
    count = 0
    for root in range(1, n + 1):
        if index[root]:
            continue
        work = [(root, iter(()))]                      # entered below, like any other
        while work:
            v, rest = work[-1]
            if not index[v]:
                count += 1
                index[v] = low[v] = count
                stack.append(v)
                on[v] = True
                rest = iter(down.get(v, ()))
                work[-1] = (v, rest)
            for w in rest:
                if not index[w]:
                    work.append((w, iter(())))
                    break
                if on[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while not comp or comp[-1] != v:
                        comp.append(stack.pop())
                        on[comp[-1]] = False
                    out.append(sorted(comp))
    return out


def spans(n: int, down: Dict[int, List[int]]) -> List[int]:
    """The span of each node 1..n (0 at index 0). Each component of the
    condensation has the set of nodes below it as one integer's bits, the union
    of its children's, so a node reached along two paths is there once."""
    comps = components(n, down)
    at = [0] * (n + 1)
    for i, comp in enumerate(comps):
        for v in comp:
            at[v] = i
    below, whole, out = [], [], [0] * (n + 1)          # without, and with, the members
    for i, comp in enumerate(comps):                   # children first
        bits = 0
        for j in {at[w] for v in comp for w in down.get(v, ())} - {i}:
            bits |= whole[j]
        below.append(bits)
        whole.append(bits | sum(1 << v for v in comp))
        for v in comp:
            out[v] = bits.bit_count()
    return out


def walk(start: int, down: Dict[int, List[int]]) -> Set[int]:
    """Every node that ``start`` reaches, itself included."""
    seen, todo = {start}, [start]
    while todo:
        for w in down.get(todo.pop(), ()):
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return seen


def walked_spans(n: int, down: Dict[int, List[int]]) -> List[int]:
    """``spans`` again with none of its parts: a walk down and a walk up from
    each node. What only the walk down finds is below it and not beside it."""
    up: Dict[int, List[int]] = defaultdict(list)
    for v, ws in down.items():
        for w in ws:
            up[w].append(v)
    return [0] + [len(walk(v, down) - walk(v, up)) for v in range(1, n + 1)]


# --------------------------------------------------------------------------
# The graph and its reference for descendants.pl
# --------------------------------------------------------------------------
@dataclass
class SpanGraph(C.Graph):
    """A graph with the facts and clauses of descendants.pl after its own. What
    neighbours.pl gets is as it was."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.span = spans(self.n, self.down)

    def facts(self, cap: int) -> str:
        more = [f"spans({c}, {p}, {self.size[p]}, {self.span[p]})." for c, p in self.links]
        return " ".join([super().facts(cap)] + more)

    def program(self, cap: int) -> str:
        return super().program(cap) + f"""
:- dynamic(spans/4).
:- ptx_table(spans/4, [max_answers({self.max_parents}), ids([2])]).
""" + (C.HERE / "descendants.pl").read_text(encoding="utf-8")

    def reference(self, cap: int) -> "SpanReference":
        return SpanReference(self, cap)


def with_spans(g: C.Graph) -> SpanGraph:
    return SpanGraph(g.name, g.names, g.links, g.source, g.relabel)


def eligible(g: C.Graph, cap: int, x: int) -> List[int]:
    """X's parents whose children may be searched, in fact order."""
    return [p for p in g.up.get(x, ()) if 2 <= g.size[p] <= cap]


class BySpan(C.Reference):
    """The answers of neighbours.pl's predicates if the parent is the eligible
    one with the smallest ``span``, the first link winning a tie."""

    def __init__(self, g: C.Graph, cap: int, span: Sequence[int]) -> None:
        super().__init__(g, cap)
        self.span = span

    def closest(self, x: int, least: int = 1) -> Optional[Tuple[int, int]]:
        ps = eligible(self.g, self.cap, x)
        if ps:
            p = min(ps, key=lambda q: self.span[q])
            return p, self.g.size[p]
        # near/4 and near3/8 ask with least = 2, and report the smallest parent
        # over the cap as they always did. closest_span/3 has no answer.
        return super().closest(x, 2) if least == 2 else None


class SpanReference(C.Reference):
    """The control's answers, and those of the ``_span`` predicates."""

    def __init__(self, g: SpanGraph, cap: int) -> None:
        super().__init__(g, cap)
        self.by_span = BySpan(g, cap, g.span)

    def want(self, pred: str, row: Sequence[int]) -> Any:
        if "_span/" in pred:
            return self.by_span.want(pred.replace("_span/", "/"), row)
        return super().want(pred, row)

    def edges(self) -> List[Any]:
        """Another parent than the control's; a tie in span; the largest span."""
        chosen = {x: self.by_span.closest(x) for x in range(1, self.g.n + 1)}
        most = max((self.g.span[e[0]] for e in chosen.values() if e), default=0)

        def tied(x: int) -> bool:
            s = [self.g.span[p] for p in eligible(self.g, self.cap, x)]
            return s.count(min(s, default=0)) > 1
        return [lambda x: chosen[x] and chosen[x] != self.closest(x, 2), tied,
                lambda x: chosen[x] and self.g.span[chosen[x][0]] == most]

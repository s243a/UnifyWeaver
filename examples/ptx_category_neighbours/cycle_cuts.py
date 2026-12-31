# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Another way with cycles, to compare with descendants.py: take out as few
links as possible until none is left (a minimum feedback arc set), then count
what is below each category.

Every link counts the same. Each component is solved apart, and a link between
two components is never touched, since it is on no cycle. Links are followed
from parent to child and named by their place in the graph's list.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

import descendants as D

Arc = Tuple[int, int]                                  # parent, child


@dataclass
class Cut:
    """One component's answer. ``optimal`` holds every smallest set if the
    search finished; ``links`` is then the one that comes first in fact order.
    If it ran out of steps, ``links`` is the best set known and ``lower`` what
    is proved, so the gap is ``len(links) - lower``."""
    nodes: List[int]
    arcs: int
    links: List[int]
    lower: int
    disjoint_cycles: int                               # a bound that needs no search
    optimal: Optional[List[List[int]]]
    steps: int

    @property
    def gap(self) -> int:
        return len(self.links) - self.lower


def cyclic_parts(n: int, arcs: Sequence[Arc]) -> List[Tuple[List[int], Dict[int, Arc]]]:
    """Each component with a cycle: its nodes, and the arcs inside it by place."""
    down: Dict[int, List[int]] = defaultdict(list)
    for p, c in arcs:
        down[p].append(c)
    comps = D.components(n, down)
    at = {v: i for i, comp in enumerate(comps) for v in comp}
    inside: Dict[int, Dict[int, Arc]] = defaultdict(dict)
    for k, (p, c) in enumerate(arcs):
        if at[p] == at[c]:
            inside[at[p]][k] = (p, c)
    return sorted((comps[i], dict(own)) for i, own in inside.items())


def acyclic(n: int, arcs: Sequence[Arc], without: Sequence[int] = ()) -> bool:
    """Whether every node can be taken off once those above it are (Kahn's
    check, which shares nothing with the search)."""
    gone, degree, down = set(without), [0] * (n + 1), defaultdict(list)
    for k, (p, c) in enumerate(arcs):
        if k not in gone:
            down[p].append(c)
            degree[c] += 1
    todo = [v for v in range(1, n + 1) if not degree[v]]
    for v in todo:                                     # grows as it goes
        for c in down[v]:
            degree[c] -= 1
            if not degree[c]:
                todo.append(c)
    return len(todo) == n


def shortest_cycle(arcs: Dict[int, Arc], gone: Set[int]) -> Optional[List[int]]:
    """The places of a shortest cycle's arcs, in order, or None. The first found
    from the lowest node, by place, so always the same one."""
    out: Dict[int, List[int]] = defaultdict(list)
    for k, (p, _) in arcs.items():
        if k not in gone:
            out[p].append(k)
    best: Optional[List[int]] = None
    for start in sorted(out):
        came: Dict[int, int] = {}                      # node -> the arc that reached it
        todo = deque([start])
        while todo and start not in came:
            v = todo.popleft()
            for k in out.get(v, ()):
                if arcs[k][1] not in came:
                    came[arcs[k][1]] = k
                    todo.append(arcs[k][1])
        if start in came:
            cycle = [came[start]]
            while arcs[cycle[-1]][0] != start:
                cycle.append(came[arcs[cycle[-1]][0]])
            if best is None or len(cycle) < len(best):
                best = cycle
    return sorted(best) if best else None


def disjoint_cycles(arcs: Dict[int, Arc], gone: Set[int]) -> int:
    """How many cycles with no arc in common a greedy pass finds. Each needs a
    removed arc of its own, so no set is smaller."""
    gone, count = set(gone), 0
    while (cycle := shortest_cycle(arcs, gone)) is not None:
        gone.update(cycle)
        count += 1
    return count


class OutOfSteps(Exception):
    pass


def smallest_sets(arcs: Dict[int, Arc], max_steps: int, first: List[int]) -> Tuple[List[List[int]], int, bool, int]:
    """Every smallest set of arcs whose removal leaves no cycle: (sets, lower
    bound, finished, steps). Tries size after size from the bound up. Some arc
    of each cycle has to go, so it takes the arcs of a shortest one in turn; an
    arc passed over is kept from there on, so no set is found twice.
    The limit is on steps and not on time, so that a run can be repeated."""
    steps = 0

    def search(gone: FrozenSet[int], kept: FrozenSet[int], left: int) -> Iterator[List[int]]:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            raise OutOfSteps
        cycle = shortest_cycle(arcs, set(gone))
        if cycle is None:
            yield sorted(gone)
            return
        if left == 0 or disjoint_cycles(arcs, set(gone)) > left:
            return
        for k in cycle:
            if k not in kept:
                yield from search(gone | {k}, kept, left - 1)
                kept = kept | {k}

    size = disjoint_cycles(arcs, set())
    try:
        while not (found := sorted(search(frozenset(), frozenset(), size))):
            size += 1
    except OutOfSteps:
        return [first], size, False, steps
    return found, size, True, steps


def back_arcs(arcs: Dict[int, Arc]) -> List[int]:
    """The plain way: go down depth first, lowest node and first link first,
    and take out each arc that leads back to a node still being gone through.
    No cycle is left, but the set need not be small: the order decides."""
    out: Dict[int, List[int]] = defaultdict(list)
    for k, (p, _) in arcs.items():
        out[p].append(k)
    state: Dict[int, int] = {}                         # 1 on the path, 2 done
    removed = []
    for root in sorted(out):
        if root in state:
            continue
        state[root], path = 1, [(root, iter(out[root]))]
        while path:
            v, rest = path[-1]
            for k in rest:
                c = arcs[k][1]
                if state.get(c) == 1:
                    removed.append(k)
                elif c not in state:
                    state[c] = 1
                    path.append((c, iter(out.get(c, ()))))
                    break
            else:
                state[v] = 2
                path.pop()
    return sorted(removed)


def cuts(n: int, arcs: Sequence[Arc], max_steps: int = 200_000) -> List[Cut]:
    """The smallest cut of each component that has a cycle."""
    out = []
    for nodes, own in cyclic_parts(n, arcs):
        sets, lower, finished, steps = smallest_sets(own, max_steps, back_arcs(own))
        out.append(Cut(nodes, len(own), sets[0], lower, disjoint_cycles(own, set()),
                       sets if finished else None, steps))
    return out


def dfs_cut(n: int, arcs: Sequence[Arc]) -> List[int]:
    """``back_arcs`` of each component, together."""
    return sorted(k for _, own in cyclic_parts(n, arcs) for k in back_arcs(own))


def spans_without(n: int, arcs: Sequence[Arc], gone: Sequence[int]) -> List[int]:
    """The spans once those links are out. Without cycles every component is one
    node, so none tie for being on a cycle together."""
    left, down = set(gone), defaultdict(list)
    for k, (p, c) in enumerate(arcs):
        if k not in left:
            down[p].append(c)
    return D.spans(n, down)

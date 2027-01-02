# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Run a sweep exported by ``ptx_closure_sweep.pl``: a tabled closure counted
for every node at once (docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md).

The Prolog side turns the clauses into two lists of typed ops: one for a link
of the base clause (``seed``), one for a finished row (``visit``). This module
supplies what no clause says: how the graph is laid out, when a row is
finished, and how the columns are split.

* ``Layout``: loops collapsed, rows by level, a column per node.
* ``emit_sweep_ptx``: the two lists as one kernel. Each thread block has its
  own 256 columns and goes through all the levels for them.
* ``simulate``: the same two lists on NumPy arrays. ``SweepOp``: on the card.

A pick goes on from there (section 8): for every node, the linked node with the
smallest count. ``Gather`` is its layout, and ``emit_pick_ptx``, ``simulate_pick``
and ``PickOp`` do for its list of ops what the three above do for a sweep's.

Preparation and simulation need NumPy only, the two on the card cuda-python too.
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .ptx_codegen import DEFAULT_PTX_VERSION, DEFAULT_TARGET

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "ptx_sweep.pl"
KERNEL_NAME = "closure_sweep"
PICK_NAME = "closure_pick"
LANES = 4                                # u64 words of a row that one thread holds
SLICE = 64 * LANES                       # columns of one thread block
ROW_BYTES = 8 * LANES                    # of one slice
THREADS = 256                            # in a thread block
NO_ROW = 0xFFFFFFFF                      # not a row, and not an answer of a pick
MAX_ITEMS = 2 ** 31 - 1 - THREADS        # list positions are stepped in u32
# The one sweep there is so far. The simulator and the printer go by these ops,
# and take no others: an order or a register of its own could mean two things.
SEED = [["or_bit"]]
VISIT = [["ld", "v"], ["skip_if_zero", "v"], ["popc", "n", "v"], ["add_count", "n"], ["clear"], ["push_or", "v"]]


class Refused(ValueError):
    """The program isn't one that the sweep lowering takes."""


# --------------------------------------------------------------------------
# Prolog side
# --------------------------------------------------------------------------
def _swipl(command: str, request: Mapping[str, Any]) -> Dict[str, Any]:
    swipl = shutil.which("swipl")
    if swipl is None:
        raise RuntimeError("the sweep lowering needs swipl on PATH")
    done = subprocess.run([swipl, str(SCRIPT), command], input=json.dumps(request),
                          capture_output=True, text=True, cwd=str(REPO_ROOT))
    if done.returncode != 0:
        raise RuntimeError(f"ptx_sweep.pl {command} failed: {done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def lower(program: Sequence[str], predicate: str, *, program_text: str = "",
          count: str = "exact") -> Dict[str, Any]:
    """The sweep of ``ptx_closure_sweep/4``; raises ``Refused`` with the reason."""
    out = _swipl("lower", {"program": [str(p) for p in program], "program_text": program_text,
                           "predicate": predicate, "count": count})
    if "refused" in out:
        raise Refused(out["refused"])
    return out


def lower_pick(program: Sequence[str], predicate: str, *, program_text: str = "") -> Dict[str, Any]:
    """The pick of ``ptx_closure_pick/3``, its sweep included; raises ``Refused``."""
    out = _swipl("pick", {"program": [str(p) for p in program], "program_text": program_text,
                          "predicate": predicate})
    if "refused" in out:
        raise Refused(out["refused"])
    return out


def oracle(program: Sequence[str], predicate: str, facts: str, nodes: int, *,
           program_text: str = "") -> List[Optional[int]]:
    """The program's own answers for the nodes 1..nodes, run by SWI-Prolog; None for no answer."""
    return _swipl("oracle", {"program": [str(p) for p in program], "program_text": program_text,
                             "predicate": predicate, "facts": facts, "nodes": nodes})["counts"]


# --------------------------------------------------------------------------
# The graph
# --------------------------------------------------------------------------
def _unique(x: np.ndarray) -> np.ndarray:
    """``np.unique``, whose hashing takes 25 seconds of a layout of 10 million links."""
    x = np.sort(x)
    return x[np.concatenate([[True], x[1:] != x[:-1]])] if len(x) else x


def _csr(n: int, key: np.ndarray, val: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``val`` grouped by ``key`` in 0..n-1, each group in the order given."""
    at = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(key, minlength=n), out=at[1:])
    return at, val[np.argsort(key, kind="stable")]


def _spread(at: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The positions of all items of ``rows`` in a CSR, and how many each has."""
    size = at[rows + 1] - at[rows]
    end = np.cumsum(size)
    total = int(end[-1]) if len(end) else 0
    return np.arange(total) + np.repeat(at[rows] - (end - size), size), size


def _peel(n: int, a: np.ndarray, b: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Drop the nodes with no link ``a -> b`` to a node that is still there,
    over and over. What stays leads to a loop."""
    keep = alive[a] & alive[b]
    a, b = a[keep], b[keep]
    left = np.bincount(a, minlength=n)
    at, back = _csr(n, b, a)
    alive = alive.copy()
    front = np.flatnonzero(alive & (left == 0))
    while len(front):
        alive[front] = False
        hit = back[_spread(at, front)[0]]
        np.subtract.at(left, hit, 1)
        hit = _unique(hit)
        front = hit[(left[hit] == 0) & alive[hit]]
    return alive


def _tarjan(nodes: np.ndarray, at: List[int], to: List[int]) -> List[List[int]]:
    index: Dict[int, int] = {}
    low: Dict[int, int] = {}
    stack: List[int] = []
    on = set()
    out = []
    for root in nodes.tolist():
        if root in index:
            continue
        work = [[root, at[root]]]
        index[root] = low[root] = len(index)
        stack.append(root)
        on.add(root)
        while work:
            v, i = work[-1]
            if i < at[v + 1]:
                work[-1][1] += 1
                w = to[i]
                if w not in index:
                    index[w] = low[w] = len(index)
                    stack.append(w)
                    on.add(w)
                    work.append([w, at[w]])
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while not comp or comp[-1] != v:
                    comp.append(stack.pop())
                    on.discard(comp[-1])
                out.append(comp)
    return out


def components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A number 0.. per node, the same for nodes that reach each other. Only
    what lies between loops goes through Tarjan; the rest is peeled off."""
    core = _peel(n, b, a, _peel(n, a, b, np.ones(n, bool)))
    label = np.arange(n)
    keep = core[a] & core[b]
    at, to = _csr(n, a[keep], b[keep])
    for comp in _tarjan(np.flatnonzero(core), at.tolist(), to.tolist()):
        label[comp] = min(comp)
    return np.unique(label, return_inverse=True)[1]


class Launch(NamedTuple):
    """What one launch goes through: ``slices`` thread blocks from ``column`` on."""
    column: int
    slices: int
    seeds: np.ndarray                    # u32[slices + 1], into the layout's seeds
    rows: np.ndarray                     # u32, the rows it may touch, by level
    levels: np.ndarray                   # u32, where each level starts in rows, and the end


class Layout:
    """The graph as the kernel reads it. ``node -> next`` links, nodes 0..n-1.

    Components are collapsed. A component with a link out has a row of bits, a
    column for each *node* below it. ``level`` is a row's longest way down, so
    a link goes from a level to a strictly higher one. The members of a loop
    must reach its parents but not its own count: a row of its own at level 0
    holds them, which ``component`` counts never read.

    With ``wanted``, some of the nodes, only those have a column: a count is of
    the wanted nodes below. ``n`` stays the number of nodes, ``columns`` is that
    of the columns, and ``column`` is NO_ROW for a node without one.
    """

    def __init__(self, n: int, node: np.ndarray, nxt: np.ndarray, wanted: Optional[np.ndarray] = None) -> None:
        self.seconds: Dict[str, float] = {}
        t = time.perf_counter()
        node, nxt = self._given(n, node, nxt)
        self.n = n
        links = _unique(node * n + nxt) if n else node
        node, nxt = (links // n, links % n) if n else (node, nxt)
        self.links = len(node)
        itself = node == nxt
        comp = components(n, node[~itself], nxt[~itself])
        m = self.comps = int(comp.max()) + 1 if n else 0
        size = np.bincount(comp, minlength=m)
        self.cyclic = size > 1
        self.cyclic[comp[node[itself]]] = True
        self.size, self.comp = size, comp
        between = _unique((comp[node] * m + comp[nxt])[comp[node] != comp[nxt]])
        up, down = (between // m, between % m) if m else (between, between)   # a link up -> down
        t = self._lap("loops", t)

        level = self._levels(m, up, down)
        t = self._lap("levels", t)
        first = self._columns(m, up, down, level, size)
        self.column = np.empty(n, np.int64)                  # of a node
        by_comp = np.argsort(comp, kind="stable")
        start = np.cumsum(size) - size
        self.column[by_comp] = np.repeat(first - start, size) + np.arange(n)
        t = self._lap("columns", t)

        inner = np.flatnonzero(level > 0)
        inner = inner[np.lexsort((first[inner], level[inner]))]
        loops = _unique(down[size[down] > 1])              # loops with a parent outside
        self.rows = len(loops) + len(inner)
        self.row = np.full(m, NO_ROW, np.int64)              # of a component's count
        self.row[inner] = np.arange(len(loops), self.rows)
        members = np.full(m, NO_ROW, np.int64)               # of a loop's members
        members[loops] = np.arange(len(loops))
        self.level = np.concatenate([np.zeros(len(loops), np.int64), level[inner]])

        # the recursive clause: a finished row goes to these rows
        has, loop = self.row[down] != NO_ROW, size[down] > 1
        a = np.concatenate([self.row[down[has]], members[down[loop]]])
        b = np.concatenate([self.row[up[has]], self.row[up[loop]]])
        self.push_at, self.push = _csr(self.rows, a, b)
        # the base clause: these bits are set, by column
        inside = np.repeat(np.arange(len(loops)), size[loops])
        offset = np.arange(len(inside)) - np.repeat(np.cumsum(size[loops]) - size[loops], size[loops])
        seed_row = np.concatenate([self.row[up[~loop]], inside])
        seed_col = np.concatenate([first[down[~loop]], first[loops][inside] + offset])
        self.columns = n
        if wanted is not None:
            seed_row, seed_col = self._narrow(np.asarray(wanted), seed_row, seed_col)
        order = np.lexsort((seed_row, seed_col))
        self.seed_row, self.seed_col = seed_row[order], seed_col[order]
        self.first_row = np.searchsorted(self.level, np.arange(self.level[-1] + 2 if self.rows else 1))
        self._lap("rows", t)
        self.check()

    @staticmethod
    def _given(n: int, node: np.ndarray, nxt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        node, nxt = np.asarray(node), np.asarray(nxt)
        if not 0 <= n <= MAX_ITEMS or max(node.size, nxt.size) > MAX_ITEMS:
            raise ValueError("the graph is too large for 32-bit positions")
        if node.ndim != 1 or node.shape != nxt.shape or (node.size and {node.dtype.kind, nxt.dtype.kind} - set("iu")):
            raise ValueError("links are two columns of whole numbers, as long as each other")
        node, nxt = node.astype(np.int64), nxt.astype(np.int64)
        if len(node) and (min(node.min(), nxt.min()) < 0 or max(node.max(), nxt.max()) >= n):
            raise ValueError("a link names a node that isn't one of 1..nodes")
        return node, nxt

    def _narrow(self, wanted: np.ndarray, seed_row: np.ndarray, seed_col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Columns for the wanted nodes only, side by side in the order they had."""
        if wanted.ndim != 1 or (wanted.size and (wanted.dtype.kind not in "iu" or wanted.min() < 0 or
                                                 wanted.max() >= self.n or len(_unique(wanted)) != len(wanted))):
            raise ValueError("the wanted nodes are some of 0..n-1, each once")
        keep = np.zeros(self.n, bool)
        keep[self.column[wanted]] = True
        narrow = np.where(keep, np.cumsum(keep) - 1, NO_ROW)
        self.column, self.columns = narrow[self.column], len(wanted)
        here = keep[seed_col]
        return seed_row[here], narrow[seed_col[here]]

    def _lap(self, name: str, since: float) -> float:
        now = time.perf_counter()
        self.seconds[name] = now - since
        return now

    @staticmethod
    def _levels(m: int, up: np.ndarray, down: np.ndarray) -> np.ndarray:
        """The longest way down from each component."""
        level = np.zeros(m, np.int64)
        left = np.bincount(up, minlength=m)
        at, back = _csr(m, down, up)
        front, k, done = np.flatnonzero(left == 0), 0, 0
        while len(front):
            level[front] = k
            done += len(front)
            hit = back[_spread(at, front)[0]]
            np.subtract.at(left, hit, 1)
            hit = _unique(hit)
            front, k = hit[left[hit] == 0], k + 1
        if done != m:
            raise AssertionError("the collapsed graph still has a loop")
        return level

    @staticmethod
    def _columns(m: int, up: np.ndarray, down: np.ndarray, level: np.ndarray,
                 size: np.ndarray) -> np.ndarray:
        """A component's first column. Each hangs under its lowest parent, and
        what hangs together sits side by side, so few rows have bits in a slice.
        The counts don't depend on it."""
        under = np.full(m, -1, np.int64)
        order = np.lexsort((up, level[up], down))
        d = down[order]
        lead = np.ones(len(d), bool)
        lead[1:] = d[1:] != d[:-1]
        under[d[lead]] = up[order][lead]
        total = size.astype(np.int64)
        by_level = np.argsort(level, kind="stable")
        cut = np.searchsorted(level[by_level], np.arange((level.max() if m else 0) + 2))
        for k in range(len(cut) - 1):
            c = by_level[cut[k]:cut[k + 1]]
            c = c[under[c] >= 0]
            np.add.at(total, under[c], total[c])
        sibs = np.lexsort((np.arange(m), under))             # those with no parent first
        run = np.cumsum(total[sibs]) - total[sibs]
        lead = np.ones(m, bool)
        lead[1:] = under[sibs][1:] != under[sibs][:-1]
        base = run[lead][np.cumsum(lead) - 1] if m else run
        before = np.empty(m, np.int64)
        before[sibs] = run - base
        first = np.zeros(m, np.int64)
        for k in range(len(cut) - 2, -1, -1):                # parents before children
            c = by_level[cut[k]:cut[k + 1]]
            top = under[c] < 0
            first[c] = before[c] + np.where(top, 0, first[under[c]] + size[under[c]])
        return first

    def check(self) -> None:
        """What the kernel takes for granted."""
        if max(self.rows, len(self.push), len(self.seed_row)) > MAX_ITEMS:
            raise ValueError("the graph is too large for 32-bit positions")
        if (np.diff(self.level) < 0).any():
            raise AssertionError("rows aren't in level order")
        source = np.repeat(np.arange(self.rows), np.diff(self.push_at))
        if (self.level[self.push] <= self.level[source]).any():
            raise AssertionError("a push doesn't go to a higher level")
        if len(self.seed_col) and (self.seed_col.min() < 0 or self.seed_col.max() >= self.columns
                                   or self.seed_row.max() >= self.rows):
            raise AssertionError("a seed lies outside the rows and columns")
        if not np.array_equal(np.sort(self.column[self.column != NO_ROW]), np.arange(self.columns)):
            raise AssertionError("two nodes share a column")

    @property
    def slices(self) -> int:
        return -(-self.columns // SLICE)

    def launches(self, slices: int) -> Iterator[Launch]:
        """The columns in groups of ``slices`` slices. The rows a group may touch
        are worked out exactly, by the same sweep with a column per group."""
        if slices < 1:
            raise ValueError("a launch has at least one slice")
        t = time.perf_counter()
        width = slices * SLICE
        groups = -(-self.columns // width)
        touched = np.zeros(((groups + 63) // 64, self.rows), np.uint64)
        group = self.seed_col // width
        for w, bits in enumerate(touched):
            s = group // 64 == w
            np.bitwise_or.at(bits, self.seed_row[s], np.uint64(1) << (group[s] % 64).astype(np.uint64))
            for k in range(len(self.first_row) - 1):
                lo, hi = self.first_row[k], self.first_row[k + 1]
                a, b = self.push_at[lo], self.push_at[hi]
                np.bitwise_or.at(bits, self.push[a:b], np.repeat(bits[lo:hi], np.diff(self.push_at[lo:hi + 1])))
        self.seconds["touched"] = time.perf_counter() - t
        for g in range(groups):
            rows = np.flatnonzero(touched[g // 64] >> np.uint64(g % 64) & np.uint64(1))
            if not len(rows):
                continue
            here = min(slices, self.slices - g * slices)
            edges = g * width + np.arange(here + 1) * SLICE
            at = _unique(np.searchsorted(rows, self.first_row))    # levels with none of them left out
            launch = Launch(g * width, here, np.searchsorted(self.seed_col, edges), rows, at)
            self.check_launch(launch)
            yield launch

    def check_launch(self, launch: Launch) -> None:
        """Each row once, a level at a time, and every row that gets a bit."""
        rows, at = launch.rows, launch.levels
        inside = np.zeros(self.rows, bool)
        inside[rows] = True
        if (np.diff(rows) <= 0).any() or at[0] != 0 or at[-1] != len(rows):
            raise AssertionError("a launch visits a row twice or leaves one out")
        level = self.level[rows]
        if (level[at[:-1]] != level[at[1:] - 1]).any():
            raise AssertionError("a launch mixes two levels")
        seeds = slice(launch.seeds[0], launch.seeds[-1])
        if not inside[self.seed_row[seeds]].all() or not inside[self.push[_spread(self.push_at, rows)[0]]].all():
            raise AssertionError("a launch leaves out a row that gets a bit")

    def answers(self, counts: np.ndarray, own_loop: str) -> np.ndarray:
        """The count of every node, from the count of every row."""
        per = np.zeros(self.comps, np.int64)
        inner = self.row != NO_ROW
        per[inner] = counts[self.row[inner]]
        if own_loop == "included":           # a node on a loop, or linked to itself, is below itself
            per += np.where(self.cyclic, np.bincount(self.comp[self.column != NO_ROW], minlength=self.comps), 0)
        return per[self.comp]


class Gather:
    """What a pick reads, next to the counts that its sweep leaves on the card.

    ``facts`` are the table's rows as Prolog has them: nodes 1..n, in order, a
    repeated fact as often as it is given. SWI counts a repeat in ``children/2``
    and goes over it in ``closest/2``, so both keep it; only the sweep's own
    ``Layout`` drops it. Inside, nodes are 0..n-1. ``native`` prepares both in
    C++ (sweep_layout.py), with the same arrays.
    """

    def __init__(self, pick: Mapping[str, Any], n: int, facts: np.ndarray, *, native: Any = None) -> None:
        sweep, facts = pick["sweep"], np.asarray(facts)
        if sweep["own_loop"] != "excluded" or sweep["table"] != pick["table"]:
            raise ValueError("the sweep isn't one that this pick can read")
        if facts.ndim != 2 or facts.shape[1] != int(pick["table"].rpartition("/")[2]) or facts.dtype.kind not in "iu":
            raise ValueError(f"the facts aren't the rows of {pick['table']}")

        def column(k: int) -> np.ndarray:
            return facts[:, k - 1].astype(np.int64) - 1

        self.n = n
        self.layout = (native.layout if native else Layout)(n, column(sweep["node"]), column(sweep["next"]))
        t = time.perf_counter()
        asker, offered = column(pick["asker"]), column(pick["offered"])
        counted = column(pick["degree"]) if pick["degree"] else asker[:0]
        for c in (asker, offered, counted):
            if len(c) and not 0 <= c.min() <= c.max() < n:
                raise ValueError("a fact names a node that isn't one of 1..nodes")
        self.at, self.to = (native.csr if native else _csr)(n, asker, offered)
        self.degree = np.bincount(counted, minlength=n)
        self.row_of = self.layout.row[self.layout.comp]      # a node's count, by way of its component
        self.check()
        self.seconds = time.perf_counter() - t

    def check(self) -> None:
        """What the kernel takes for granted."""
        if len(self.to) > MAX_ITEMS:
            raise ValueError("the graph is too large for 32-bit positions")
        if len(self.at) != self.n + 1 or self.at[0] != 0 or self.at[-1] != len(self.to) or (np.diff(self.at) < 0).any():
            raise AssertionError("the links aren't grouped by node")
        if len(self.to) and not 0 <= self.to.min() <= self.to.max() < self.n:
            raise AssertionError("a link goes to no node")
        real = self.row_of[self.row_of != NO_ROW]
        if len(self.row_of) != self.n or (len(real) and not 0 <= real.min() <= real.max() < self.layout.rows):
            raise AssertionError("a node's row isn't one")
        if (self.layout.level[real] == 0).any():
            raise AssertionError("a node reads the row of a loop's members")


# --------------------------------------------------------------------------
# The ops: one simulator, one printer
# --------------------------------------------------------------------------
def _ops(sweep: Mapping[str, Any]) -> Tuple[List[List[str]], List[List[str]]]:
    seed, visit = sweep["seed"], sweep["visit"]
    if seed != SEED or visit != VISIT:
        raise ValueError(f"not a sweep that is known here: seed {seed}, visit {visit}")
    return seed, visit


def _popcount(x: np.ndarray) -> np.ndarray:
    """The bits set in each row's words."""
    if hasattr(np, "bitwise_count"):                         # NumPy 2
        return np.bitwise_count(x).sum((1, 2), dtype=np.uint32)
    return np.unpackbits(x.view(np.uint8), axis=-1).sum((1, 2), dtype=np.uint32)


def simulate(sweep: Mapping[str, Any], layout: Layout, slices: int = 8,
             seen: Optional[Dict[str, int]] = None) -> np.ndarray:
    """The count of every row, by the ops of ``sweep`` over the launches.
    ``seen`` gets the visits, a row once per slice, and those with any bit."""
    seen = {} if seen is None else seen
    seen.update(visits=0, visits_with_bits=0)
    seed, visit = _ops(sweep)
    counts = np.zeros(layout.rows, np.uint32)
    state = np.zeros((layout.rows, slices, LANES), np.uint64)
    for launch in layout.launches(slices):
        s = slice(launch.seeds[0], launch.seeds[-1])
        col = layout.seed_col[s] - launch.column
        for _op in seed:
            np.bitwise_or.at(state, (layout.seed_row[s], col // SLICE, col % SLICE // 64),
                             np.uint64(1) << (col % 64).astype(np.uint64))
        for lo, hi in zip(launch.levels[:-1], launch.levels[1:]):
            rows, regs = launch.rows[lo:hi], {}
            for op, *arg in visit:
                if op == "ld":
                    regs[arg[0]] = state[rows]
                    seen["visits"] += len(rows) * launch.slices
                    seen["visits_with_bits"] += int(regs[arg[0]].any(axis=2).sum())
                elif op == "popc":
                    regs[arg[0]] = _popcount(regs[arg[1]])
                elif op == "add_count":
                    counts[rows] += regs[arg[0]]
                elif op == "clear":
                    state[rows] = 0
                elif op == "push_or":
                    at, size = _spread(layout.push_at, rows)
                    np.bitwise_or.at(state, layout.push[at], np.repeat(regs[arg[0]], size, axis=0))
        if state.any():
            raise AssertionError("a launch left bits behind")
    return counts


PARAMS = (("state", "u64"), ("counts", "u64"), ("push_at", "u64"), ("push", "u64"),
          ("seed_row", "u64"), ("seed_col", "u64"), ("seeds", "u64"), ("rows", "u64"),
          ("levels", "u64"), ("n_levels", "u32"), ("column", "u32"), ("stride", "u32"))


def emit_sweep_ptx(sweep: Mapping[str, Any], *, target: str = DEFAULT_TARGET,
                   ptx_version: str = DEFAULT_PTX_VERSION, kernel_name: str = KERNEL_NAME) -> str:
    """The sweep as a kernel; launch one block of ``THREADS`` threads per slice.

    ``state`` is u64[rows][stride][LANES], all 0 before and after, ``counts``
    u32[rows], the rest are the arrays of ``Layout`` and ``Launch`` as u32.
    Thread block ``c`` owns ``state[*][c][*]``. Its barriers are the only order:

    * the seeds and the pushes OR into rows of a later level, atomically;
    * a row is read and cleared by one thread, after the barrier that ends the
      levels below it, and nothing touches it again.

    ``counts`` is shared by the blocks, so its adds are atomic for the device.
    """
    seed, visit = _ops(sweep)
    v = [f"%v{i}" for i in range(LANES)]

    def row_address(out: str, row: str) -> List[str]:
        return [f"    mul.wide.u32 %off, {row}, %rowbytes;", f"    add.u64 {out}, %state, %off;"]

    def visit_op(op: str) -> List[str]:
        if op == "ld":
            return [f"    ld.global.v2.u64 {{{v[i]}, {v[i + 1]}}}, [%here+{8 * i}];" for i in range(0, LANES, 2)]
        if op == "skip_if_zero":
            return [f"    or.b64 %any, {v[0]}, {v[1]};", *[f"    or.b64 %any, %any, {x};" for x in v[2:]],
                    "    setp.eq.s64 %p, %any, 0;", "    @%p bra $ROW;"]
        if op == "popc":
            return [f"    popc.b64 %n, {v[0]};",
                    *[line for x in v[1:] for line in (f"    popc.b64 %one, {x};", "    add.u32 %n, %n, %one;")]]
        if op == "add_count":
            return ["    mul.wide.u32 %off, %row, 4;", "    add.u64 %at, %counts, %off;",
                    "    red.relaxed.gpu.global.add.u32 [%at], %n;"]
        if op == "clear":
            return [f"    st.global.v2.u64 [%here+{8 * i}], {{%zero, %zero}};" for i in range(0, LANES, 2)]
        assert op == "push_or"
        return [
            "    mul.wide.u32 %off, %row, 4;",
            "    add.u64 %at, %push_at, %off;",
            "    ld.global.u32 %e, [%at];",
            "    ld.global.u32 %end, [%at+4];",
            *[f"    setp.ne.s64 %has{i}, {x}, 0;" for i, x in enumerate(v)],
            "$PUSH:",
            "    setp.ge.u32 %p, %e, %end;",
            "    @%p bra $PUSHED;",
            "    mul.wide.u32 %off, %e, 4;",
            "    add.u64 %at, %push, %off;",
            "    ld.global.u32 %to, [%at];",
            *row_address("%there", "%to"),
            *[f"    @%has{i} red.relaxed.gpu.global.or.b64 [%there+{8 * i}], {x};" for i, x in enumerate(v)],
            "    add.u32 %e, %e, 1;",
            "    bra $PUSH;",
            "$PUSHED:",
        ]

    pointers = [name for name, ty in PARAMS if ty == "u64"]
    lines = [
        f".version {ptx_version}",
        f".target {target}",
        ".address_size 64",
        "",
        f"// {sweep['predicate']}: a sweep over {sweep['closure']} of {sweep['table']}",
        f".visible .entry {kernel_name}(",
        *[f"    .param .{ty} p_{name}{',' if name != PARAMS[-1][0] else ''}" for name, ty in PARAMS],
        ")",
        "{",
        f"    .reg .u64 {', '.join('%' + p for p in pointers)};",
        "    .reg .u64 %here, %there, %at, %off, %any, %bit, %zero;",
        f"    .reg .u64 {', '.join(v)};",
        "    .reg .u32 %n_levels, %column, %rowbytes, %thread, %threads, %slice;",
        "    .reg .u32 %i, %last, %row, %col, %word, %level, %n, %one, %e, %end, %to;",
        f"    .reg .pred %p, {', '.join(f'%has{i}' for i in range(LANES))};",
        "",
        *[line for p in pointers for line in (f"    ld.param.u64 %{p}, [p_{p}];",
                                              f"    cvta.to.global.u64 %{p}, %{p};")],
        "    ld.param.u32 %n_levels, [p_n_levels];",
        "    ld.param.u32 %column, [p_column];",
        "    ld.param.u32 %rowbytes, [p_stride];",
        f"    mul.lo.u32 %rowbytes, %rowbytes, {ROW_BYTES};",
        "    mov.u32 %thread, %tid.x;",
        "    mov.u32 %threads, %ntid.x;",
        "    mov.u32 %slice, %ctaid.x;",
        "    mov.u64 %zero, 0;",
        "    // this block's slice: its first column and its words of row 0",
        f"    mul.lo.u32 %word, %slice, {SLICE};",
        "    add.u32 %column, %column, %word;",
        f"    mul.wide.u32 %off, %slice, {ROW_BYTES};",
        "    add.u64 %state, %state, %off;",
        "",
        "    // the base clause: a bit for each link",
        "    mul.wide.u32 %off, %slice, 4;",
        "    add.u64 %at, %seeds, %off;",
        "    ld.global.u32 %i, [%at];",
        "    ld.global.u32 %last, [%at+4];",
        "    add.u32 %i, %i, %thread;",
        "$SEED:",
        "    setp.ge.u32 %p, %i, %last;",
        "    @%p bra $SEEDED;",
        "    mul.wide.u32 %off, %i, 4;",
        "    add.u64 %at, %seed_row, %off;",
        "    ld.global.u32 %row, [%at];",
        "    add.u64 %at, %seed_col, %off;",
        "    ld.global.u32 %col, [%at];",
        "    sub.u32 %col, %col, %column;",
        *row_address("%there", "%row"),
        "    shr.u32 %word, %col, 6;",
        "    mul.wide.u32 %off, %word, 8;",
        "    add.u64 %there, %there, %off;",
        "    and.b32 %col, %col, 63;",
        "    mov.u64 %bit, 1;",
        "    shl.b64 %bit, %bit, %col;",
        *["    red.relaxed.gpu.global.or.b64 [%there], %bit;" for _op in seed],
        "    add.u32 %i, %i, %threads;",
        "    bra $SEED;",
        "$SEEDED:",
        "    mov.u32 %level, 0;",
        "",
        "    // a level at a time; every thread of the block meets every barrier",
        "$LEVEL:",
        "    bar.sync 0;",
        "    setp.ge.u32 %p, %level, %n_levels;",
        "    @%p bra $DONE;",
        "    mul.wide.u32 %off, %level, 4;",
        "    add.u64 %at, %levels, %off;",
        "    ld.global.u32 %i, [%at];",
        "    ld.global.u32 %last, [%at+4];",
        "    add.u32 %i, %i, %thread;",
        "    add.u32 %level, %level, 1;",
        "$ROW:",
        "    setp.ge.u32 %p, %i, %last;",
        "    @%p bra $LEVEL;",
        "    mul.wide.u32 %off, %i, 4;",
        "    add.u64 %at, %rows, %off;",
        "    ld.global.u32 %row, [%at];",
        "    add.u32 %i, %i, %threads;",
        *row_address("%here", "%row"),
        *[line for op in visit for line in [f"    // {' '.join(op)}"] + visit_op(op[0])],
        "    bra $ROW;",
        "$DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# A pick's ops
# --------------------------------------------------------------------------
OUTSIDE = {"ge": ("lt", np.less), "gt": ("le", np.less_equal), "le": ("gt", np.greater), "lt": ("ge", np.greater_equal)}


def _pick_ops(pick: Mapping[str, Any]) -> List[List[Any]]:
    """The ops of one link: counts into registers, limits on those, then the key."""
    ops, regs = pick["visit"], set()
    for i, op in enumerate(ops):
        if op[0] == "ld_count" and len(op) == 3 and op[1] == f"r{len(regs)}" and op[2] in ("degree", "closure"):
            regs.add(op[1])
        elif not (op[0] == "skip_unless" and len(op) == 4 and op[1] in OUTSIDE and op[2] in regs
                  and type(op[3]) is int and 0 <= op[3] < 2 ** 32) and \
                not (op[0] == "keep_min" and len(op) == 2 and op[1] in regs and i == len(ops) - 1):
            raise ValueError(f"not a pick that is known here: {op}")
    if not ops or ops[-1][0] != "keep_min":
        raise ValueError("a pick ends with keep_min")
    return ops


def simulate_pick(pick: Mapping[str, Any], gather: Gather, counts: np.ndarray) -> np.ndarray:
    """The answer of every node, 0 for none, from the count of every row."""
    def closure() -> np.ndarray:
        row = gather.row_of[gather.to]
        value = np.zeros(len(row), np.int64)
        value[row != NO_ROW] = counts[row[row != NO_ROW]]
        return value

    return pick_by_ops(pick, gather.n, np.repeat(np.arange(gather.n), np.diff(gather.at)), gather.to,
                       {"degree": lambda: gather.degree[gather.to], "closure": closure})


def pick_by_ops(pick: Mapping[str, Any], n: int, asker: np.ndarray, to: np.ndarray,
                load: Mapping[str, Callable[[], np.ndarray]]) -> np.ndarray:
    """The ops over all links ``asker -> to`` at once, in the order of each asker's own."""
    ops = _pick_ops(pick)
    here, regs = np.arange(len(asker)), {}                 # the links still in, in order
    for op, *arg in ops:
        if op == "ld_count":
            regs[arg[0]] = load[arg[1]]()
        elif op == "skip_unless":
            here = here[~OUTSIDE[arg[0]][1](regs[arg[1]][here], arg[2])]
    here = here[np.lexsort((here, regs[ops[-1][1]][here], asker[here]))]
    picks = np.zeros(n, np.uint32)
    who, first = np.unique(asker[here], return_index=True)
    picks[who] = to[here[first]] + 1
    return picks


PICK_PARAMS = (("at", "u64"), ("to", "u64"), ("degree", "u64"), ("row_of", "u64"), ("counts", "u64"),
               ("picks", "u64"), ("nodes", "u32"))
# The same pick over tables that change (ptx_sweep_diffs.py): a node's links are the
# ``used`` words from ``at``, gaps among them, and ``spans`` has every node's count.
LIVE_PICK_PARAMS = (("at", "u64"), ("used", "u64"), ("to", "u64"), ("degree", "u64"), ("spans", "u64"),
                    ("picks", "u64"), ("nodes", "u32"))


SOME_PICK_PARAMS = (*LIVE_PICK_PARAMS[:-1], ("index", "u64"), ("value", "u64"), ("items", "u32"))


def emit_pick_ptx(pick: Mapping[str, Any], *, target: str = DEFAULT_TARGET, live: bool = False, some: bool = False,
                  ptx_version: str = DEFAULT_PTX_VERSION, kernel_name: str = PICK_NAME) -> str:
    """The pick as a kernel: thread ``i`` of the launch answers for node ``i``.

    ``counts`` is the sweep's, read only. ``picks`` is u32[nodes], each written
    once, with the number 1.. of the node picked or 0. No thread writes what
    another touches. Counts and degrees are below 2^31, so the first link that
    gets as far as ``keep_min`` beats the key that a thread starts with.

    ``live`` is for ``LIVE_PICK_PARAMS``: a word NO_ROW in a node's links is a gap,
    and a count is read by the node itself, not by way of ``row_of``. With ``some`` too it is
    for ``SOME_PICK_PARAMS``: thread ``i`` answers for node ``index[i]``, and its answer goes into
    ``value[i]`` besides. No node comes twice in ``index``.
    """
    if some and not live:
        raise ValueError("a pick for some is over live tables")
    params = SOME_PICK_PARAMS if some else LIVE_PICK_PARAMS if live else PICK_PARAMS
    many = params[-1][0]
    ops = _pick_ops(pick)
    regs = [op[1] for op in ops if op[0] == "ld_count"]

    def load(out: str, table: str, index: str, plus: str = "") -> List[str]:
        return [f"    mul.wide.u32 %off, {index}, 4;", f"    add.u64 %here, %{table}, %off;",
                f"    ld.global.u32 {out}, [%here{plus}];"]

    def visit_op(op: str, *arg: Any) -> List[str]:
        if op == "ld_count" and arg[1] == "degree":
            return load(f"%{arg[0]}", "degree", "%p1")
        if op == "ld_count" and live:
            return load(f"%{arg[0]}", "spans", "%p1")
        if op == "ld_count":
            return [*load("%row", "row_of", "%p1"),
                    f"    mov.u32 %{arg[0]}, 0;",
                    f"    setp.eq.u32 %p, %row, {NO_ROW};",
                    f"    @%p bra $NONE_{arg[0]};",
                    *load(f"%{arg[0]}", "counts", "%row"),
                    f"$NONE_{arg[0]}:"]
        if op == "skip_unless":
            return [f"    setp.{OUTSIDE[arg[0]][0]}.u32 %p, %{arg[1]}, {arg[2]};", "    @%p bra $LINK;"]
        assert op == "keep_min"
        return [f"    setp.ge.u32 %p, %{arg[0]}, %least;", "    @%p bra $LINK;",
                f"    mov.u32 %least, %{arg[0]};", "    add.u32 %best, %p1, 1;"]

    pointers = [name for name, ty in params if ty == "u64"]
    return "\n".join([
        f".version {ptx_version}",
        f".target {target}",
        ".address_size 64",
        "",
        f"// {pick['predicate']}: a pick over {pick['table']} by the counts of {pick['sweep']['predicate']}",
        f".visible .entry {kernel_name}(",
        *[f"    .param .{ty} p_{name}{',' if name != params[-1][0] else ''}" for name, ty in params],
        ")",
        "{",
        f"    .reg .u64 {', '.join('%' + p for p in pointers)}, %here, %off;",
        f"    .reg .u32 %{many}, %node, %word, %e, %end, %p1, %row, %least, %best;",
        f"    .reg .u32 {', '.join('%' + x for x in regs)};",
        *(["    .reg .u64 %said;"] if some else []),
        "    .reg .pred %p;",
        "",
        *[line for p in pointers for line in (f"    ld.param.u64 %{p}, [p_{p}];",
                                              f"    cvta.to.global.u64 %{p}, %{p};")],
        f"    ld.param.u32 %{many}, [p_{many}];",
        "    mov.u32 %node, %ctaid.x;",
        "    mov.u32 %word, %ntid.x;",
        "    mul.lo.u32 %node, %node, %word;",
        "    mov.u32 %word, %tid.x;",
        "    add.u32 %node, %node, %word;",
        f"    setp.ge.u32 %p, %node, %{many};",
        "    @%p bra $DONE;",
        *(["    mul.wide.u32 %off, %node, 4;", "    add.u64 %said, %value, %off;", *load("%node", "index", "%node")] if some else []),
        *load("%e", "at", "%node"),
        *([*load("%end", "used", "%node"), "    add.u32 %end, %end, %e;"] if live else
          ["    ld.global.u32 %end, [%here+4];"]),
        f"    mov.u32 %least, {NO_ROW};",
        "    mov.u32 %best, 0;",
        "",
        "    // the node's links, in the order of the facts",
        "$LINK:",
        "    setp.ge.u32 %p, %e, %end;",
        "    @%p bra $ANSWER;",
        *load("%p1", "to", "%e"),
        "    add.u32 %e, %e, 1;",
        *(["    // a gap", f"    setp.eq.u32 %p, %p1, {NO_ROW};", "    @%p bra $LINK;"] if live else []),
        *[line for op in ops for line in [f"    // {' '.join(map(str, op))}"] + visit_op(*op)],
        "    bra $LINK;",
        "",
        "$ANSWER:",
        "    mul.wide.u32 %off, %node, 4;",
        "    add.u64 %here, %picks, %off;",
        "    st.global.u32 [%here], %best;",
        *(["    st.global.u32 [%said], %best;"] if some else []),
        "$DONE:",
        "    ret;",
        "}",
        "",
    ])


# --------------------------------------------------------------------------
# On the card
# --------------------------------------------------------------------------
class SweepOp:
    """The kernel with a layout on one CUDA device; ``run`` counts every row.

    It takes ``slices`` slices a launch, or as many of them as fit once
    ``spare`` bytes of the free memory are left alone. The buffers that the
    kernel writes have a margin on both sides, looked at after every run.
    """

    MARGIN = 4096
    MARK = 0xA5A5A5A5

    def __init__(self, sweep: Mapping[str, Any], layout: Layout, *, slices: int = 64,
                 spare: int = 2 ** 30, device: int = 0, target: str = DEFAULT_TARGET) -> None:
        from cuda.bindings import driver as cu

        self.cu, self.layout = cu, layout
        self.buffers: Dict[str, Tuple[int, int]] = {}
        self.seconds: Dict[str, float] = {}
        self.launch_ms: List[float] = []
        self._check(cu.cuInit(0))
        if slices < 1:
            raise ValueError("a launch has at least one slice")
        self.dev = self._check(cu.cuDeviceGet(device))
        self.ctx = self._check(cu.cuDevicePrimaryCtxRetain(self.dev))
        self.modules: List[Any] = []
        self.swept = False                                # the counts on the card are a whole sweep's
        try:
            self._check(cu.cuCtxSetCurrent(self.ctx))
            self.free = {"at first": self._free()}
            self.ptx = emit_sweep_ptx(sweep, target=target)
            t = time.perf_counter()
            self.fn = self._compile(self.ptx, KERNEL_NAME)
            self._more(target)
            self.seconds["compile"] = time.perf_counter() - t
            t = time.perf_counter()
            for name in ("push_at", "push", "seed_row", "seed_col"):
                self._put(name, getattr(layout, name))
            self._alloc("counts", 4 * layout.rows)
            self._alloc("rows", 4 * layout.rows)
            self._alloc("levels", 4 * len(layout.first_row))
            self._alloc("seeds", 4 * (min(slices, max(1, layout.slices)) + 1))
            self._more_buffers()
            # what is left now, with the kernel compiled and all else in place, is for the rows
            self.free["before the rows"] = free = self._free()
            fits = (free - spare - 2 ** 20) // max(1, layout.rows * ROW_BYTES)
            if fits < 1:
                raise MemoryError(f"{free:,} bytes free: not one slice of {layout.rows:,} rows fits")
            self.slices = int(min(slices, fits, max(1, layout.slices)))
            self._alloc("state", layout.rows * self.slices * ROW_BYTES)
            self._check(cu.cuCtxSynchronize())
            self.free["left"] = self._free()
            if self.free["left"] < spare:
                raise MemoryError(f"{self.free['left']:,} bytes are left free, under the {spare:,} to spare")
            self.seconds["upload"] = time.perf_counter() - t
        except BaseException:
            self.close()
            raise

    def _more(self, target: str) -> None:
        """Other kernels of the same op, compiled before the rows are sized."""

    def _more_buffers(self) -> None:
        """What those need on the card, likewise."""

    def _compile(self, ptx: str, name: str) -> Any:
        self.modules.append(self._check(self.cu.cuModuleLoadData(ptx.encode() + b"\0")))
        return self._check(self.cu.cuModuleGetFunction(self.modules[-1], name.encode()))

    def _launch(self, fn: Any, blocks: int, threads: int, params: Sequence[Tuple[str, str]],
                numbers: Sequence[int]) -> float:
        """One launch, waited for; its milliseconds. Buffers go by their names, then the numbers."""
        cu = self.cu
        values = (*(self._at(n) for n, ty in params if ty == "u64"), *(int(x) for x in numbers))
        types = tuple(ctypes.c_uint64 if ty == "u64" else ctypes.c_uint32 for _n, ty in params)
        t = time.perf_counter()
        self._check(cu.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, cu.CUstream(0), (values, types), 0))
        self._check(cu.cuCtxSynchronize())
        return 1e3 * (time.perf_counter() - t)

    def _check(self, result: Any) -> Any:
        if result[0] != self.cu.CUresult.CUDA_SUCCESS:
            _e, msg = self.cu.cuGetErrorString(result[0])
            raise RuntimeError(f"CUDA driver error {result[0]}: {msg}")
        return None if len(result) == 1 else result[1] if len(result) == 2 else result[1:]

    def _free(self) -> int:
        return int(self._check(self.cu.cuMemGetInfo())[0])

    def _alloc(self, name: str, size: int) -> int:
        """A buffer of whole u32 words, with its margins marked."""
        size = max(size, 4)
        base = int(self._check(self.cu.cuMemAlloc(size + 2 * self.MARGIN)))
        self.buffers[name] = (base, size)
        for at in (base, base + self.MARGIN + size):
            self._check(self.cu.cuMemsetD32(at, self.MARK, self.MARGIN // 4))
        return base + self.MARGIN

    def _at(self, name: str) -> int:
        return self.buffers[name][0] + self.MARGIN

    def _put(self, name: str, values: np.ndarray) -> None:
        host = np.ascontiguousarray(values, dtype=np.uint32)
        if name not in self.buffers:
            self._alloc(name, host.nbytes)
        if host.nbytes > self.buffers[name][1]:
            raise AssertionError(f"{name} doesn't fit its buffer")
        if host.nbytes:
            self._check(self.cu.cuMemcpyHtoD(self._at(name), host.ctypes.data, host.nbytes))

    def _get(self, at: int, words: int) -> np.ndarray:
        host = np.empty(words, np.uint32)
        if words:
            self._check(self.cu.cuMemcpyDtoH(host.ctypes.data, at, host.nbytes))
        return host

    def sweep(self, *, limit: Optional[float] = None) -> None:
        """Every row's count, left on the card. Stops between two launches after
        ``limit`` seconds; a launch that never ends has to be stopped from outside."""
        cu, layout = self.cu, self.layout
        self.swept = False
        self._check(cu.cuCtxSetCurrent(self.ctx))
        began = time.perf_counter()
        for name in ("state", "counts"):                      # once, not per launch
            self._check(cu.cuMemsetD32(self._at(name), 0, self.buffers[name][1] // 4))
        self._check(cu.cuCtxSynchronize())
        parts = {"clear": time.perf_counter() - began, "lists": 0.0, "send": 0.0}
        self.launch_ms = []
        launches = layout.launches(self.slices)
        while True:
            t = time.perf_counter()
            launch = next(launches, None)
            parts["lists"] += time.perf_counter() - t
            if launch is None:
                break
            t = time.perf_counter()
            self._put("rows", launch.rows)
            self._put("levels", launch.levels)
            self._put("seeds", launch.seeds)
            parts["send"] += time.perf_counter() - t
            self.launch_ms.append(self._launch(self.fn, launch.slices, THREADS, PARAMS,
                                               (len(launch.levels) - 1, launch.column, self.slices)))
            if limit is not None and time.perf_counter() - began > limit:
                raise TimeoutError(f"over {limit} seconds after {len(self.launch_ms)} launches")
        self.seconds.update(parts, launches=sum(self.launch_ms) / 1e3)
        self.seconds["sweep"] = time.perf_counter() - began
        self.check_margins()                                  # nothing is to read a damaged sweep
        self.swept = True

    def counts(self) -> np.ndarray:
        """The count of every row, read back from a whole sweep."""
        if not self.swept:
            raise RuntimeError("there are no counts of a whole sweep on the card")
        t = time.perf_counter()
        counts = self._get(self._at("counts"), self.layout.rows)
        self.seconds["read"] = time.perf_counter() - t
        return counts

    def run(self, *, limit: Optional[float] = None) -> np.ndarray:
        """The sweep, and the count of every row."""
        began = time.perf_counter()
        self.sweep(limit=limit)
        counts = self.counts()
        self.seconds["run"] = time.perf_counter() - began
        self.check_margins()
        return counts

    def check_margins(self) -> None:
        for name, (base, size) in self.buffers.items():
            for at in (base, base + self.MARGIN + size):
                if (self._get(at, self.MARGIN // 4) != self.MARK).any():
                    raise AssertionError(f"something wrote outside {name}")

    def state_is_clear(self) -> bool:
        """Whether the last launch left every row at 0, read back in parts."""
        size, step = self.buffers["state"][1] // 4, 2 ** 26
        return not any(self._get(self._at("state") + 4 * i, min(step, size - i)).any()
                       for i in range(0, size, step))

    def close(self) -> None:
        for base, _size in self.buffers.values():
            self.cu.cuMemFree(base)
        self.buffers.clear()
        while self.modules:
            self.cu.cuModuleUnload(self.modules.pop())
        if self.ctx is not None:
            self.cu.cuDevicePrimaryCtxRelease(self.dev)
            self.ctx = None


class PickOp(SweepOp):
    """A sweep and then a pick by its counts, which stay on the card."""

    def __init__(self, pick: Mapping[str, Any], gather: Gather, **how: Any) -> None:
        self.pick_of, self.gather, self.pick_ms = pick, gather, 0.0
        super().__init__(pick["sweep"], gather.layout, **how)

    def _more(self, target: str) -> None:
        self.pick_fn = self._compile(emit_pick_ptx(self.pick_of, target=target), PICK_NAME)

    def _more_buffers(self) -> None:
        for name in ("at", "to", "degree", "row_of"):
            self._put(name, getattr(self.gather, name))
        self._alloc("picks", 4 * self.gather.n)

    def pick(self) -> np.ndarray:
        """The answer of every node, 0 for none, from the counts of a whole sweep.
        It is read back, and stays on the card as ``picks`` too."""
        if not self.swept:
            raise RuntimeError("there are no counts of a whole sweep on the card")
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        n, t = self.gather.n, time.perf_counter()
        self._check(self.cu.cuMemsetD32(self._at("picks"), NO_ROW, self.buffers["picks"][1] // 4))
        self.pick_ms = self._launch(self.pick_fn, -(-n // THREADS), THREADS, PICK_PARAMS, (n,)) if n else 0.0
        picks = self._get(self._at("picks"), n)
        if (picks > n).any():                                 # NO_ROW too: the kernel writes every one
            raise AssertionError("a node has no answer written, or one that is no node")
        self.seconds["pick"] = time.perf_counter() - t
        return picks

    def run(self, *, limit: Optional[float] = None) -> np.ndarray:
        """Both, and the answer of every node. ``counts`` still reads the counts."""
        began = time.perf_counter()
        self.sweep(limit=limit)
        picks = self.pick()
        self.seconds["run"] = time.perf_counter() - began
        self.check_margins()
        return picks

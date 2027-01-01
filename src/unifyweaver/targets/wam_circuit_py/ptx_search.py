# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Run an update as its program says and its declaration places it
(docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md).

``plan`` reads both with ptx_closure_search.pl. A ``Plan`` is that, held to what
there is here to run it with. ``cpp`` prints the processor's loop bodies from the
ops, ptx_search.cpp goes around them, and ``HostOps`` is the library of both, with
sweep_layout.cpp in it. ``Live(..., native=HostOps(plan), plan=plan)`` of
ptx_sweep_diffs.py then goes by the plan: which method has an update, and on
which side. ``HostEngine`` has the pick's tables when that is the processor.

``simulate`` runs a search's ops one at a time, for the tests.
"""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from . import ptx_sweep as S
from . import ptx_sweep_diffs as D
from . import sweep_layout as N

TEMPLATE = Path(__file__).with_suffix(".cpp")
ABI = 1                                              # of a plan, and of the functions in ptx_search.cpp
MOST_COLUMNS = 1024

# What there is, as way/4 in ptx_closure_search.pl has it: role -> side -> methods
WAYS: Dict[str, Dict[str, Sequence[str]]] = {
    "after": {"cpu": ("rows",)}, "seed": {"cpu": ("rows",)}, "affected": {"cpu": ("search",)},
    "old": {"cpu": ("search", "sweep"), "gpu": ("sweep",)}, "new": {"cpu": ("search", "sweep"), "gpu": ("sweep",)},
    "lost": {"cpu": ("count",), "gpu": ("count",)}, "won": {"cpu": ("count",), "gpu": ("count",)},
    "predicate": {"cpu": ("add", "recount")}, "span": {"cpu": ("sweep",), "gpu": ("sweep",)},
    "pick": {"cpu": ("pick",), "gpu": ("pick",)}}
# What ``Live`` and its engines keep to, as contract/2 has it. A plan that asks for anything else isn't run.
CONTRACTS: Dict[str, Dict[str, str]] = {
    "table": {"form": "rows_or_words_u32", "version": "committed", "fails": "host_keeps_the_last"},
    "copy": {"form": "rows_or_words_u32", "version": "committed", "done": "waited_for", "fails": "copy_unusable"},
    "layout": {"form": "layout_u32", "version": "staged", "done": "waited_for", "fails": "copy_unusable"},
    "counts": {"form": "words_u32", "version": "staged", "done": "waited_for", "fails": "copy_unusable"},
    "answers": {"form": "words_u32", "version": "committed", "done": "waited_for", "fails": "copy_unusable"}}


def plan(program: Sequence[str], update: str, pick: str, build: str, *, program_text: str = "") -> "Plan":
    """The plan of ``ptx_update_plan/5``; raises ``S.Refused`` with the reason."""
    out = S._swipl("plan", {"program": [str(p) for p in program], "program_text": program_text, "predicate": update,
                            "pick": pick, "build": build})
    if "refused" in out:
        raise S.Refused(out["refused"])
    return Plan(out)


class Plan:
    """A plan that can be run here, or ``S.Refused``."""

    def __init__(self, plan: Mapping[str, Any]) -> None:
        def need(so: Any, what: str) -> None:
            if not so:
                raise S.Refused(f"a plan that can't be run here: {what}")
        need(plan.get("abi") == ABI, "another version of plans")
        self.build, self.update, self.pick, self.runs = (plan[k] for k in ("build", "update", "pick", "runs"))
        self.kept, self.crosses, self.sweep = plan["kept"], plan["crosses"], plan["update"]["sweep"]
        need(set(self.runs) == set(WAYS), "other parts than an update has")
        for role, run in self.runs.items():
            for name, *arg in run["methods"]:
                need(name in WAYS[role].get(run["side"], ()), f"{run['predicate']} by {name} on {run['side']}")
                need(not arg or (role in ("old", "new") and name == "search" and 1 <= arg[0] <= MOST_COLUMNS),
                     f"a limit of {arg} for {run['predicate']}")
        for kind, what in [("table", t) for t in self.kept] + [(c["kind"], c) for c in self.crosses]:
            need(all(what.get(k) == v for k, v in CONTRACTS[kind].items()), f"{kind} {what}")
        old, new = self.update["old"], self.update["new"]
        need(all(old[k] == new[k] for k in ("from", "to", "begin", "visit")), "two kinds of search, before and after")
        need(self.pick["sweep"] == self.sweep, "a pick of other counts")
        need(self.runs["old"]["methods"] == self.runs["new"]["methods"], "other methods before than after")
        self.recounts = ["recount"] in self.runs["predicate"]["methods"]
        self.sides = {run["side"] for run in self.runs.values()}
        need(self.side("pick") == "gpu" or self.sides == {"cpu"}, "a card without the pick's tables")

    def side(self, role: str) -> str:
        return self.runs[role]["side"]

    def method(self, columns: int) -> Optional[str]:
        """The first method for so many affected nodes, or None."""
        for name, *most in self.runs["old"]["methods"]:
            if not most or columns <= most[0]:
                return name
        return None

    @property
    def most(self) -> Optional[int]:
        """Over so many affected nodes there is no method; None if there always is one."""
        name, *most = self.runs["old"]["methods"][-1]
        return most[0] if most else None


# --------------------------------------------------------------------------
# The ops
# --------------------------------------------------------------------------
def simulate(search: Mapping[str, Any], n: int, links: Iterable[Tuple[int, int]], start: Sequence[int]) -> Dict[int, Set[int]]:
    """The columns of every node that gets any, by the ops. ``links`` are facts of ``search['links']``, nodes 0..n - 1;
    column j is that of ``start[j]``, or of all of them for a set."""
    to: List[List[int]] = [[] for _ in range(n)]
    for fact in links:
        to[fact[search["from"] - 1]].append(fact[search["to"] - 1])
    seen: Dict[int, Set[int]] = {}
    fresh: Dict[int, Set[int]] = {}
    front: List[int] = []

    def give(p: int, v: Set[int]) -> None:
        f = v - seen.setdefault(p, set())
        if f and not fresh.get(p):
            front.append(p)
        seen[p] |= f
        fresh.setdefault(p, set()).update(f)

    def run(ops: Sequence[Sequence[str]], x: int, regs: Dict[str, Set[int]]) -> None:
        for op, v in ops:
            if op == "give":
                give(x, regs[v])
            elif op == "take":
                regs[v] = fresh.pop(x)
            elif op == "send":
                for p in to[x]:
                    give(p, regs[v])
            else:
                raise ValueError(f"an unknown op: {op}")
    for j, x in enumerate(start):
        run(search["begin"], x, {"v": {0 if search["holds"] == "bit" else j}})
    while front:
        run(search["visit"], front.pop(0), {})
    return {x: s for x, s in seen.items() if s}


_SEARCH = {
    "give": "if (!s.give(x, {0})) return false;",
    "take": "const auto {0} = s.take(x);",
    "send": "if (!s.send(x, {0})) return false;",
}
_COUNT = {"popc": "u32 {0} = {1}.popc();", "less_own": "{0} -= own(s, x, {1}, many, cols);"}
_COMBINE = {"sub": "-1", "add": "1"}
_SEED = {"or_bit": "t.state[row].w[c / 64] |= u64(1) << (c % 64);"}
_VISIT = {
    "ld": "const Bits<LANES> {0} = t.state[row];",
    "skip_if_zero": "if (!{0}.any()) continue;",
    "popc": "const u32 {0} = {1}.popc();",
    "add_count": "t.counts[row] += {0};",
    "clear": "t.state[row] = Bits<LANES>();",
    "push_or": "for (u32 j = g.push_at[row]; j < g.push_at[row + 1]; j++) {{\n"
               "                for (int i = 0; i < LANES; i++) t.state[g.push[j]].w[i] |= {0}.w[i];\n"
               "                mark(g.push[j]);\n"
               "            }}",
}
_COMPARE = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_TABLES = {"degree": "degree", "closure": "spans"}


def _lines(table: Mapping[str, str], ops: Sequence[Sequence[Any]]) -> List[str]:
    return [table[op].format(*arg) for op, *arg in ops]


def _pick_line(op: str, *arg: Any) -> str:
    if op == "ld_count":
        return f"const u32 {arg[0]} = {_TABLES[arg[1]]}[p];"
    if op == "skip_unless":
        return f"if (!({arg[1]} {_COMPARE[arg[0]]} {int(arg[2])}u)) continue;"
    return f"if ({arg[0]} < least) {{ least = {arg[0]}; best = p + 1; }}"      # keep_min


def cpp(plan: Plan) -> str:
    """ptx_search.cpp with the loop bodies of this plan's ops in it."""
    u, sweep = plan.update, plan.sweep
    seed, visit = S._ops(sweep)
    parts = {
        "set.begin": _lines(_SEARCH, u["affected"]["begin"]), "set.visit": _lines(_SEARCH, u["affected"]["visit"]),
        "columns.begin": _lines(_SEARCH, u["old"]["begin"]), "columns.visit": _lines(_SEARCH, u["old"]["visit"]),
        "count": _lines(_COUNT, u["count"]),
        "combine": [f"if ((bad = count_side<W>({which}, scratch, many, cols, most, {_COMBINE[op]}, sums, work))) return bad;"
                    for op, which in u["combine"]],
        "sweep.seed": _lines(_SEED, seed), "sweep.visit": _lines(_VISIT, visit),
        "pick": [_pick_line(*op) for op in S._pick_ops(plan.pick)]}
    out = []
    for line in TEMPLATE.read_text().split("\n"):
        code, mark, name = line.partition("//@ ")
        out += [code + x for x in parts.pop(name)] if mark and not code.strip() else [line]
    if parts:
        raise AssertionError(f"ptx_search.cpp has no place for {sorted(parts)}")
    return "\n".join(out)


# --------------------------------------------------------------------------
# The library
# --------------------------------------------------------------------------
_P, _M, _U = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
_LINKS = (_U, N._i64, N._i64, _M, N._u32, _M, N._u32, N._u64, _M, N._u32)
_MADE = (ctypes.POINTER(_P), N._u64, N._u64)
TOO_MANY = 6
N.WRONG.update({7: "the scratch is in use by another call", 8: "a row or a link that can't be"})


class HostOps(N.Native):
    """The searches, the sweep and the pick of ``plan``, compiled, beside all that ``Native`` has.

    ``threads`` is for the sweep and the pick of all nodes. A search takes one."""

    SIGNATURES = {
        **N.SIGNATURES,
        "search_abi": (_U, ()),
        "search_open": (ctypes.c_int32, (_U, ctypes.POINTER(_P))),
        "search_close": (None, (_P,)),
        "search_clean": (ctypes.c_int32, (_P,)),
        "search_set": (ctypes.c_int32, (_P, *_LINKS, _M, N._u32, _M, _M, *_MADE)),
        "search_bits": (ctypes.c_int32, (_P, *_LINKS, _M, N._u32, _M, *_MADE)),
        "search_change": (ctypes.c_int32, (_P, *_LINKS, *_LINKS, _M, N._u32, _M, *_MADE)),
        "search_take": (ctypes.c_int32, (_P, N._u64, N._u32, N._i64, N._u64)),
        "search_free": (None, (_P,)),
        "search_sweep": (ctypes.c_int32, (*N._ROWS, _U, N._u32)),
        "search_pick": (ctypes.c_int32, (_U, N._u32, N._u32, _M, N._u32, N._u32, N._u32, _U, N._u32)),
    }

    def __init__(self, plan: Plan, *, threads: Optional[int] = None, flags: Sequence[str] = (*N.FLAGS, "-pthread"),
                 **how: Any) -> None:
        self.plan, self.printed = plan, cpp(plan)
        self.threads = min(threads or os.cpu_count() or 1, 256)
        super().__init__(flags=flags, more=self.printed, **how)
        if self.lib.search_abi() != ABI:
            raise N.Unavailable("the searches have another interface")

    def scratch(self, n: int) -> "Scratch":
        return Scratch(self, n)

    def sweep_rows(self, layout: N.NativeLayout) -> np.ndarray:
        """Every row's count, as an engine's ``sweep_rows``."""
        counts = np.zeros(layout.rows, np.uint32)
        N._ok(self.lib.search_sweep(*layout._rows(), self.threads, N._at(counts)))
        return counts

    def pick_all(self, tables: Mapping[str, np.ndarray]) -> np.ndarray:
        n, at = len(tables["at"]), {k: N._as_u32(t) for k, t in tables.items()}
        if any(len(at[k]) != n for k in ("used", "degree", "spans")):
            raise ValueError("not the tables of a pick")
        picks = np.empty(n, np.uint32)
        N._ok(self.lib.search_pick(n, N._at(at["at"]), N._at(at["used"]), len(at["to"]), N._at(at["to"]), N._at(at["degree"]),
                                   N._at(at["spans"]), self.threads, N._at(picks)))
        return picks


class Scratch:
    """What the searches of one ``Live`` work in, for one call at a time. Every call leaves it empty, however it ends."""

    def __init__(self, ops: HostOps, n: int) -> None:
        self.ops, self.n, self.at = ops, n, _P()
        N._ok(ops.lib.search_open(n, ctypes.byref(self.at)))

    def close(self) -> None:
        if self.at:
            self.ops.lib.search_close(self.at)
            self.at = _P()

    def __del__(self) -> None:
        if getattr(self, "at", None):
            self.close()

    def clean(self) -> bool:
        self._open()
        return bool(self.ops.lib.search_clean(self.at))

    def _open(self) -> None:
        if not self.at:
            raise ValueError("the scratch is closed")

    def _links(self, view: D.View) -> Tuple[List[Any], List[np.ndarray]]:
        """A table as the library takes it, and the arrays that have to outlive the call."""
        rows, lists = view.rows, view.lists
        at, used, to = rows.at, rows.used, rows.to
        if not (at.shape == used.shape == (self.n,) and at.dtype == used.dtype == np.int64 and to.dtype == np.uint32
                and to.ndim == 1 and all(x.flags.c_contiguous for x in (at, used, to)) and len(to) <= S.MAX_ITEMS):
            raise ValueError("not the rows of a table of these nodes")
        names = sorted(lists)
        new = [N._as_u32(lists[x]) for x in names]
        other = N._as_u32(np.array(names, np.int64))
        other_at, other_to = np.cumsum([0, *map(len, new)]).astype(np.uint64), np.concatenate([np.zeros(0, np.uint32), *new])
        keep = [at, used, to, other, other_at, other_to]
        return [self.n, N._at(at), N._at(used), len(to), N._at(to), len(other), N._at(other), N._at(other_at), len(other_to),
                N._at(other_to)], keep

    def _run(self, name: str, *args: Any) -> Tuple[int, Optional[Tuple[np.ndarray, ...]], int]:
        lib, made, sizes, work = self.ops.lib, _P(), np.zeros(3, np.uint64), np.zeros(1, np.uint64)
        status = getattr(lib, name)(self.at, *args, ctypes.byref(made), N._at(sizes), N._at(work))
        if status in (N.TOO_WIDE, TOO_MANY):
            return status, None, 0
        N._ok(status)
        try:
            out = tuple(np.empty(int(k), t) for k, t in zip(sizes, (np.uint32, np.int64, np.uint64)))
            N._ok(lib.search_take(made, N._at(sizes), *(N._at(x) for x in out)))
        finally:
            lib.search_free(made)
        return 0, out, int(work[0])

    @staticmethod
    def _most(work: D.Work) -> int:
        return int(min(max(work.most - work.done, 0), 2 ** 62))

    def set(self, view: D.View, start: np.ndarray, work: D.Work, most_nodes: Optional[int] = None) -> np.ndarray:
        """The nodes of the set search from ``start``, in order. ``D.TooWide`` if that is over the work or ``most_nodes``."""
        self._open()
        links, _keep = self._links(view)
        start = N._as_u32(start)
        status, out, done = self._run("search_set", *links, len(start), N._at(start), 2 ** 62 if most_nodes is None else most_nodes,
                                      self._most(work))
        if status == TOO_MANY:
            raise D.TooWide(f"over {most_nodes:,} affected nodes, for which there is no method")
        if status:
            work.over()
        work.add(done)
        return out[0].astype(np.int64)

    def bits(self, view: D.View, cols: np.ndarray, work: D.Work) -> Tuple[np.ndarray, np.ndarray]:
        """(the nodes that the search from ``cols`` comes to, in order, the words of each with a bit per column)."""
        self._open()
        links, _keep = self._links(view)
        cols = N._as_u32(cols)
        status, out, done = self._run("search_bits", *links, len(cols), N._at(cols), self._most(work))
        if status:
            work.over()
        work.add(done)
        return out[0].astype(np.int64), out[2].reshape(-1, 1 if len(cols) <= 64 else 4 if len(cols) <= 256 else 16)

    def change(self, before: D.View, after: D.View, cols: np.ndarray, work: D.Work) -> Tuple[np.ndarray, np.ndarray]:
        """(whose count changes, by how much), by a search before and one after from the affected ``cols``, rising."""
        self._open()
        (a, _keep_a), (b, _keep_b) = self._links(before), self._links(after)
        cols = N._as_u32(cols)
        status, out, done = self._run("search_change", *a, *b, len(cols), N._at(cols), self._most(work))
        if status:
            work.over()
        work.add(done)
        return out[0].astype(np.int64), out[1]


class HostEngine(D.NumpyEngine):
    """The pick's tables in memory, and its compiled loop over them. The sweeps are ``Live``'s, on the same library."""

    side = "cpu"

    def __init__(self, ops: HostOps) -> None:
        super().__init__(ops.plan.pick)
        self.ops = ops
        self.lock = threading.RLock()

    def sweep_rows(self, layout: S.Layout) -> np.ndarray:
        return self.ops.sweep_rows(layout)

    def pick_all(self) -> None:
        self.answers = self.ops.pick_all(self.tables)

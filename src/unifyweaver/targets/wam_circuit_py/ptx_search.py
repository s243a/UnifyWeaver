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
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from . import ptx_sweep as S
from . import ptx_sweep_diffs as D
from . import sweep_layout as N

TEMPLATE = Path(__file__).with_suffix(".cpp")
ABI = 2                                              # of a plan
SEARCH_ABI = 3                                       # of the functions in ptx_search.cpp
MOST_COLUMNS = 1024
MOST_THREADS = 8                                     # unless more are asked for
MEMORY = 2 ** 30                                     # bytes that a sweep's threads, or a search's lists, may take

# What there is, as way/4 in ptx_closure_search.pl has it: role -> side -> methods
WAYS: Dict[str, Dict[str, Sequence[str]]] = {
    "after": {"cpu": ("rows",)}, "seed": {"cpu": ("rows",)}, "affected": {"cpu": ("search",)},
    "old": {"cpu": ("search", "sweep"), "gpu": ("sweep",)}, "new": {"cpu": ("search", "sweep"), "gpu": ("sweep",)},
    "lost": {"cpu": ("count",), "gpu": ("count",)}, "won": {"cpu": ("count",), "gpu": ("count",)},
    "predicate": {"cpu": ("add", "recount")}, "span": {"cpu": ("sweep",), "gpu": ("sweep",)},
    "degree_after": {"cpu": ("add",)}, "other": {"cpu": ("compare",)}, "again": {"cpu": ("rows",)},
    "pick": {"cpu": ("only", "pick"), "gpu": ("only", "pick")}}
AGAIN = ("degree_after", "other", "again")           # parts of a plan that leaves some picks as they are
# What ``Live`` and its engines keep to, as contract/2 has it. A plan that asks for anything else isn't run.
CONTRACTS: Dict[str, Dict[str, str]] = {
    "table": {"form": "rows_or_words_u32", "version": "committed", "fails": "host_keeps_the_last"},
    "picks": {"form": "words_u32", "version": "committed", "fails": "all_made_anew"},
    "nodes": {"form": "words_u32", "version": "staged", "done": "waited_for", "fails": "copy_unusable"},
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


def _frozen(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _frozen(v) for k, v in x.items()})
    return tuple(_frozen(v) for v in x) if isinstance(x, (list, tuple)) else x


def _plain(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    return [_plain(v) for v in x] if isinstance(x, tuple) else x


class Plan:
    """A plan that can be run here, or ``S.Refused``.

    Nothing of it is taken on trust: what has to be kept and what has to cross is worked out again from its
    parts, and has to be just that. After that nothing of it can change. ``pick`` and ``sweep`` are copies."""

    def __init__(self, plan: Mapping[str, Any]) -> None:
        def need(so: Any, what: str) -> None:
            if not so:
                raise S.Refused(f"a plan that can't be run here: {what}")
        plan = json.loads(json.dumps(plan))               # a copy, and of plain things only
        need(set(plan) == {"build", "abi", "update", "pick", "degree", "again", "runs", "kept", "crosses"}, "other fields")
        need(plan["abi"] == ABI, "another version of plans")
        try:
            self._check(plan, need)
        except (KeyError, TypeError, IndexError, AttributeError) as e:
            raise S.Refused(f"a plan that can't be run here: {type(e).__name__}: {e}") from e
        text = json.dumps(plan, sort_keys=True)
        methods = plan["runs"]["old"]["methods"]
        for name, value in {
                "build": plan["build"], "degree": plan["degree"], "identity": hashlib.sha256(text.encode()).hexdigest(),
                "pick_identity": D.identity(plan["pick"]), "update": _frozen(plan["update"]), "runs": _frozen(plan["runs"]),
                "again": _frozen(plan["again"]),
                # for how many nodes at most a pick is made again. None: always for all
                "only": plan["runs"]["pick"]["methods"][0][2] if plan["again"] else None,
                "kept": _frozen(plan["kept"]), "crosses": _frozen(plan["crosses"]), "_pick": _frozen(plan["pick"]),
                "recounts": ["recount"] in plan["runs"]["predicate"]["methods"],
                # over so many affected nodes there is no method; None if there always is one
                "most": methods[-1][1] if len(methods[-1]) > 1 else None}.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a plan doesn't change")

    __delattr__ = __setattr__                             # type: ignore[assignment]

    @staticmethod
    def _check(plan: Mapping[str, Any], need: Any) -> None:
        u, runs, pick, sweep = plan["update"], plan["runs"], plan["pick"], plan["update"]["sweep"]
        # the program: the searches, their counts, and the sweep and the pick of the same counts
        S._ops(sweep)
        S._pick_ops(pick)
        need(sweep["own_loop"] == "excluded" and {sweep["node"], sweep["next"]} == {1, 2}, "another sweep")
        need(set(u) == {"predicate", "span", "links", "gone", "come", "after", "seed", "affected", "old", "new", "lost", "won", "count",
                        "combine", "sweep"}, "another update")
        need({pick["asker"], pick["offered"]} == {1, 2} and pick["degree"] in (0, 1, 2), "another pick")
        need(pick["sweep"] == sweep and pick["table"] == sweep["table"] == u["links"] and sweep["predicate"] == u["span"],
             "a pick or a sweep of other counts")
        up, down = {"from": sweep["next"], "to": sweep["node"]}, {"from": sweep["node"], "to": sweep["next"]}
        for role, holds, way, begin, start, links in (
                ("affected", "bit", down, "give", u["seed"], (u["links"], u["after"])),
                ("old", "columns", up, "send", u["affected"]["predicate"], (u["links"],)),
                ("new", "columns", up, "send", u["affected"]["predicate"], (u["after"],))):
            s = u[role]
            need({k: s[k] for k in s if k not in ("predicate", "links")} == {
                **way, "holds": holds, "start": start, "begin": [[begin, "v"]], "visit": [["take", "v"], ["send", "v"]]}
                and s["links"] in links, f"another search for {role}")
        need(u["count"] == [["popc", "n", "v"], ["less_own", "n", "v"]] and u["combine"] == [["sub", "lost"], ["add", "won"]],
             "another count")
        # where each part runs, and how
        names = {**{r: u[r] for r in ("after", "seed", "lost", "won", "predicate", "span")},
                 **{r: u[r]["predicate"] for r in ("affected", "old", "new")}, "pick": pick["predicate"]}
        others, again, degree = [u["gone"], u["come"], u["links"]], plan["again"], plan["degree"]
        if again is not None:                             # over the links after, from a parent to who picks
            need(again == {**{k: again[k] for k in ("predicate", "removed", "added", "degree_after", "other", "offer", "offer_after")},
                           "links": u["after"], "from": pick["offered"], "to": pick["asker"], "edited": [["give", "v"]],
                           "offers": [["send", "v"]]} and degree, "another way to say who picks again")
            names.update(degree_after=again["degree_after"], other=again["other"], again=again["predicate"])
            others += [again[k] for k in ("removed", "added", "offer", "offer_after")]
        need(set(runs) == set(WAYS) - (set() if again else set(AGAIN)) and all(type(x) is str for x in (*names.values(), *others))
             and len({*names.values(), *others}) == len(names) + len(others), "other parts than an update has")
        for role, run in runs.items():
            need(set(run) == {"predicate", "side", "methods"} and run["predicate"] == names[role], f"another {role}")
            need(run["methods"], f"no method for {names[role]}")
            last = 0
            for k, (name, *arg) in enumerate(run["methods"]):
                need(name in WAYS[role].get(run["side"], ()), f"{names[role]} by {name} on {run['side']}")
                if name == "search" and role in ("old", "new"):
                    need(len(arg) == 1 and type(arg[0]) is int and last < arg[0] <= MOST_COLUMNS, f"a limit of {arg} for {names[role]}")
                    last = arg[0]
                elif name == "only":
                    need(again and k == 0 and len(arg) == 2 and arg[0] == names["again"] and type(arg[1]) is int
                         and 1 <= arg[1] <= S.MAX_ITEMS, f"a pick again for {arg}")
                else:
                    need(not arg and (k == len(run["methods"]) - 1 or name == "add"), f"{name} of {names[role]} isn't the last")
        need(runs["pick"]["methods"] == ([["only", names["again"], runs["pick"]["methods"][0][-1]]] if again else []) + [["pick"]],
             "a pick that can't be made for all")
        need(runs["predicate"]["methods"] in ([["add"]], [["add"], ["recount"]]), "a count that is never added to")
        side = {role: run["side"] for role, run in runs.items()}
        need(runs["old"]["methods"] == runs["new"]["methods"] and len({side[r] for r in ("old", "new", "lost", "won")}) == 1,
             "other methods or sides, before and after")
        need(side["pick"] == "gpu" or "gpu" not in side.values(), "a card without the pick's tables")
        # what stays, and what crosses
        copies = ["gpu"] if side["pick"] == "gpu" else []
        tables = [t["table"] for t in plan["kept"]]
        need(bool(degree) == bool(pick["degree"]) and degree not in {*names.values(), *others}, "another degree")
        need(sorted(tables) == sorted([u["links"], u["span"], *([degree] if degree else []), *([names["pick"]] if again else [])]),
             "other tables")
        for t in plan["kept"]:
            need(t == ({"table": t["table"], "owner": side["pick"], "copies": [], **CONTRACTS["picks"]} if t["table"] == names["pick"] else
                       {"table": t["table"], "owner": "cpu", "copies": copies, **CONTRACTS["table"]}), f"table {t}")
        due = [(t, "copy", "cpu", "gpu", ["start", "commit", "rebuild"]) for t in tables for _ in copies if t != names["pick"]]
        if side["old"] == "gpu":
            due += [(names[r], "layout", "cpu", "gpu", ["update"]) for r in ("old", "new")]
            due += [(names[r], "counts", "gpu", "cpu", ["update"]) for r in ("lost", "won")]
        if side["span"] == "gpu":
            when = ["start", "recount"] if ["recount"] in runs["predicate"]["methods"] else ["start"]
            due += [(sweep["closure"], "layout", "cpu", "gpu", when), (names["span"], "counts", "gpu", "cpu", when)]
        if side["pick"] == "gpu":
            due += [(names["again"], "nodes", "cpu", "gpu", ["update"])] if again else []
            due.append((names["pick"], "answers", "gpu", "cpu", ["update", "answer"] if again else ["answer"]))
        want = [{"what": what, "kind": kind, "from": a, "to": b, "when": when, **CONTRACTS[kind]} for what, kind, a, b, when in due]

        def in_order(xs: List[Any]) -> List[str]:
            return sorted(json.dumps(x, sort_keys=True) for x in xs)
        need(in_order(plan["crosses"]) == in_order(want), "other crossings than these parts need")

    @property
    def pick(self) -> Dict[str, Any]:
        return _plain(self._pick)

    @property
    def sweep(self) -> Dict[str, Any]:
        return _plain(self.update["sweep"])

    def side(self, role: str) -> str:
        return self.runs[role]["side"]

    def method(self, columns: int) -> Optional[str]:
        """The first method for so many affected nodes, or None."""
        for name, *most in self.runs["old"]["methods"]:
            if not most or columns <= most[0]:
                return name
        return None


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
        "pick": [_pick_line(*op) for op in S._pick_ops(plan.pick)],
        # without it nobody asks: every pick is made
        "again.edited": _lines(_SEARCH, plan.again["edited"]) if plan.again else ["(void)x;"],
        "again.offers": _lines(_SEARCH, plan.again["offers"]) if plan.again else ["(void)x;"]}
    out, left = [], set(parts)
    for line in TEMPLATE.read_text().split("\n"):
        code, mark, name = line.partition("//@ ")
        out += [code + x for x in parts[name]] if mark and not code.strip() else [line]
        left.discard(name if mark else None)
    if left:
        raise AssertionError(f"ptx_search.cpp has no place for {sorted(left)}")
    return "\n".join(out)


# --------------------------------------------------------------------------
# The library
# --------------------------------------------------------------------------
_P, _M, _U = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
_LINKS = (_U, N._i64, N._i64, _M, N._u32, _M, N._u32, N._u64, _M, N._u32)
_MADE = (ctypes.POINTER(_P), N._u64, N._u64)
TOO_MANY, NO_ROOM = 6, 9
N.WRONG.update({7: "the scratch is in use by another call", 8: "a row or a link that can't be"})


class HostOps(N.Native):
    """The searches, the sweep and the pick of ``plan``, compiled, beside all that ``Native`` has.

    ``threads`` is for the sweep and the pick of all nodes, 8 or what there is if None. A search takes one.
    ``memory`` is what the threads of a sweep may take together, and what the lists of a search may, each in
    bytes. ``D.NoSpace`` says that it isn't enough before anything of that size is made."""

    SIGNATURES = {
        **N.SIGNATURES,
        "search_abi": (_U, ()),
        "search_open": (ctypes.c_int32, (_U, ctypes.POINTER(_P))),
        "search_close": (None, (_P,)),
        "search_clean": (ctypes.c_int32, (_P,)),
        "search_set": (ctypes.c_int32, (_P, *_LINKS, _M, N._u32, _M, _M, _M, *_MADE)),
        "search_again": (ctypes.c_int32, (_P, *_LINKS, _M, *[N._u32] * 5, _M, N._u32, _M, _M, _M, *_MADE)),
        "search_bits": (ctypes.c_int32, (_P, *_LINKS, _M, N._u32, _M, _M, *_MADE)),
        "search_change": (ctypes.c_int32, (_P, *_LINKS, *_LINKS, _M, N._u32, _M, _M, *_MADE)),
        "search_take": (ctypes.c_int32, (_P, N._u64, N._u32, N._i64, N._u64)),
        "search_free": (None, (_P,)),
        "search_sweep": (ctypes.c_int32, (*N._ROWS, _U, _M, N._u32)),
        "search_pick": (ctypes.c_int32, (_U, N._u32, N._u32, _M, N._u32, N._u32, N._u32, _M, N._u32, _U, N._u32)),
    }

    def __init__(self, plan: Plan, *, threads: Optional[int] = None, memory: int = MEMORY, flags: Sequence[str] = (*N.FLAGS, "-pthread"),
                 **how: Any) -> None:
        if threads is not None and not 1 <= threads <= 256 or not 0 < memory < 2 ** 62:
            raise ValueError("not a number of threads, or of bytes")
        self.plan, self.printed, self.memory = plan, cpp(plan), memory
        self.threads = threads or min(os.cpu_count() or 1, MOST_THREADS)
        super().__init__(flags=flags, more=self.printed, **how)
        if self.lib.search_abi() != SEARCH_ABI:
            raise N.Unavailable("the searches have another interface")

    def scratch(self, n: int) -> "Scratch":
        return Scratch(self, n)

    def sweep_rows(self, layout: N.NativeLayout) -> np.ndarray:
        """Every row's count, as an engine's ``sweep_rows``."""
        counts = np.zeros(layout.rows, np.uint32)
        status = self.lib.search_sweep(*layout._rows(), self.threads, self.memory, N._at(counts))
        if status == NO_ROOM:
            raise D.NoSpace(f"{self.threads} threads over {layout.rows:,} rows take more than {self.memory:,} bytes")
        N._ok(status)
        return counts

    def pick(self, tables: Mapping[str, np.ndarray], who: Optional[np.ndarray] = None) -> np.ndarray:
        """The answers of the nodes ``who``, or of all."""
        n, at = len(tables["at"]), {k: N._as_u32(t) for k, t in tables.items()}
        if any(len(at[k]) != n for k in ("used", "degree", "spans")):
            raise ValueError("not the tables of a pick")
        who = None if who is None else N._as_u32(who)
        picks = np.empty(n if who is None else len(who), np.uint32)
        N._ok(self.lib.search_pick(n, N._at(at["at"]), N._at(at["used"]), len(at["to"]), N._at(at["to"]), N._at(at["degree"]),
                                   N._at(at["spans"]), len(picks), None if who is None else N._at(who), self.threads, N._at(picks)))
        return picks


class Scratch:
    """What the searches of one ``Live`` work in, for one call at a time. Every call leaves it empty, however it ends.

    The library runs with other threads beside it. So ``turn`` is held for the whole of a call, until its answer is
    copied and given back. A second search is refused meanwhile; ``clean`` and ``close`` wait."""

    def __init__(self, ops: HostOps, n: int) -> None:
        self.ops, self.n, self.at, self.turn = ops, n, _P(), threading.Lock()
        N._ok(ops.lib.search_open(n, ctypes.byref(self.at)))

    def close(self) -> None:
        with self.turn:
            at, self.at = self.at, _P()
            if at:
                self.ops.lib.search_close(at)

    def __del__(self) -> None:                            # no call is running, or it would hold on to this
        if getattr(self, "at", None):
            self.ops.lib.search_close(self.at)
            self.at = _P()

    def clean(self) -> bool:
        with self.turn:
            self._open()
            return bool(self.ops.lib.search_clean(self.at))

    def _open(self) -> None:
        if not self.at:
            raise ValueError("the scratch is closed")

    @contextmanager
    def _call(self) -> Iterator[None]:
        if not self.turn.acquire(blocking=False):
            raise AssertionError(N.WRONG[7])
        try:
            self._open()
            yield
        finally:
            self.turn.release()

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
        status = getattr(lib, name)(self.at, *args, self.ops.memory, ctypes.byref(made), N._at(sizes), N._at(work))
        if status == NO_ROOM:
            raise D.NoSpace(f"a search comes to more nodes than {self.ops.memory:,} bytes hold")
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
        with self._call():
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

    def again(self, view: D.View, parents: np.ndarray, before: Sequence[np.ndarray], after: Sequence[np.ndarray], edited: np.ndarray,
              work: D.Work, most_nodes: int) -> np.ndarray:
        """Who can have another pick, in order: ``edited``, and those with a link in ``view`` to one of ``parents`` that has another
        offer. ``before`` and ``after`` are (numbers of children, counts) of each. ``D.TooWide`` as for ``set``."""
        with self._call():
            links, _keep = self._links(view)
            tables = [N._as_u32(t) for t in (parents, *before, *after)]
            if len(tables) != 5 or any(len(t) != len(parents) for t in tables):
                raise ValueError("not two tables for the parents, before and after")
            edited = N._as_u32(edited)
            status, out, done = self._run("search_again", *links, len(parents), *map(N._at, tables), len(edited), N._at(edited), most_nodes,
                                          self._most(work))
            if status == TOO_MANY:
                raise D.TooWide(f"over {most_nodes:,} nodes that may pick again")
            if status:
                work.over()
            work.add(done)
            return out[0].astype(np.int64)

    def bits(self, view: D.View, cols: np.ndarray, work: D.Work) -> Tuple[np.ndarray, np.ndarray]:
        """(the nodes that the search from ``cols`` comes to, in order, the words of each with a bit per column)."""
        with self._call():
            links, _keep = self._links(view)
            cols = N._as_u32(cols)
            status, out, done = self._run("search_bits", *links, len(cols), N._at(cols), self._most(work))
            if status:
                work.over()
            work.add(done)
            return out[0].astype(np.int64), out[2].reshape(-1, 1 if len(cols) <= 64 else 4 if len(cols) <= 256 else 16)

    def change(self, before: D.View, after: D.View, cols: np.ndarray, work: D.Work) -> Tuple[np.ndarray, np.ndarray]:
        """(whose count changes, by how much), by a search before and one after from the affected ``cols``, rising."""
        with self._call():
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

    def sweep_rows(self, layout: S.Layout) -> np.ndarray:
        return self.ops.sweep_rows(layout)

    def pick_all(self) -> None:
        self.answers = self.ops.pick(self.tables)

    def pick_some(self, who: np.ndarray) -> None:
        self.answers[who] = self.ops.pick(self.tables, who)

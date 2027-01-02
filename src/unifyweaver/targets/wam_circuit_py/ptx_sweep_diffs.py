# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Keep a sweep's counts and a pick's answers right while the facts change
(docs/proposals/PTX_SWEEP_DIFFS_DESIGN.md).

``Live`` has the facts and both answers. ``update(add, remove)`` changes them as
``retract/1`` and then ``assertz/1`` would, all of it or nothing. The sweep runs on
the changed part of the graph only, as it was and as it is, and the difference goes
onto the counts. When that part is too large, a sweep of the whole graph does it.

The tables of the pick stay where it runs: each node's links in a row of its own
with room to spare (``Rows``), its number of links, its count. ``CardEngine`` has
them on a CUDA device and ``NumpyEngine`` in memory. Both take the same writes, and
neither decides anything: what is true is in ``Live``, on the host.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import ptx_sweep as S
from .ptx_codegen import DEFAULT_PTX_VERSION, DEFAULT_TARGET

GAP = S.NO_ROW                           # a word of a row that holds no link
WRITE_NAME = "table_write"
READ_NAME, SOME_NAME = "table_read", "closure_pick_some"
WRITE_PARAMS = (("table", "u64"), ("index", "u64"), ("value", "u64"), ("items", "u32"))
LAUNCH_AS_LINKS = 8000                   # a launch costs about what the host needs for so many links


def identity(pick: Mapping[str, Any]) -> str:
    """Of a pick and its sweep, all of it: what an engine was made for."""
    return hashlib.sha256(json.dumps(pick, sort_keys=True).encode()).hexdigest()


class Unusable(RuntimeError):
    """The engine's tables can't be trusted. ``rebuild`` makes them anew."""


class NoSpace(RuntimeError):
    """Memory is too short, the card's or what a library may take. Said before a launch, so no kernel has run."""


class NoMethod(RuntimeError):
    """The plan names no method for an update of this size. Nothing has changed."""


class TooWide(Exception):
    """The changed part of the graph is more work than it may be."""


class NoRoom(Exception):
    """No row can be moved to the end any more: the table has to be made anew."""


# --------------------------------------------------------------------------
# The links on the host
# --------------------------------------------------------------------------
class RowWrites(NamedTuple):
    """What an edit does to ``Rows``, worked out and not yet done."""
    lists: Dict[int, np.ndarray]         # the new links of every row it touches
    to: Tuple[np.ndarray, np.ndarray]    # (where, what)
    at: Tuple[np.ndarray, np.ndarray]
    used: Tuple[np.ndarray, np.ndarray]
    room: Tuple[np.ndarray, np.ndarray]
    place: np.ndarray                    # (row, at, used, room) of each, as they will be
    end: int


class Rows:
    """Each node's links, in the order of the facts and with repeats.

    Row ``x`` is the ``used[x]`` words from ``at[x]``, with room for ``room[x]``. A
    link that goes leaves a gap, so the others keep their order, and one that comes
    goes behind the last. A full row closes its gaps, or moves to the end with twice
    the room. Nothing reads behind ``used``.
    """

    def __init__(self, n: int, key: np.ndarray, val: np.ndarray, slots: int, spare: Optional[int] = None) -> None:
        start, val = S._csr(n, key, val)
        size = np.diff(start)
        self.room = np.where(size <= slots, slots, 2 * size)
        end = np.cumsum(self.room)
        self.at, self.used, self.end = end - self.room, size, int(end[-1]) if n else 0
        spare = max(4096, self.end // 8) if spare is None else spare
        if self.end + spare > S.MAX_ITEMS:
            raise ValueError("the graph is too large for 32-bit positions")
        self.to = np.full(self.end + spare, GAP, np.uint32)
        self.to[np.repeat(self.at - start[:-1], size) + np.arange(len(val))] = val

    def edit(self, remove: Sequence[Tuple[int, int]], add: Sequence[Tuple[int, int]]) -> RowWrites:
        """The writes that take out the first ``(x, y)`` of each in ``remove`` and then
        put ``add`` behind the rest."""
        less: Dict[int, List[int]] = {}
        more: Dict[int, List[int]] = {}
        for (x, y), into in [(e, less) for e in remove] + [(e, more) for e in add]:
            into.setdefault(x, []).append(y)
        lists, where, what, place = {}, [], [], []
        end = self.end
        for x in sorted({*less, *more}):
            at, used, room = int(self.at[x]), int(self.used[x]), int(self.room[x])
            row = self.to[at:at + used].copy()
            for y in less.get(x, ()):
                hit = np.flatnonzero(row == y)
                if not len(hit):
                    raise ValueError(f"there is no such fact, or not as often: {x + 1}, {y + 1}")
                row[hit[0]] = GAP
            links = np.flatnonzero(row != GAP)
            new = np.array(more.get(x, ()), np.uint32)
            lists[x] = np.concatenate([row[links], new])
            row = row[:links[-1] + 1 if len(links) else 0]          # no gaps behind the last
            if len(row) + len(new) > room:
                row = row[row != GAP]
            size = len(row) + len(new)
            if size > room:
                at, room = end, 2 * size
                end += room
                if end > len(self.to):
                    raise NoRoom
                other = np.arange(size)
                row = np.concatenate([row, new])
            else:
                row = np.concatenate([row, new])
                other = np.flatnonzero(row != self.to[at:at + size])
            where.append(at + other)
            what.append(row[other])
            place.append((x, at, size, room))
        place = np.array(place, np.int64).reshape(-1, 4)
        x, at, size, room = place.T
        none = np.zeros(0, np.int64)
        return RowWrites(lists, (np.concatenate([none, *where]), np.concatenate([none, *what]).astype(np.int64)),
                         *((x[v != t[x]], v[v != t[x]]) for v, t in
                           ((at, self.at), (size, self.used), (room, self.room))), place, end)

    def check(self, w: RowWrites) -> None:
        """That ``w`` leaves every row in a place of its own, holding its new links, and
        touches nothing else. Goes by the writes, not by how they came about."""
        x, at, used, room = w.place.T
        moved = at != self.at[x]
        by = np.argsort(at, kind="stable")
        ok = (np.array_equal(x, sorted(w.lists)) and self.end <= w.end <= len(self.to) and (0 <= used).all()
              and (used <= room).all() and (at[moved] >= self.end).all() and (at + room <= w.end).all()
              and (room[~moved] == self.room[x[~moved]]).all() and (at[by][:-1] + room[by][:-1] <= at[by][1:]).all())
        for (index, value), new, table in ((w.at, at, self.at), (w.used, used, self.used), (w.room, room, self.room)):
            ok = ok and np.array_equal(index, x[new != table[x]]) and np.array_equal(value, new[new != table[x]])
        index, value = w.to
        if ok and len(index):
            row = by[np.maximum(np.searchsorted(at[by], index, side="right") - 1, 0)]
            order = np.argsort(index, kind="stable")
            index, value = index[order], value[order]
            ok = ((index >= 0).all() and (at[row] <= w.to[0]).all() and (w.to[0] < at[row] + used[row]).all()
                  and (index[1:] > index[:-1]).all() and (0 <= value).all() and (value <= GAP).all())
        if ok:
            for k, node in enumerate(x.tolist()):         # each row as it will read
                words = self.to[at[k]:at[k] + used[k]].astype(np.int64)
                a, b = np.searchsorted(index, (at[k], at[k] + used[k]))
                words[index[a:b] - at[k]] = value[a:b]
                ok = ok and np.array_equal(words[words != GAP], w.lists[node])
        if not ok:
            raise AssertionError("an edit of the rows isn't sound")


class View:
    """Rows with some of them as they are in ``lists`` instead."""

    def __init__(self, rows: Rows, lists: Mapping[int, np.ndarray]) -> None:
        self.rows, self.lists = rows, lists
        self.other = np.array(sorted(lists), np.int64)

    def words(self, nodes: np.ndarray) -> int:
        """What ``spread`` would read for them, gaps included."""
        return int(self.rows.used[nodes].sum()) + sum(len(self.lists[x]) for x in
                                                      nodes[np.isin(nodes, self.other)].tolist())

    def spread(self, nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """All their links, each node's in their order, and for each the position in
        ``nodes`` it is a link of. The nodes in ``lists`` come last."""
        rows, here = self.rows, np.isin(nodes, self.other)
        mine = np.flatnonzero(~here)
        used = rows.used[nodes[mine]]
        of = np.repeat(mine, used)
        at = np.repeat(rows.at[nodes[mine]] - (np.cumsum(used) - used), used) + np.arange(len(of))
        to = rows.to[at].astype(np.int64)
        link = to != GAP
        to, of = to[link], of[link]
        if here.any():
            new = [self.lists[x] for x in nodes[here].tolist()]
            to = np.concatenate([to, *new]).astype(np.int64)
            of = np.concatenate([of, np.repeat(np.flatnonzero(here), [len(r) for r in new])])
        return to, of


class Work:
    """Counts up the work of an update, in links and nodes looked at, and stops it at ``most``."""

    def __init__(self, most: float) -> None:
        self.most, self.done = most, 0

    def add(self, much: int) -> None:
        self.done += much
        if self.done > self.most:
            self.over()

    def over(self) -> None:
        raise TooWide(f"over {self.most:,.0f} links of work")


# --------------------------------------------------------------------------
# Where the kernels run
# --------------------------------------------------------------------------
def emit_read_ptx(*, target: str = DEFAULT_TARGET, ptx_version: str = DEFAULT_PTX_VERSION) -> str:
    """``value[i] = table[index[i]]`` for each i, a thread each."""
    return emit_write_ptx(target=target, ptx_version=ptx_version, kernel_name=READ_NAME, back=True)


def emit_write_ptx(*, target: str = DEFAULT_TARGET, ptx_version: str = DEFAULT_PTX_VERSION,
                   kernel_name: str = WRITE_NAME, back: bool = False) -> str:
    """``table[index[i]] = value[i]`` for each i, a thread each. No index comes twice. ``back``: the other way."""
    pointers = [name for name, ty in WRITE_PARAMS if ty == "u64"]
    return "\n".join([
        f".version {ptx_version}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kernel_name}(",
        *[f"    .param .{ty} p_{name}{',' if name != WRITE_PARAMS[-1][0] else ''}" for name, ty in WRITE_PARAMS],
        ")",
        "{",
        f"    .reg .u64 {', '.join('%' + p for p in pointers)}, %at, %off;",
        "    .reg .u32 %items, %i, %word, %to, %what;",
        "    .reg .pred %p;",
        "",
        *[line for p in pointers for line in (f"    ld.param.u64 %{p}, [p_{p}];",
                                              f"    cvta.to.global.u64 %{p}, %{p};")],
        "    ld.param.u32 %items, [p_items];",
        "    mov.u32 %i, %ctaid.x;",
        "    mov.u32 %word, %ntid.x;",
        "    mul.lo.u32 %i, %i, %word;",
        "    mov.u32 %word, %tid.x;",
        "    add.u32 %i, %i, %word;",
        "    setp.ge.u32 %p, %i, %items;",
        "    @%p bra $DONE;",
        "    mul.wide.u32 %off, %i, 4;",
        "    add.u64 %at, %index, %off;",
        "    ld.global.u32 %to, [%at];",
        *(["    mul.wide.u32 %off, %to, 4;",
           "    add.u64 %at, %table, %off;",
           "    ld.global.u32 %what, [%at];",
           "    mul.wide.u32 %off, %i, 4;",
           "    add.u64 %at, %value, %off;"] if back else
          ["    add.u64 %at, %value, %off;",
           "    ld.global.u32 %what, [%at];",
           "    mul.wide.u32 %off, %to, 4;",
           "    add.u64 %at, %table, %off;"]),
        "    st.global.u32 [%at], %what;",
        "$DONE:",
        "    ret;",
        "}",
        "",
    ])


class NumpyEngine:
    """The ops simulated, over tables of its own."""

    slices, pick_ms, owner, some = 64, 0.0, None, True
    side: Optional[str] = None                            # it stands in for either

    def __init__(self, pick: Mapping[str, Any]) -> None:
        self.pick_of, self.tables, self.answers = json.loads(json.dumps(pick)), {}, np.zeros(0, np.uint32)
        self.identity = identity(pick)
        self.lock = threading.RLock()

    def load(self, tables: Mapping[str, np.ndarray]) -> None:
        self.tables = {name: np.array(t, np.uint32) for name, t in tables.items()}

    def sweep_rows(self, layout: S.Layout) -> np.ndarray:
        return S.simulate(self.pick_of["sweep"], layout, min(self.slices, max(1, layout.slices)))

    def write(self, name: str, index: np.ndarray, value: np.ndarray) -> None:
        self.tables[name][index] = value

    def pick_all(self) -> None:
        t = {name: a.astype(np.int64) for name, a in self.tables.items()}
        n = len(t["at"])
        asker = np.repeat(np.arange(n), t["used"])
        to = t["to"][np.repeat(t["at"] - (np.cumsum(t["used"]) - t["used"]), t["used"]) + np.arange(len(asker))]
        asker, to = asker[to != GAP], to[to != GAP]
        self.answers = S.pick_by_ops(self.pick_of, n, asker, to, {"degree": lambda: t["degree"][to],
                                                                 "closure": lambda: t["spans"][to]})

    def pick_some(self, who: np.ndarray) -> None:
        """The answers of the nodes ``who`` again, each there once. The others keep theirs."""
        was = self.answers.copy()
        self.pick_all()
        was[who] = self.answers[who]
        self.answers = was

    def release(self) -> None:
        self.tables = {}

    def read(self, name: str) -> np.ndarray:
        return (self.answers if name == "picks" else self.tables[name]).copy()

    close = release


class CardEngine(S.SweepOp):
    """The kernels on one CUDA device, compiled once, and the tables. With ``some`` it has two more, for ``pick_some``.

    What a sweep needs besides is *scratch*: buffers that grow with the layout and
    never hold an answer. It is let go after a sweep that needed a lot of it. No
    buffer is made that would leave less than ``spare`` bytes of the card free.
    """

    owner, side = None, "gpu"                             # whose tables these are, and where
    SCRATCH = ("push_at", "push", "seed_row", "seed_col", "counts", "rows", "levels", "seeds", "state")
    KEEP = 2 ** 28                                        # bytes of scratch that may stay
    ITEMS = 2 ** 20                                       # of one launch of the writing kernel

    def __init__(self, pick: Mapping[str, Any], *, slices: int = 64, spare: int = 2 ** 30, device: int = 0,
                 target: str = DEFAULT_TARGET, some: bool = False) -> None:
        from cuda.bindings import driver as cu

        if slices < 1:
            raise ValueError("a launch has at least one slice")
        pick = json.loads(json.dumps(pick))               # what is compiled is what `identity` is of
        self.cu, self.most, self.spare, self.identity, self.some = cu, slices, spare, identity(pick), some
        self.lock = threading.RLock()                     # one Live at a time, and one call of it
        self.buffers: Dict[str, Tuple[int, int]] = {}
        self.seconds: Dict[str, float] = {}
        self.launch_ms: List[float] = []
        self.modules: List[Any] = []
        self.swept, self.pick_ms, self.ctx = False, 0.0, None
        self._check(cu.cuInit(0))
        self.dev = self._check(cu.cuDeviceGet(device))
        self.ctx = self._check(cu.cuDevicePrimaryCtxRetain(self.dev))
        try:
            self._check(cu.cuCtxSetCurrent(self.ctx))
            t = time.perf_counter()
            self.fn = self._compile(S.emit_sweep_ptx(pick["sweep"], target=target), S.KERNEL_NAME)
            self.pick_fn = self._compile(S.emit_pick_ptx(pick, target=target, live=True), S.PICK_NAME)
            self.write_fn = self._compile(emit_write_ptx(target=target), WRITE_NAME)
            if some:
                self.some_fn = self._compile(S.emit_pick_ptx(pick, target=target, live=True, some=True, kernel_name=SOME_NAME), SOME_NAME)
                self.read_fn = self._compile(emit_read_ptx(target=target), READ_NAME)
            self.seconds["compile"] = time.perf_counter() - t
        except BaseException:
            self.close()
            raise

    def _drop(self, names: Iterable[str]) -> None:
        for name in names:
            if name in self.buffers:
                self._check(self.cu.cuMemFree(self.buffers.pop(name)[0]))

    def _alloc(self, name: str, size: int) -> int:
        free = self._free()
        if free - size - 2 * self.MARGIN < self.spare:
            raise NoSpace(f"{free:,} bytes are free: {size:,} for {name} would leave less than {self.spare:,}")
        return super()._alloc(name, size)

    def _fit(self, name: str, size: int) -> None:
        """A scratch buffer of at least ``size`` bytes."""
        if name not in self.buffers or self.buffers[name][1] < size:
            self._drop([name])
            self._alloc(name, (size + size // 2 + 4095) // 4096 * 4096)      # some more, for the next one

    def load(self, tables: Mapping[str, np.ndarray]) -> None:
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        self._drop(list(self.buffers))
        for name, t in tables.items():
            self._put(name, t)
        self._alloc("picks", 4 * len(tables["at"]))
        for name in ("index", "value"):                   # so that no write has to ask for memory
            self._alloc(name, 4 * min(self.ITEMS, max(1024, len(tables["to"]))))
        self._check(self.cu.cuCtxSynchronize())

    def sweep_rows(self, layout: S.Layout) -> np.ndarray:
        """Every row's count, in scratch only. ``NoSpace`` comes before the first launch."""
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        self.swept, self.layout = False, layout
        for name in ("push_at", "push", "seed_row", "seed_col"):
            self._fit(name, 4 * len(getattr(layout, name)))
            self._put(name, getattr(layout, name))
        most = min(self.most, max(1, layout.slices))
        for name, words in (("counts", layout.rows), ("rows", layout.rows), ("levels", len(layout.first_row)),
                            ("seeds", most + 1)):
            self._fit(name, 4 * words)
        row = max(1, layout.rows) * S.ROW_BYTES
        if self.buffers.get("state", (0, 0))[1] < most * row:
            self._drop(["state"])
            fits = (self._free() - self.spare - 2 ** 20) // row
            if fits < 1:
                raise NoSpace(f"not one slice of {layout.rows:,} rows fits")
            self._alloc("state", min(most + most // 2, fits) * row)      # some more, for the next one
        self.slices = min(most, self.buffers["state"][1] // row)
        self.sweep()
        counts = self.counts()
        if sum(self.buffers[name][1] for name in self.SCRATCH if name in self.buffers) > self.KEEP:
            self._drop(self.SCRATCH)
        return counts

    def write(self, name: str, index: np.ndarray, value: np.ndarray) -> None:
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        most = self.buffers["index"][1] // 4
        for k in range(0, len(index), most):
            items = index[k:k + most]
            self._put("index", items)
            self._put("value", value[k:k + most])
            self._launch(self.write_fn, -(-len(items) // S.THREADS), S.THREADS,
                         ((name, "u64"), *WRITE_PARAMS[1:]), (len(items),))

    def pick_all(self) -> None:
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        n = self.buffers["at"][1] // 4
        self._check(self.cu.cuMemsetD32(self._at("picks"), S.NO_ROW, n))
        self.pick_ms = self._launch(self.pick_fn, -(-n // S.THREADS), S.THREADS, S.LIVE_PICK_PARAMS, (n,))
        self.check_margins()

    def pick_some(self, who: np.ndarray) -> None:
        """The answers of the nodes ``who`` again, each there once. The others keep theirs.

        An old answer left in its place couldn't be told from a new one. So their places are marked first, and afterwards what is
        in them is read back, by a kernel of its own, into words that are marked too."""
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        most, n, self.pick_ms = self.buffers["index"][1] // 4, self.buffers["at"][1] // 4, 0.0
        for k in range(0, len(who), most):
            items = who[k:k + most]
            blocks = -(-len(items) // S.THREADS)
            self.write("picks", items, np.full(len(items), S.NO_ROW, np.uint32))         # leaves them in `index`
            self.pick_ms += self._launch(self.some_fn, blocks, S.THREADS, S.SOME_PICK_PARAMS, (len(items),))
            self._check(self.cu.cuMemsetD32(self._at("value"), S.NO_ROW, len(items)))
            self._launch(self.read_fn, blocks, S.THREADS, (("picks", "u64"), *WRITE_PARAMS[1:]), (len(items),))
            if (self._get(self._at("value"), len(items)) > n).any():
                raise AssertionError("a node has no answer written, or one that is no node")
        self.check_margins()

    def release(self) -> None:
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        self._drop(list(self.buffers))

    def read(self, name: str) -> np.ndarray:
        self._check(self.cu.cuCtxSetCurrent(self.ctx))
        return self._get(self._at(name), self.buffers[name][1] // 4)


# --------------------------------------------------------------------------
# The facts and both answers
# --------------------------------------------------------------------------
class Staged(NamedTuple):
    """An update worked out in full. Nothing has changed yet."""
    up: RowWrites
    down: RowWrites
    degree: Tuple[np.ndarray, np.ndarray]
    spans: Tuple[np.ndarray, np.ndarray]
    anew: Optional[Tuple[Rows, Rows]]    # both tables, when a row found no room
    again: Optional[np.ndarray]          # who picks again, the others keep theirs; None: everybody


class Live:
    """The facts of ``pick['table']``, nodes 1..n in two columns, as they change.

    ``share`` is the work that the changed part may take before the whole graph is
    swept instead, as a part of the work for the whole graph: a finite number from 0 on. Updates have numbers, 1, 2 and so on: one
    that fails has no number. An engine has the tables of one ``Live`` at a time, the
    last that took it by starting or by ``rebuild``. All that is done with an engine
    goes by its lock, so updates and questions wait for each other, also those of
    two that share it. ``counts``
    are those of these facts, if they are known already; nothing looks whether they are.
    ``native`` is a ``sweep_layout.Native`` that searches the links and prepares the sweeps in
    place of NumPy. The work, its limit and the answers are the same.

    ``plan`` is a ``ptx_search.Plan``, and ``native`` its ``HostOps``. Then the plan says which
    method an update takes and on which side each part runs, and the searches are the
    program's. ``share`` is its limit for adding to the counts; over that it recounts, if it
    names that, and else raises ``NoMethod``.
    """

    def __init__(self, pick: Mapping[str, Any], n: int, facts: np.ndarray, engine: Any, *, share: float = 0.5,
                 slots: int = 8, spare: Optional[int] = None, counts: Optional[np.ndarray] = None,
                 native: Any = None, plan: Any = None) -> None:
        sweep = pick["sweep"]
        if sweep["own_loop"] != "excluded" or sweep["table"] != pick["table"]:
            raise ValueError("the sweep isn't one that this pick can read")
        if pick["table"].rpartition("/")[2] != "2":
            raise ValueError("facts of two columns only, so far")
        self.node, self.next = sweep["node"] - 1, sweep["next"] - 1
        self.asks_up = pick["asker"] - 1 == self.next      # the pick goes over the links upwards, or down
        if {pick["asker"], pick["offered"]} != {1, 2}:
            raise ValueError("a pick from one column to the other only")
        self.counted = pick["degree"] - 1 if pick["degree"] else None
        if not 0 <= share < float("inf"):
            raise ValueError("share isn't a finite number from 0 on")
        if not 1 <= n <= S.MAX_ITEMS:
            raise ValueError("the graph is too large for 32-bit positions, or empty")
        if plan and not (plan.pick_identity == identity(pick) and getattr(native, "plan", None) is plan
                         and getattr(engine, "side", None) in (None, plan.side("pick"))):
            raise ValueError("another plan's pick or library, or an engine on the other side")
        if plan and plan.only is not None and not getattr(engine, "some", False):
            raise ValueError("an engine that can't pick for some")
        if engine.identity != identity(pick):
            raise ValueError("an engine that was made for another pick")
        self.pick, self.n, self.engine, self.share, self.plan = pick, n, engine, share, plan
        self.scratch = native.scratch(n) if plan else None
        self.slots, self.spare, self.native = slots, spare, native
        self.number, self.usable = 0, False
        self.journal: Optional[List[Tuple[Any, Any, Any]]] = None      # what undoes a commit that is under way
        facts = self._facts(facts)
        if counts is not None:
            counts = np.array(counts, np.int64)
            if counts.shape != (n,) or (counts < 0).any() or (counts >= n).any():
                raise ValueError("the counts aren't those of these nodes")
        t = time.perf_counter()
        with engine.lock:
            engine.owner = self                           # another one's tables are of no use to it from here on
            self.links = len(facts)
            self.up, self.down = self._tables(facts)
            self.degree = self._degrees(facts)
            self.spans = self._whole(facts[:, self.node], facts[:, self.next]) if counts is None else counts
            self.seen = np.zeros(n, bool)
            self.rebuild()
        self.seconds = {"start": time.perf_counter() - t}

    # ---- questions
    def _ready(self) -> None:
        if self.engine.owner is not self:
            raise Unusable("the engine has another one's tables: call rebuild()")
        if not self.usable:
            raise Unusable("the tables are not to be used: call rebuild()")

    def _read(self, name: str) -> np.ndarray:
        """A table of the engine. If that fails, or it isn't what it can be, they are out of use."""
        self._ready()
        self.usable = False
        try:
            table = self.engine.read(name)
            if name == "picks" and (len(table) != self.n or (table > self.n).any()):
                raise AssertionError("a node has no answer written, or one that is no node")
            if name != "picks" and not np.array_equal(table, self._on_engine()[name]):
                raise AssertionError(f"{name} isn't what the host has")
        except Exception as e:
            raise Unusable(f"{name} can't be read, or is damaged") from e
        self.usable = True
        return table

    def picks(self) -> np.ndarray:
        """Every node's answer, 0 for none."""
        with self.engine.lock:
            return self._read("picks")

    def counts(self) -> np.ndarray:
        with self.engine.lock:
            self._ready()
            return self.spans.copy()

    def facts(self) -> np.ndarray:
        """The facts, by the first column, and in their order for each of its nodes."""
        with self.engine.lock:
            self._ready()
            rows = self.up if self.next == 0 else self.down
            to, of = View(rows, {}).spread(np.arange(self.n))
            return np.stack([of, to], 1) + 1

    def check(self) -> None:
        """The engine's tables are those of the host, word for word."""
        with self.engine.lock:
            for name in self._on_engine():
                self._read(name)

    # ---- changes
    def rebuild(self) -> None:
        """The engine's tables from the host's, which are those of the last update that took.
        A commit that stopped on the host is undone first, as often as it takes."""
        with self.engine.lock:
            self.usable = False
            self._undo()
            self.engine.owner = self
            self.engine.load(self._on_engine())
            self.engine.pick_all()
            self.usable = True

    def _undo(self) -> None:
        """Put back what a commit under way has changed. Each step can be done again, and the
        journal goes only after the last, so stopping here leaves it for the next call."""
        if self.journal is not None:
            for of, where, was in self.journal:
                if isinstance(where, str):
                    setattr(of, where, was)
                else:
                    of[where] = was
            self.journal = None

    def release(self) -> None:
        """Give the engine's memory back. ``rebuild`` takes it again. Another one's is not touched."""
        with self.engine.lock:
            if self.engine.owner is not self:
                raise Unusable("the engine has another one's tables, which are not this one's to release")
            self.usable = False
            self.engine.release()

    def update(self, add: Any = (), remove: Any = (), number: Optional[int] = None) -> Dict[str, Any]:
        """Take out the first of each fact in ``remove``, then put ``add`` behind the
        others. Returns what it took. ``number`` is this update's, if it is known.

        A batch that can't be done raises ValueError, and nothing has changed. If the
        engine fails, the host keeps the state before it, and the tables are unusable
        until ``rebuild``. Either way the update can be given again."""
        with self.engine.lock:
            self._ready()
            if number is not None and number != self.number + 1:
                raise ValueError(f"update {number} came after {self.number}")
            stats: Dict[str, Any] = {"number": self.number + 1, "way": "none", "seconds": {}}
            add, remove = self._facts(add), self._facts(remove)
            t = time.perf_counter()
            try:
                staged = self._stage(add, remove, stats)
            except Exception as e:
                if self.usable:
                    raise
                raise Unusable("a sweep failed; no table was written, but don't trust them") from e
            stats["seconds"]["stage"] = time.perf_counter() - t
            self._commit(staged, len(add) - len(remove), stats)
            stats["seconds"]["all"] = time.perf_counter() - t
            return stats

    # ---- inside
    def _facts(self, facts: Any) -> np.ndarray:
        facts = np.asarray(facts)
        if not facts.size:
            return np.zeros((0, 2), np.int64)
        if facts.ndim != 2 or facts.shape[1] != 2 or facts.dtype.kind not in "iu":
            raise ValueError("facts are pairs of whole numbers")
        if facts.min() < 1 or facts.max() > self.n:
            raise ValueError("a fact names a node that isn't one of 1..nodes")
        return facts.astype(np.int64) - 1

    def _tables(self, facts: np.ndarray) -> Tuple[Rows, Rows]:
        """Each node's links up, from ``next`` to ``node``, and down. The pick's has the slots."""
        node, nxt = facts[:, self.node], facts[:, self.next]
        up, down = (self.slots, 2) if self.asks_up else (2, self.slots)
        return Rows(self.n, nxt, node, up, self.spare), Rows(self.n, node, nxt, down, self.spare)

    def _degrees(self, facts: np.ndarray) -> np.ndarray:
        return np.bincount(facts[:, self.counted] if self.counted is not None else facts[:0, 0], minlength=self.n)

    def _on_engine(self) -> Dict[str, np.ndarray]:
        rows = self.up if self.asks_up else self.down
        return {"at": rows.at, "used": rows.used, "to": rows.to, "degree": self.degree, "spans": self.spans}

    def _sweep(self, layout: S.Layout, role: str) -> np.ndarray:
        """Every node's count by a sweep, on the side that the plan has for ``role``, or the engine's."""
        if not (layout.rows and layout.columns):
            return np.zeros(layout.n, np.int64)
        if self.plan and self.plan.side(role) == "cpu":   # reads the layout only: no table can come to harm
            return layout.answers(self.native.sweep_rows(layout), "excluded")
        was, self.usable = self.usable, False             # a kernel gone wrong may have written anywhere
        try:
            rows = self.engine.sweep_rows(layout)
        except NoSpace:                                   # before any launch. Any other end may be after one
            self.usable = was
            raise
        self.usable = was
        return layout.answers(rows, "excluded")

    def _whole(self, node: np.ndarray, nxt: np.ndarray) -> np.ndarray:
        return self._sweep(self._layout(self.n, node, nxt), "span")

    def _layout(self, n: int, node: np.ndarray, nxt: np.ndarray, wanted: Optional[np.ndarray] = None) -> S.Layout:
        return (self.native.layout if self.native else S.Layout)(n, node, nxt, wanted)

    def _reach(self, view: View, start: np.ndarray, work: Work) -> np.ndarray:
        """``start`` and all that its links lead to, in order."""
        if self.native:
            return self._native_reach(view, start, work)[0]
        front, found = np.unique(start), []
        try:
            while len(front):
                self.seen[front] = True
                found.append(front)
                work.add(len(front) + view.words(front))  # before anything of that size is made
                to, _of = view.spread(front)
                front = np.unique(to[~self.seen[to]])
        finally:
            for part in found:
                self.seen[part] = False
        return np.sort(np.concatenate(found)) if found else front

    def _native_reach(self, view: View, start: np.ndarray, work: Work,
                      links: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The same nodes for the same work, or as wide; and their links, by place among them."""
        rows = view.rows
        found = self.native.reach(rows.at, rows.used, rows.to, view.lists, start, work.most - work.done, links)
        if found is None:
            work.over()
        work.add(found[3])
        return found[:3]

    def _side(self, up: View, cols: np.ndarray, work: Work) -> Tuple[np.ndarray, S.Layout]:
        """What is above ``cols``, and the layout of its links with columns for ``cols``."""
        if self.native:
            nodes, of, to = self._native_reach(up, cols, work, links=True)
        else:
            nodes = self._reach(up, cols, work)
            to, of = up.spread(nodes)                     # every one of them is in `nodes` too
            to = np.searchsorted(nodes, to)
        layout = self._layout(len(nodes), to, of, np.searchsorted(nodes, cols))
        work.add(LAUNCH_AS_LINKS * -(-layout.slices // 64))
        return nodes, layout

    def _stage(self, add: np.ndarray, remove: np.ndarray, stats: Dict[str, Any]) -> Staged:
        def pairs(facts: np.ndarray, x: int, y: int) -> List[Tuple[int, int]]:
            return list(zip(facts[:, x].tolist(), facts[:, y].tolist()))

        # 1. the links
        less, more = pairs(remove, self.next, self.node), pairs(add, self.next, self.node)
        anew = None
        try:
            up = self.up.edit(less, more)
            down = self.down.edit(pairs(remove, self.node, self.next), pairs(add, self.node, self.next))
        except NoRoom:
            roomy_up, roomy_down = self._roomy(self.up, less, more), self._roomy(
                self.down, pairs(remove, self.node, self.next), pairs(add, self.node, self.next))
            up, down = roomy_up, roomy_down
            to, of = View(self.up, up.lists).spread(np.arange(self.n))
            facts = np.empty((len(to), 2), np.int64)
            facts[:, self.next], facts[:, self.node] = of, to
            if not self.asks_up:                          # its rows need their own order, the others don't
                to, of = View(self.down, down.lists).spread(np.arange(self.n))
                facts[:, self.node], facts[:, self.next] = of, to
            anew = self._tables(facts)
        # 2. the links that are there on one side only, and how many each node has
        gone, came = set(), set()
        old = {x: self._row(self.up, x) for x in up.lists}
        for edits, here, there, into in ((less, old, up.lists, gone), (more, up.lists, old, came)):
            into.update((x, y) for x, y in set(edits) if (here[x] == y).any() and not (there[x] == y).any())
        spans = self._new_spans(up, down, gone, came, stats)
        degree = np.zeros(0, np.int64), np.zeros(0, np.int64)
        if self.counted is not None:
            who, where = np.unique(np.concatenate([remove[:, self.counted], add[:, self.counted]]), return_inverse=True)
            much = np.zeros(len(who), np.int64)
            np.add.at(much, where, np.r_[np.full(len(remove), -1), np.full(len(add), 1)])
            degree = who[much != 0], (self.degree[who] + much)[much != 0]
        # 3. nothing of it may fall outside its table
        if not anew:
            self.up.check(up)
            self.down.check(down)
        for index, value, size, most in ((*degree, self.n, S.MAX_ITEMS), (*spans, self.n, self.n - 1)):
            if len(index) and not (0 <= index.min() and index.max() < size and 0 <= value.min() and value.max() <= most
                                   and len(np.unique(index)) == len(index)):
                raise AssertionError("a write falls outside its table, or comes twice")
        return Staged(up, down, degree, spans, anew, None if anew else self._again(up, down, add, remove, degree, spans, stats))

    def _again(self, up: RowWrites, down: RowWrites, add: np.ndarray, remove: np.ndarray, degree: Tuple[np.ndarray, np.ndarray],
               spans: Tuple[np.ndarray, np.ndarray], stats: Dict[str, Any]) -> Optional[np.ndarray]:
        """Whose pick can be another one after this, as the plan says it. None for everybody."""
        if not self.plan or self.plan.only is None:
            return None
        t = time.perf_counter()
        parents, before, after = np.union1d(degree[0], spans[0]), [], []
        for table, (index, value) in (self.degree, degree), (self.spans, spans):
            before.append(table[parents])
            after.append(before[-1].copy())
            after[-1][np.searchsorted(parents, index)] = value
        edited = np.unique(np.concatenate([remove, add])[:, self.pick["asker"] - 1])
        try:
            return self.scratch.again(self._view(self.plan.again, up, down), parents, before, after, edited,
                                      Work(float("inf")), self.plan.only)      # each row once at most
        except TooWide:
            return None
        finally:
            stats["seconds"]["again"] = time.perf_counter() - t

    @staticmethod
    def _row(rows: Rows, x: int) -> np.ndarray:
        row = rows.to[rows.at[x]:rows.at[x] + rows.used[x]]
        return row[row != GAP]

    def _roomy(self, rows: Rows, less: Sequence[Tuple[int, int]], more: Sequence[Tuple[int, int]]) -> RowWrites:
        """The new lists of the rows, when there is no room to write them."""
        lists = {x: self._row(rows, x).tolist() for x in {x for x, _ in [*less, *more]}}
        for x, y in less:
            if y not in lists[x]:
                raise ValueError(f"there is no such fact, or not as often: {x + 1}, {y + 1}")
            lists[x].remove(y)
        for x, y in more:
            lists[x].append(y)
        none = np.zeros(0, np.int64), np.zeros(0, np.int64)
        return RowWrites({x: np.array(r, np.uint32) for x, r in lists.items()}, none, none, none, none,
                         np.zeros((0, 4), np.int64), rows.end)

    def _new_spans(self, up: RowWrites, down: RowWrites, gone: set, came: set,
                   stats: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """(whose count changes, the new count)."""
        if not gone and not came:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        work = Work(self.share * (self.n + self.links + LAUNCH_AS_LINKS * -(-self.n // (64 * S.SLICE))))
        t = time.perf_counter()
        seeds = np.array(sorted({x for x, _ in gone | came}), np.int64)
        try:
            # the columns that can change: where a changed link ends, and what is below it
            if self.plan:
                cols = self._affected(up, down, seeds, work)
            else:                                         # over links that stay, which comes to the same
                lost: Dict[int, List[int]] = {}
                for x, y in gone:
                    lost.setdefault(y, []).append(x)
                stay = {y: row[~np.isin(row, xs)] for y, xs in lost.items() for row in [self._row(self.down, y)]}
                cols = self._reach(View(self.down, stay), seeds, work)
            stats["columns"] = len(cols)
            if self.plan and self.plan.method(len(cols)) == "search":
                who, change = self.scratch.change(*(self._view(self.plan.update[k], up, down) for k in ("old", "new")), cols, work)
                stats.update(way="search", work=work.done)
                stats["seconds"]["host"] = time.perf_counter() - t
                return who, self.spans[who] + change
            nodes0, before = self._side(View(self.up, {}), cols, work)
            nodes1, after = self._side(View(self.up, up.lists), cols, work)
        except TooWide as e:
            if self.plan and not self.plan.recounts:
                raise NoMethod(f"{e}, and the plan has no recount") from e
            stats.update(way="whole", why=str(e))
            to, of = View(self.up, up.lists).spread(np.arange(self.n))
            new = self._whole(to, of)
            who = np.flatnonzero(new != self.spans)
            stats["seconds"]["counts"] = time.perf_counter() - t
            return who, new[who]
        stats.update(way="part", rows=[before.rows, after.rows], work=work.done)
        stats["seconds"]["host"] = time.perf_counter() - t
        t = time.perf_counter()
        n0, n1 = self._sweep(before, "old"), self._sweep(after, "new")
        stats["seconds"]["sweeps"] = time.perf_counter() - t
        who = np.union1d(nodes0, nodes1)
        change = np.zeros(len(who), np.int64)
        change[np.searchsorted(who, nodes1)] += n1
        change[np.searchsorted(who, nodes0)] -= n0
        return who[change != 0], (self.spans[who] + change)[change != 0]

    def _view(self, search: Mapping[str, Any], up: RowWrites, down: RowWrites) -> View:
        """The table that a search of the plan goes over, as it is or as it will be."""
        rows, edit = (self.up, up) if search["from"] - 1 == self.next else (self.down, down)
        return View(rows, edit.lists if search["links"] == self.plan.update["after"] else {})

    def _affected(self, up: RowWrites, down: RowWrites, seeds: np.ndarray, work: Work) -> np.ndarray:
        return self.scratch.set(self._view(self.plan.update["affected"], up, down), seeds, work, self.plan.most)

    def _commit(self, staged: Staged, more: int, stats: Dict[str, Any]) -> None:
        """The engine first, every step waited for, then the host."""
        t = time.perf_counter()
        rows, writes = (self.up, staged.up) if self.asks_up else (self.down, staged.down)
        self.usable = False
        try:
            if staged.anew:
                spans, degree = self.spans.copy(), self.degree.copy()
                spans[staged.spans[0]], degree[staged.degree[0]] = staged.spans[1], staged.degree[1]
                fresh = staged.anew[0] if self.asks_up else staged.anew[1]
                self.engine.load({"at": fresh.at, "used": fresh.used, "to": fresh.to, "degree": degree, "spans": spans})
            else:
                for name, (index, value) in (("to", writes.to), ("at", writes.at), ("used", writes.used),
                                             ("degree", staged.degree), ("spans", staged.spans)):
                    if len(index):
                        self.engine.write(name, index, value)
            stats["seconds"]["write"] = time.perf_counter() - t
            t = time.perf_counter()
            if staged.again is None:
                self.engine.pick_all()
            elif len(staged.again):
                self.engine.pick_some(staged.again)
            else:
                self.engine.pick_ms = 0.0
            stats["seconds"]["pick"] = time.perf_counter() - t
            stats.update(everybody=staged.again is None, picked=self.n if staged.again is None else len(staged.again))
        except BaseException as e:
            raise Unusable("the update failed on its way to the tables; the host has the state before it") from e
        # The host. Until the journal is gone its tables are what the journal makes of them:
        # the state before. One assignment ends that, and then it is the state after.
        todo = [(self.degree, *staged.degree), (self.spans, *staged.spans)]
        if staged.anew:
            names = [(self, "up", staged.anew[0]), (self, "down", staged.anew[1])]
        else:
            todo += [(getattr(r, name), *getattr(w, name)) for r, w in ((self.up, staged.up), (self.down, staged.down))
                     for name in ("to", "at", "used", "room")]
            names = [(self.up, "end", staged.up.end), (self.down, "end", staged.down.end)]
        names += [(self, "links", self.links + more), (self, "number", self.number + 1)]
        self.journal = [(table, index, table[index]) for table, index, _ in todo] + \
                       [(of, name, getattr(of, name)) for of, name, _ in names]
        for table, index, value in todo:
            table[index] = value
        for of, name, value in names:
            setattr(of, name, value)
        self.journal = None
        self.usable = True
        stats["counts_changed"] = len(staged.spans[0])
        stats["anew"] = bool(staged.anew)

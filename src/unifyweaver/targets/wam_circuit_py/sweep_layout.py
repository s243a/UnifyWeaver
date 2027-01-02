# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""``ptx_sweep.Layout`` prepared in C++ (docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md, section 9).

``Native().layout(n, node, next, wanted)`` is a ``Layout`` with the same arrays and
the same launches, made by sweep_layout.cpp. The class in ptx_sweep.py stays the
definition: it is what this is tested against, and what there is without a C++
compiler. Nothing about the program or the kernels depends on which one it was.
``Native().reach`` is the search of an update (ptx_sweep_diffs.py) in the same way.

The library is built on first use, by g++ or clang++, and kept in the user's
cache, if only they can change that. ``Unavailable`` says why there is none. Who wants NumPy instead then asks
for it, or for ``prepare("auto")``; ``Native`` never falls back by itself.

``certify`` proves a layout from the links alone, whoever made it, and
``certify_gather`` what a pick reads, from the facts.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import ptx_sweep as S

SOURCE = Path(__file__).with_suffix(".cpp")
FLAGS = ("-std=c++17", "-O3", "-Wall", "-Wextra", "-fvisibility=hidden", "-shared", "-fPIC")
ABI = 3
BATCH = 64                                           # launches whose lists are made at once
TOO_WIDE = 5
LAYOUT, LISTS = 10, 20                               # over these: what is wrong with the arrays, and with the lists
WRONG = {
    3: "the collapsed graph still has a loop, or the rows changed during a search", 4: "an unknown exception",
    LAYOUT + 1: "rows aren't in level order", LAYOUT + 2: "the pushes aren't grouped by row",
    LAYOUT + 3: "a push doesn't go to a higher level",
    LAYOUT + 4: "a seed lies outside the rows and columns, or out of order", LAYOUT + 5: "two nodes share a column, or one has none",
    LISTS + 1: "the lists aren't those of the groups", LISTS + 2: "a launch visits a row twice or out of order",
    LISTS + 3: "a launch leaves rows outside its levels", LISTS + 4: "a launch mixes two levels",
    LISTS + 5: "a launch leaves out a row that gets a bit"}

_u8, _u32, _u64, _i64, _f64 = (ctypes.POINTER(t) for t in (ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int64,
                                                           ctypes.c_double))
_N, _M, _P, _S = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int32
_ROWS = (_N, _N, _u32, _u32, _M, _u32, _M, _u32, _u32)              # columns, rows, level, push_at, pushes, seeds
SIGNATURES: Dict[str, Tuple[Any, Sequence[Any]]] = {
    "sweep_abi": (ctypes.c_uint32, ()),
    "sweep_make": (_S, (_N, _M, _u32, _u32, _N, _M, _u32, ctypes.POINTER(_P), _u64, _f64)),
    "sweep_take": (_S, (_P, _u64, _u32, _u32, _u8, *(_u32,) * 8)),
    "sweep_free": (None, (_P,)),
    "sweep_check": (_S, (*_ROWS, _N, _u32)),
    "sweep_lists": (_S, (*_ROWS, _N, _M, ctypes.POINTER(_P), _u64)),
    "sweep_lists_take": (_S, (_P, _u64, _u64, _u32, _u64, _u32)),
    "sweep_lists_free": (None, (_P,)),
    "sweep_check_lists": (_S, (*_ROWS, _N, _M, _M, _u64, _M, _u32, _u64, _M, _u32, _u64)),
    "sweep_group": (_S, (_N, _M, _u32, _u32, _u32, _u32)),
    "sweep_reach": (_S, (_N, _i64, _i64, _M, _u32, _M, _u32, _u64, _M, _u32, _M, _u32, _M, _N, ctypes.POINTER(_P), _u64, _u64)),
    "sweep_reach_take": (_S, (_P, _u64, _u32, _u32, _u32)),
    "sweep_reach_free": (None, (_P,)),
}


class Unavailable(RuntimeError):
    """There is no library: no compiler, one that failed, or a file that isn't what was built."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unsafe(folder: Path) -> Optional[str]:
    """Why someone else could change what is in this folder, or put another in its place; None if nobody can."""
    try:
        whole = Path(folder).absolute()
        if whole.is_symlink() or not whole.is_dir():
            return f"{whole} isn't a folder of its own"
        for p in (whole, *whole.parents, *whole.resolve().parents):
            seen = p.lstat()
            if seen.st_uid not in (0, os.getuid()):
                return f"{p} is another user's"
            others = stat.S_IWGRP | stat.S_IWOTH
            if not stat.S_ISLNK(seen.st_mode) and seen.st_mode & others and (p == whole or not seen.st_mode & stat.S_ISVTX):
                return f"others can write to {p}"
    except OSError as e:
        return str(e)
    return None


def _cache() -> Optional[Path]:
    """The user's own place for it, or None if that isn't safe."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    folder = Path(base) / "unifyweaver" / "sweep_layout"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        return None
    return None if unsafe(folder) else folder


class Native:
    """The compiled library. ``about`` says what it was built from and with.

    ``cache`` is where it is kept: the user's cache if None, no place if "". A
    folder that is named has to be there, and safe; else this raises. ``more`` is C++ that
    is put behind the source, as ptx_search.py's is, and ``SIGNATURES`` has its functions too.
    """

    SIGNATURES = SIGNATURES

    def __init__(self, *, cxx: Optional[str] = None, flags: Sequence[str] = FLAGS, cache: Optional[str] = None,
                 source: Path = SOURCE, more: str = "") -> None:
        began = time.perf_counter()
        named = cxx or os.environ.get("CXX")
        found = shutil.which(named) if named else shutil.which("g++") or shutil.which("clang++")
        if not found:
            raise Unavailable(f"no C++ compiler: {named or 'g++ or clang++'}")
        try:
            version = subprocess.run([found, "--version"], capture_output=True, text=True, check=True, timeout=60).stdout
            code = source.read_bytes() + more.encode()
            compiler = _sha256(Path(found).resolve().read_bytes())
        except (OSError, subprocess.SubprocessError) as e:
            raise Unavailable(f"{type(e).__name__}: {e}") from e
        key = _sha256(json.dumps([ABI, _sha256(code), found, compiler, version, *flags]).encode())
        kept = _cache() if cache is None else Path(cache) if cache else None
        why = unsafe(kept) if cache else None
        if why:
            raise Unavailable(f"not a place to keep it: {why}")
        lib, built = self._kept(kept, key), False
        if lib is None:
            lib, built = self._build(found, flags, code), True
            if kept is not None:
                self._keep(kept, key, lib)
        # loaded from a copy of its own: what was hashed is what runs, and a kept file may be replaced
        with tempfile.TemporaryDirectory(prefix="sweep_layout_") as folder:
            path = Path(folder) / "sweep_layout.so"
            path.write_bytes(lib)
            try:
                self.lib = ctypes.CDLL(str(path))
                for name, (result, args) in self.SIGNATURES.items():
                    fn = getattr(self.lib, name)
                    fn.restype, fn.argtypes = result, args
            except (OSError, AttributeError) as e:
                raise Unavailable(f"the library doesn't load: {e}") from e
        if self.lib.sweep_abi() != ABI:
            raise Unavailable("the library has another interface")
        self.about = {"abi": ABI, "compiler": found, "compiler_sha256": compiler, "version": (version.splitlines() or [""])[0],
                      "flags": list(flags), "source_sha256": _sha256(code), "library_sha256": _sha256(lib), "built": built,
                      "kept": str(kept) if kept else None, "seconds": round(time.perf_counter() - began, 4)}

    @staticmethod
    def _build(cxx: str, flags: Sequence[str], code: bytes) -> bytes:
        with tempfile.TemporaryDirectory(prefix="sweep_layout_") as folder:
            src, out = Path(folder) / "sweep_layout.cpp", Path(folder) / "sweep_layout.so"
            src.write_bytes(code)
            try:
                done = subprocess.run([cxx, *flags, str(src), "-o", str(out)], capture_output=True, text=True, timeout=300)
            except (OSError, subprocess.SubprocessError) as e:
                raise Unavailable(f"{type(e).__name__}: {e}") from e
            if done.returncode:
                raise Unavailable(f"{cxx} failed: {done.stderr[-2000:]}")
            return out.read_bytes()

    @staticmethod
    def _kept(folder: Optional[Path], key: str) -> Optional[bytes]:
        """The library as it was built, if it is there and whole, and a file that only this user could write."""
        if folder is None:
            return None
        try:
            with os.fdopen(os.open(folder / key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as fh:
                seen = os.fstat(fh.fileno())
                if not stat.S_ISREG(seen.st_mode) or seen.st_uid != os.getuid() or seen.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    return None
                digest, _, lib = fh.read().partition(b"\n")
        except OSError:
            return None
        return lib if digest.decode("ascii", "replace") == _sha256(lib) else None

    @staticmethod
    def _keep(folder: Path, key: str, lib: bytes) -> None:
        """Its hash and then the library, in one file that is there whole or not at all."""
        try:
            fd, part = tempfile.mkstemp(dir=folder, prefix="part_")
        except OSError:
            return
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(_sha256(lib).encode() + b"\n" + lib)
            os.replace(part, folder / key)
        except OSError:
            Path(part).unlink(missing_ok=True)

    def layout(self, n: int, node: np.ndarray, nxt: np.ndarray, wanted: Optional[np.ndarray] = None) -> "NativeLayout":
        return NativeLayout(self, n, node, nxt, wanted)

    def reach(self, at: np.ndarray, used: np.ndarray, to: np.ndarray, lists: Mapping[int, np.ndarray], start: np.ndarray,
              most: float, links: bool = False) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
        """What ``start`` leads to over the rows ``at``, ``used``, ``to`` of a ``Rows``, with ``lists`` in
        place of some: (the nodes in order, each link of theirs as two places in that order if
        ``links``, the work that ``Work`` counts). None as soon as the work is over ``most``, a
        finite number from 0 on.

        The rows are those of the last update that took. Nobody else may write to them during the
        call, which lets other threads run: ``Live`` holds its engine's lock. What is read is held to
        the arrays, so a damaged row can't lead outside them. But one that isn't reached goes unseen,
        and nothing looks whether two rows overlap: ``Rows.check`` is there for that."""
        n = len(at)
        if not 0 <= most < float("inf"):
            raise ValueError("not a limit of work")
        if not (at.shape == used.shape == (n,) and at.dtype == used.dtype == np.int64 and to.dtype == np.uint32 and to.ndim == 1
                and all(x.flags.c_contiguous for x in (at, used, to)) and max(n, len(to)) <= S.MAX_ITEMS):
            raise ValueError("not the rows of a table")
        names = sorted(lists)
        other, new = _as_u32(np.array(names) if names else np.zeros(0, np.uint32)), [_as_u32(lists[x]) for x in names]
        other_at = np.cumsum([0, *map(len, new)]).astype(np.uint64)
        other_to, start = np.concatenate([np.zeros(0, np.uint32), *new]), _as_u32(start)
        made, sizes, work = _P(), np.zeros(2, np.uint64), np.zeros(1, np.uint64)
        status = self.lib.sweep_reach(n, _at(at), _at(used), len(to), _at(to), len(other), _at(other), _at(other_at), len(other_to),
                                      _at(other_to), len(start), _at(start), int(min(most, 2 ** 62)), links, ctypes.byref(made),
                                      _at(sizes), _at(work))
        if status == TOO_WIDE:
            return None
        _ok(status)
        try:
            nodes, many = (int(x) for x in sizes)
            if nodes > n or many > len(to) + len(other_to):
                raise AssertionError("sweep_layout: a search of sizes that can't be")
            out = np.empty(nodes, np.uint32), np.empty(many, np.uint32), np.empty(many, np.uint32)
            _ok(self.lib.sweep_reach_take(made, _at(sizes), *(_at(x) for x in out)))
        finally:
            self.lib.sweep_reach_free(made)
        return out[0].astype(np.int64), out[1], out[2], int(work[0])

    def csr(self, n: int, key: np.ndarray, val: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``ptx_sweep._csr``, for numbers that fit in 32 bits."""
        if not 0 <= n <= S.MAX_ITEMS or len(key) != len(val) or len(key) > S.MAX_ITEMS:
            raise ValueError("not a list of keys and values that fit")
        key, val = _as_u32(key), _as_u32(val)
        at, to = np.zeros(n + 1, np.uint32), np.empty(len(val), np.uint32)
        _ok(self.lib.sweep_group(n, len(key), _at(key), _at(val), _at(at), _at(to)))
        return at.astype(np.int64), to


def _at(x: np.ndarray) -> Any:
    return x.ctypes.data_as({np.dtype(np.uint32): _u32, np.dtype(np.uint64): _u64, np.dtype(np.uint8): _u8, np.dtype(np.int64): _i64,
                             np.dtype(np.float64): _f64}[x.dtype])


def _as_u32(x: np.ndarray) -> np.ndarray:
    """As the library reads it. A number that u32 doesn't hold is refused, not wrapped."""
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iu":
        raise ValueError("not a row of whole numbers")
    if x.dtype != np.uint32 and len(x) and not 0 <= int(x.min()) <= int(x.max()) < 2 ** 32:
        raise ValueError("a number doesn't fit in 32 bits")
    return np.ascontiguousarray(x, np.uint32)


def _ok(status: int, more: str = "") -> None:
    if status == 1:
        raise MemoryError("sweep_layout: out of memory")
    if status == 2:
        raise ValueError("sweep_layout: links or sizes that it can't take")
    if status:
        raise AssertionError(WRONG.get(status, f"sweep_layout: status {status}") + more)


class NativeLayout(S.Layout):
    """A ``Layout`` whose arrays and launches come from the library.

    The arrays are NumPy's own; nothing in the library outlives a call. They are
    read-only, and looked at again in every call that goes by them. Pushes and
    seeds are u32, as the card takes them; the rest is int64, as in ``Layout``.
    """

    def __init__(self, native: Native, n: int, node: np.ndarray, nxt: np.ndarray, wanted: Optional[np.ndarray] = None) -> None:
        self.native, self.list_bytes, lib = native, 0, native.lib
        began = time.perf_counter()
        node, nxt = (_as_u32(x) for x in self._given(n, node, nxt))
        some = _as_u32(np.zeros(0, np.uint32) if wanted is None else wanted)
        made, sizes, seconds = _P(), np.zeros(6, np.uint64), np.zeros(4)
        _ok(lib.sweep_make(n, len(node), _at(node), _at(nxt), wanted is not None, len(some), _at(some), ctypes.byref(made),
                           _at(sizes), _at(seconds)))
        try:
            m, rows, firsts, pushes, seeds, self.links = (int(x) for x in sizes)
            if m > n or rows > 2 * n or firsts > rows + 2 or max(pushes, seeds) > S.MAX_ITEMS or self.links > len(node):
                raise AssertionError("sweep_layout: a layout of sizes that can't be")
            lengths = {"comp": n, "size": m, "cyclic": m, "column": n, "row": m, "level": rows, "first_row": firsts,
                       "push_at": rows + 1, "push": pushes, "seed_row": seeds, "seed_col": seeds}
            got = {k: np.empty(v, np.uint8 if k == "cyclic" else np.uint32) for k, v in lengths.items()}
            room = np.array([n, m, rows, firsts, pushes, seeds], np.uint64)
            _ok(lib.sweep_take(made, _at(room), *(_at(x) for x in got.values())))
        finally:
            lib.sweep_free(made)
        self.n, self.columns, self.comps, self.rows = n, n if wanted is None else len(some), m, rows
        for k, x in got.items():
            x = x if k in ("push", "seed_row", "seed_col") else x.astype(bool if k == "cyclic" else np.int64)
            x.setflags(write=False)
            setattr(self, k, x)
        self.seconds = dict(zip(("loops", "levels", "columns", "rows"), seconds.tolist()))
        t = time.perf_counter()
        self.check()
        self.seconds.update(check=time.perf_counter() - t, whole=time.perf_counter() - began)

    def _rows(self) -> Tuple[Any, ...]:
        """What the library goes by, as it is now: columns, rows, level, push_at, push and the seeds, with their lengths."""
        level, push_at, push, seed_row, seed_col = (_as_u32(x) for x in (
            self.level, self.push_at, self.push, self.seed_row, self.seed_col))
        if (len(level), len(push_at), len(seed_row)) != (self.rows, self.rows + 1, len(seed_col)):
            raise AssertionError("the arrays don't have the lengths of the rows")
        if len(self.column) != self.n or self.columns != np.count_nonzero(self.column != S.NO_ROW):
            raise AssertionError("not as many columns as nodes that have one")
        return (self.columns, self.rows, _at(level), _at(push_at), len(push), _at(push), len(seed_row), _at(seed_row), _at(seed_col))

    def check(self) -> None:
        rows, column = self._rows(), _as_u32(self.column)
        _ok(self.native.lib.sweep_check(*rows, self.n, _at(column)))

    def launches(self, slices: int) -> Iterator[S.Launch]:
        """The same launches. The lists of 64 are made, and checked, at a time."""
        if slices < 1:
            raise ValueError("a launch has at least one slice")
        slices = min(slices, max(1, self.slices))             # more is the same, and fits in 32 bits
        width, most = slices * S.SLICE, 0
        self.seconds.update(touched=0.0, checked=0.0)
        for first in range(0, -(-self.slices // slices), BATCH):
            t = time.perf_counter()
            lists = self.lists(slices, first)
            u = time.perf_counter()
            self.check_lists(slices, first, *lists)
            self.seconds["touched"] += u - t
            self.seconds["checked"] += time.perf_counter() - u
            most = max(most, sum(x.nbytes for x in lists))
            self.list_bytes = most                            # the largest batch so far
            rows_at, rows, cuts_at, cuts = lists
            for k in range(len(rows_at) - 1):
                mine, at = rows[int(rows_at[k]):int(rows_at[k + 1])], (first + k) * width
                if not len(mine):
                    continue
                here = min(slices, self.slices - (first + k) * slices)
                edges = (at + np.arange(here + 1) * S.SLICE).astype(self.seed_col.dtype)    # or all of them are cast
                yield S.Launch(at, here, np.searchsorted(self.seed_col, edges), mine, cuts[int(cuts_at[k]):int(cuts_at[k + 1])])

    def lists(self, slices: int, first: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(where a launch's rows start, the rows, where its cuts start, the cuts) for 64 launches from ``first`` on."""
        lib, made, sizes = self.native.lib, _P(), np.zeros(3, np.uint64)
        _ok(lib.sweep_lists(*self._rows(), slices, first, ctypes.byref(made), _at(sizes)))
        try:
            groups, listed, cut = (int(x) for x in sizes)
            if groups > BATCH or listed > groups * self.rows or cut > groups * (self.rows + 1):
                raise AssertionError("sweep_layout: lists of sizes that can't be")
            out = (np.empty(groups + 1, np.uint64), np.empty(listed, np.uint32), np.empty(groups + 1, np.uint64),
                   np.empty(cut, np.uint32))
            _ok(lib.sweep_lists_take(made, _at(sizes), *(_at(x) for x in out)))
        finally:
            lib.sweep_lists_free(made)
        return out

    def check_lists(self, slices: int, first: int, rows_at: np.ndarray, rows: np.ndarray, cuts_at: np.ndarray,
                    cuts: np.ndarray) -> None:
        """``check_launch`` for all of them at once."""
        group = np.zeros(1, np.uint64)
        if len(rows_at) != len(cuts_at) or not len(rows_at):
            raise AssertionError(WRONG[LISTS + 1])
        bad = self.native.lib.sweep_check_lists(*self._rows(), slices, first, len(rows_at) - 1, _at(rows_at), len(rows), _at(rows),
                                                _at(cuts_at), len(cuts), _at(cuts), _at(group))
        _ok(bad, f" (launch {int(group[0])})" if bad > LISTS + 1 else "")


def differs(a: S.Layout, b: S.Layout) -> Optional[str]:
    """What two layouts don't have alike, or None."""
    for name in ("n", "columns", "links", "comps", "rows", "comp", "size", "cyclic", "column", "row", "level", "first_row",
                 "push_at", "push", "seed_row", "seed_col"):
        if not np.array_equal(getattr(a, name), getattr(b, name)):
            return name
    return None


def prepare(engine: str = "auto") -> Tuple[Optional[Native], str]:
    """(the library or None for NumPy, why). Only "auto" turns to NumPy by itself."""
    if engine not in ("auto", "native", "numpy"):
        raise ValueError(f"no such way to prepare a graph: {engine}")
    if engine == "numpy":
        return None, "asked for"
    try:
        return Native(), "asked for" if engine == "native" else "there is a compiler"
    except Unavailable as e:
        if engine == "native":
            raise
        return None, str(e)


# --------------------------------------------------------------------------
# A proof that doesn't ask who made it
# --------------------------------------------------------------------------
def need(so: Any, what: str) -> None:
    if not so:
        raise AssertionError(what)


def _in(x: Any, length: int, below: int, what: str, mark: Optional[int] = None) -> np.ndarray:
    """``x`` as int64, once it is a row of so many whole numbers from 0 up to below ``below``, or the mark."""
    x = np.asarray(x)
    need(x.ndim == 1 and x.dtype.kind in "iu" and len(x) == length, f"{what}: not {length} whole numbers")
    real = x if mark is None else x[x != mark]
    need(not len(real) or 0 <= int(real.min()) <= int(real.max()) < below, f"{what}: a number out of range")
    return x.astype(np.int64)


def _starts(x: Any, groups: int, many: int, what: str) -> np.ndarray:
    """Where each of the groups starts, and the end."""
    x = _in(x, groups + 1, many + 1, what)
    need(x[0] == 0 and x[-1] == many and (np.diff(x) >= 0).all(), f"{what}: not where groups start")
    return x


def certify(lay: S.Layout, node: np.ndarray, nxt: np.ndarray, wanted: Optional[np.ndarray] = None) -> None:
    """That ``lay`` is a right layout of the links ``node -> nxt``, from the definition.

    It takes the components and levels as claims and checks them, in place of
    working them out. Which column a node has is free, as long as no two share one.
    ``wanted`` are the nodes that have one, or all if None.
    Every array is held to its length, kind and range before it is an index."""
    n, m, rows = lay.n, lay.comps, lay.rows
    need(0 <= m <= n <= S.MAX_ITEMS and (m > 0) == (n > 0) and 0 <= rows <= 2 * n, "sizes that can't be")
    need(wanted is None or len(wanted) <= n, "a node is wanted twice")
    have = np.ones(n, bool)
    if wanted is not None:
        have = np.bincount(_in(wanted, len(wanted), n, "the wanted nodes"), minlength=n) == 1
        need(have.sum() == len(wanted), "a node is wanted twice")
    columns = int(have.sum())
    need(lay.columns == columns, "not a column for each node, or each that is wanted")
    node, nxt = np.asarray(node), np.asarray(nxt)
    node, nxt = _in(node, len(node), n, "the links"), _in(nxt, len(node), n, "the links")
    comp, size = _in(lay.comp, n, m, "comp"), _in(lay.size, m, n + 1, "size")
    row, level_of = _in(lay.row, m, rows, "row", S.NO_ROW), _in(lay.level, rows, m + 1, "level")
    need(lay.cyclic.dtype == bool and lay.cyclic.shape == (m,), "cyclic: not a mark for each component")
    push_at, push = _starts(lay.push_at, rows, len(lay.push), "push_at"), _in(lay.push, len(lay.push), rows, "push")
    seed_row = _in(lay.seed_row, len(lay.seed_row), rows, "seed_row")
    seed_col, column = _in(lay.seed_col, len(lay.seed_row), columns, "seed_col"), _in(lay.column, n, columns, "column", S.NO_ROW)

    least = np.full(m, n, np.int64)
    np.minimum.at(least, comp, np.arange(n))
    need((least < n).all() and (np.diff(least) > 0).all(), "components aren't numbered by their least node")
    need(np.array_equal(np.bincount(comp, minlength=m), size), "a component's size is wrong")
    inside = comp[node] == comp[nxt]
    cyclic = size > 1
    cyclic[comp[node[node == nxt]]] = True
    need(np.array_equal(cyclic, lay.cyclic), "a loop isn't known as one")
    need(lay.links == len(S._unique(node * n + nxt)) if n else lay.links == 0, "the number of links is wrong")

    # every member of a loop is reached from its least, and reaches it, by links inside
    out: Dict[int, List[int]] = {}
    back: Dict[int, List[int]] = {}
    for a, b in zip(node[inside].tolist(), nxt[inside].tolist()):
        out.setdefault(a, []).append(b)
        back.setdefault(b, []).append(a)
    for c in np.flatnonzero(size > 1).tolist():
        for links in (out, back):
            seen, todo = {int(least[c])}, [int(least[c])]
            while todo:
                for w in links.get(todo.pop(), ()):
                    if w not in seen:
                        seen.add(w)
                        todo.append(w)
            need(len(seen) == size[c], "a component's nodes don't all reach each other")

    # the levels: a link goes up, and from one below. So no two components reach each other, either
    pairs = S._unique(comp[node[~inside]] * m + comp[nxt[~inside]]) if m else node[:0]
    up, down = (pairs // m, pairs % m) if m else (pairs, pairs)
    loops, has = S._unique(down[size[down] > 1]), row != S.NO_ROW
    need(np.array_equal(S._unique(up), np.flatnonzero(has)), "a component with a link has no row, or one without has")
    need(rows == len(loops) + has.sum(), "the number of rows is wrong")
    need(np.array_equal(np.sort(row[has]), np.arange(len(loops), rows)), "two components share a row")
    level = np.zeros(m, np.int64)
    level[has] = level_of[row[has]]
    want = np.zeros(m, np.int64)
    np.maximum.at(want, up, level[down] + 1)
    need(np.array_equal(level, want), "a level isn't one over its highest child")
    need((level_of[:len(loops)] == 0).all() and (np.diff(level_of) >= 0).all(), "rows aren't in level order")
    top = int(level_of[-1]) if rows else -1
    need(np.array_equal(lay.first_row, np.searchsorted(level_of, np.arange(top + 2))), "a level doesn't start where it says")
    need(np.array_equal(column != S.NO_ROW, have), "a node without a column is wanted, or one with a column isn't")
    need(np.array_equal(np.sort(column[have]), np.arange(columns)), "two nodes share a column")
    members = np.full(m, S.NO_ROW, np.int64)
    members[loops] = np.arange(len(loops))

    def same(at: np.ndarray, to: np.ndarray, a: np.ndarray, b: np.ndarray, width: int, what: str) -> None:
        need(len(at) == len(to) == len(a), what)
        need(np.array_equal(np.sort(at * width + to), np.sort(a * width + b)), what)
    loop = size[down] > 1
    same(np.repeat(np.arange(rows), np.diff(push_at)), push,
         np.concatenate([row[down[has[down]]], members[down[loop]]]), np.concatenate([row[up[has[down]]], row[up[loop]]]),
         max(rows, 1), "a finished row doesn't go to its parents' rows, each once")
    of = np.flatnonzero(members[comp] != S.NO_ROW) if m else node[:0]
    bit_col = np.concatenate([column[least[down[~loop]]], column[of]])
    bit_row = np.concatenate([row[up[~loop]], members[comp[of]]])
    bits = bit_col != S.NO_ROW
    same(seed_col, seed_row, bit_col[bits], bit_row[bits], max(rows, 1), "the first bits aren't those of the links")
    need((np.diff(seed_col) >= 0).all(), "the first bits aren't in the order of their columns")


def certify_gather(pick: Any, gather: S.Gather, facts: np.ndarray) -> None:
    """That ``gather`` has just these facts, repeats too, each node's in the order given, and the
    right row for each node's count. Its layout is ``certify``'s, and has a column for every node."""
    facts, n, lay = np.asarray(facts), gather.n, gather.layout
    need(lay.columns == n and len(lay.column) == n and (lay.column != S.NO_ROW).all(), "not a column for each node")
    need(facts.ndim == 2 and facts.dtype.kind in "iu" and lay.n == n, "not the facts of these nodes")
    many = len(facts)
    asker, offered = (_in(facts[:, pick[k] - 1].astype(np.int64) - 1, many, n, "the facts") for k in ("asker", "offered"))
    at, to = _starts(gather.at, n, many, "at"), _in(gather.to, many, n, "to")
    # the facts in order, each at the next place of its node: one sort of (node, place in the facts)
    order = np.sort(asker * max(many, 1) + np.arange(many)) % max(many, 1)
    need(np.array_equal(np.repeat(np.arange(n), np.diff(at)), asker[order]), "a node doesn't have as many links as facts")
    need(np.array_equal(to, offered[order]), "a node's links aren't its facts, in their order")
    degree = np.zeros(n, np.int64)
    if pick["degree"]:
        nodes, times = np.unique(_in(facts[:, pick["degree"] - 1].astype(np.int64) - 1, many, n, "the facts"), return_counts=True)
        degree[nodes] = times
    need(np.array_equal(_in(gather.degree, n, many + 1, "degree"), degree), "a node's number of facts is wrong")
    row, comp = _in(lay.row, lay.comps, lay.rows, "row", S.NO_ROW), _in(lay.comp, n, lay.comps, "comp")
    need(np.array_equal(_in(gather.row_of, n, lay.rows, "row_of", S.NO_ROW), row[comp]), "a node reads another component's row")

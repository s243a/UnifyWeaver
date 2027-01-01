# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""``ptx_sweep.Layout`` prepared in C++ (docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md, section 9).

``Native().layout(n, node, next)`` is a ``Layout`` with the same arrays and the
same launches, made by sweep_layout.cpp. The class in ptx_sweep.py stays the
definition: it is what this is tested against, and what there is without a C++
compiler. Nothing about the program or the kernels depends on which one it was.

The library is built on first use, by g++ or clang++, and kept in the user's
cache. ``Unavailable`` says why there is none. Who wants NumPy instead then asks
for it, or for ``prepare("auto")``; ``Native`` never falls back by itself.

``certify`` proves a layout from the links alone, whoever made it.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import ptx_sweep as S

SOURCE = Path(__file__).with_suffix(".cpp")
FLAGS = ("-std=c++17", "-O3", "-Wall", "-Wextra", "-fvisibility=hidden", "-shared", "-fPIC")
ABI = 1
STATUS = {1: "out of memory", 2: "links that it can't take", 3: "the collapsed graph still has a loop", 4: "an unknown exception"}
BROKEN = {1: "rows aren't in level order", 2: "the pushes aren't grouped by row", 3: "a push doesn't go to a higher level",
          4: "a seed lies outside the rows and columns, or out of order", 5: "two nodes share a column"}
BAD_LIST = {1: "the lists aren't those of the groups", 2: "a launch visits a row twice or out of order",
            3: "a launch leaves rows outside its levels", 4: "a launch mixes two levels",
            5: "a launch leaves out a row that gets a bit"}

_u8, _u32, _u64, _f64 = (ctypes.POINTER(t) for t in (ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_double))
_N, _M, _P = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
SIGNATURES: Dict[str, Tuple[Any, Sequence[Any]]] = {
    "sweep_abi": (ctypes.c_uint32, ()),
    "sweep_make": (ctypes.c_int32, (_N, _M, _u32, _u32, ctypes.POINTER(_P), _u64, _f64)),
    "sweep_take": (None, (_P, _u32, _u32, _u8, *(_u32,) * 8)),
    "sweep_free": (None, (_P,)),
    "sweep_check": (ctypes.c_int32, (_N, _N, _u32, _u32, _M, _u32, _M, _u32, _u32, _u32)),
    "sweep_lists": (ctypes.c_int32, (_N, _N, _N, _u32, _u32, _u32, _M, _u32, _u32, ctypes.POINTER(_P), _u64)),
    "sweep_lists_take": (None, (_P, _u64, _u32, _u64, _u32)),
    "sweep_lists_free": (None, (_P,)),
    "sweep_check_lists": (ctypes.c_int32, (_N, _N, _N, _u32, _u32, _u32, _M, _u32, _u32, _M, _u64, _M, _u32, _u64, _M,
                                           _u32, _u64)),
    "sweep_group": (ctypes.c_int32, (_N, _M, _u32, _u32, _u32, _u32)),
}


class Unavailable(RuntimeError):
    """There is no library: no compiler, one that failed, or a file that isn't what was built."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache() -> Optional[Path]:
    """A folder that only this user can write to, or None."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    folder = Path(base) / "unifyweaver" / "sweep_layout"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        seen = folder.stat()
        if seen.st_uid != os.getuid() or seen.st_mode & (stat.S_IWGRP | stat.S_IWOTH) or not os.access(folder, os.W_OK):
            return None
    except OSError:
        return None
    return folder


class Native:
    """The compiled library. ``about`` says what it was built from and with.

    ``cache`` is where it is kept: the user's cache if None, no place if "".
    """

    def __init__(self, *, cxx: Optional[str] = None, flags: Sequence[str] = FLAGS, cache: Optional[str] = None,
                 source: Path = SOURCE) -> None:
        began = time.perf_counter()
        named = cxx or os.environ.get("CXX")
        found = shutil.which(named) if named else shutil.which("g++") or shutil.which("clang++")
        if not found:
            raise Unavailable(f"no C++ compiler: {named or 'g++ or clang++'}")
        try:
            version = subprocess.run([found, "--version"], capture_output=True, text=True, check=True, timeout=60).stdout
            code = source.read_bytes()
        except (OSError, subprocess.SubprocessError) as e:
            raise Unavailable(f"{type(e).__name__}: {e}") from e
        key = _sha256("\0".join([_sha256(code), found, version, *flags]).encode())
        kept = (Path(cache) if cache else None) if cache is not None else _cache()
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
                for name, (result, args) in SIGNATURES.items():
                    fn = getattr(self.lib, name)
                    fn.restype, fn.argtypes = result, args
            except (OSError, AttributeError) as e:
                raise Unavailable(f"the library doesn't load: {e}") from e
        if self.lib.sweep_abi() != ABI:
            raise Unavailable("the library has another interface")
        self.about = {"compiler": found, "version": version.splitlines()[0] if version else "", "flags": list(flags),
                      "source_sha256": _sha256(code), "library_sha256": _sha256(lib), "built": built,
                      "seconds": round(time.perf_counter() - began, 4)}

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
        """The library as it was built, if it is there and whole."""
        if folder is None:
            return None
        try:
            digest, _, lib = (folder / key).read_bytes().partition(b"\n")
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

    def layout(self, n: int, node: np.ndarray, nxt: np.ndarray) -> "NativeLayout":
        return NativeLayout(self, n, node, nxt)

    def csr(self, n: int, key: np.ndarray, val: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``ptx_sweep._csr``, for numbers that fit in 32 bits."""
        if not 0 <= n <= S.MAX_ITEMS or len(key) != len(val) or len(key) > S.MAX_ITEMS:
            raise ValueError("not a list of keys and values that fit")
        key, val = _as_u32(key), _as_u32(val)
        at, to = np.zeros(n + 1, np.uint32), np.empty(len(val), np.uint32)
        _ok(self.lib.sweep_group(n, len(key), _at(key), _at(val), _at(at), _at(to)))
        return at.astype(np.int64), to


def _at(x: np.ndarray) -> Any:
    return x.ctypes.data_as({np.dtype(np.uint32): _u32, np.dtype(np.uint64): _u64, np.dtype(np.uint8): _u8,
                             np.dtype(np.float64): _f64}[x.dtype])


def _as_u32(x: np.ndarray) -> np.ndarray:
    """As the library reads it. A number that u32 doesn't hold is refused, not wrapped."""
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iu":
        raise ValueError("not a row of whole numbers")
    if x.dtype != np.uint32 and len(x) and not 0 <= int(x.min()) <= int(x.max()) < 2 ** 32:
        raise ValueError("a number doesn't fit in 32 bits")
    return np.ascontiguousarray(x, np.uint32)


def _ok(status: int) -> None:
    if status == 1:
        raise MemoryError("sweep_layout: out of memory")
    if status:
        raise (ValueError if status == 2 else AssertionError)(f"sweep_layout: {STATUS.get(status, status)}")


class NativeLayout(S.Layout):
    """A ``Layout`` whose arrays and launches come from the library.

    The arrays are NumPy's own; nothing in the library outlives a call. Pushes
    and seeds are u32, as the card takes them; the rest is int64, as in ``Layout``.
    """

    def __init__(self, native: Native, n: int, node: np.ndarray, nxt: np.ndarray) -> None:
        self.native, lib = native, native.lib
        began = time.perf_counter()
        node, nxt = (_as_u32(x) for x in self._given(n, node, nxt))
        made, sizes, seconds = _P(), np.zeros(6, np.uint64), np.zeros(4)
        _ok(lib.sweep_make(n, len(node), _at(node), _at(nxt), ctypes.byref(made), _at(sizes), _at(seconds)))
        try:
            m, rows, firsts, pushes, seeds, self.links = (int(x) for x in sizes)
            lengths = {"comp": n, "size": m, "cyclic": m, "column": n, "row": m, "level": rows, "first_row": firsts,
                       "push_at": rows + 1, "push": pushes, "seed_row": seeds, "seed_col": seeds}
            got = {k: np.empty(v, np.uint8 if k == "cyclic" else np.uint32) for k, v in lengths.items()}
            lib.sweep_take(made, *(_at(x) for x in got.values()))
        finally:
            lib.sweep_free(made)
        self.n, self.comps, self.rows = n, m, rows
        for k, x in got.items():
            setattr(self, k, x if k in ("push", "seed_row", "seed_col") else x.astype(bool if k == "cyclic" else np.int64))
        self.seconds = dict(zip(("loops", "levels", "columns", "rows"), seconds.tolist()))
        t = time.perf_counter()
        self.check()
        self.seconds.update(check=time.perf_counter() - t, whole=time.perf_counter() - began)

    def _arrays(self) -> Tuple[np.ndarray, ...]:
        """What the library reads: level, push_at, push, seed_row, seed_col, as they are now."""
        out = tuple(_as_u32(x) for x in (self.level, self.push_at, self.push, self.seed_row, self.seed_col))
        if (len(out[0]), len(out[1]), len(out[3])) != (self.rows, self.rows + 1, len(out[4])):
            raise AssertionError("the arrays don't have the lengths of the rows")
        return out

    def check(self) -> None:
        level, push_at, push, seed_row, seed_col = self._arrays()
        column = _as_u32(self.column)
        if len(column) != self.n:
            raise AssertionError("not a column for each node")
        bad = self.native.lib.sweep_check(self.n, self.rows, _at(level), _at(push_at), len(push), _at(push), len(seed_row),
                                          _at(seed_row), _at(seed_col), _at(column))
        if bad:
            _ok(max(-bad, 0))
            raise AssertionError(BROKEN[bad])

    def launches(self, slices: int) -> Iterator[S.Launch]:
        """The same launches. All their lists are made, and checked, before the first."""
        if slices < 1:
            raise ValueError("a launch has at least one slice")
        t = time.perf_counter()
        slices = min(slices, max(1, self.slices))             # more is the same, and fits in 32 bits
        lists = self.lists(slices)
        self.seconds["touched"] = time.perf_counter() - t
        t = time.perf_counter()
        self.check_lists(slices, *lists)
        self.seconds["checked"] = time.perf_counter() - t
        rows_at, rows, cuts_at, cuts = lists
        width = slices * S.SLICE
        for g in range(len(rows_at) - 1):
            mine = rows[int(rows_at[g]):int(rows_at[g + 1])]
            if not len(mine):
                continue
            here = min(slices, self.slices - g * slices)
            edges = (g * width + np.arange(here + 1) * S.SLICE).astype(self.seed_col.dtype)    # or all of them are cast
            yield S.Launch(g * width, here, np.searchsorted(self.seed_col, edges), mine,
                           cuts[int(cuts_at[g]):int(cuts_at[g + 1])])

    def lists(self, slices: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(where a group's rows start, the rows, where its cuts start, the cuts)."""
        lib, made, sizes = self.native.lib, _P(), np.zeros(3, np.uint64)
        level, push_at, push, seed_row, seed_col = self._arrays()
        _ok(lib.sweep_lists(self.n, self.rows, slices, _at(level), _at(push_at), _at(push), len(seed_row), _at(seed_row),
                            _at(seed_col), ctypes.byref(made), _at(sizes)))
        try:
            groups, listed, cut = (int(x) for x in sizes)
            out = (np.empty(groups + 1, np.uint64), np.empty(listed, np.uint32), np.empty(groups + 1, np.uint64),
                   np.empty(cut, np.uint32))
            lib.sweep_lists_take(made, *(_at(x) for x in out))
        finally:
            lib.sweep_lists_free(made)
        return out

    def check_lists(self, slices: int, rows_at: np.ndarray, rows: np.ndarray, cuts_at: np.ndarray, cuts: np.ndarray) -> None:
        """``check_launch`` for all of them at once."""
        level, push_at, push, seed_row, seed_col = self._arrays()
        group = np.zeros(1, np.uint64)
        if len(rows_at) != len(cuts_at):
            raise AssertionError(BAD_LIST[1])
        bad = self.native.lib.sweep_check_lists(
            self.n, self.rows, slices, _at(level), _at(push_at), _at(push), len(seed_row), _at(seed_row), _at(seed_col),
            len(rows_at) - 1, _at(rows_at), len(rows), _at(rows), _at(cuts_at), len(cuts), _at(cuts), _at(group))
        if bad:
            _ok(max(-bad, 0))
            raise AssertionError(f"{BAD_LIST[bad]} (launch {int(group[0])})")


def differs(a: S.Layout, b: S.Layout) -> Optional[str]:
    """What two layouts don't have alike, or None."""
    for name in ("n", "links", "comps", "rows", "comp", "size", "cyclic", "column", "row", "level", "first_row",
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
def certify(lay: S.Layout, node: np.ndarray, nxt: np.ndarray) -> None:
    """That ``lay`` is a right layout of the links ``node -> nxt``, from the definition.

    It takes the components and levels as claims and checks them, in place of
    working them out. Which column a node has is free, as long as no two share one."""
    def need(so: Any, what: str) -> None:
        if not so:
            raise AssertionError(what)
    n, m, comp = lay.n, lay.comps, np.asarray(lay.comp)
    node, nxt = np.asarray(node, np.int64), np.asarray(nxt, np.int64)
    need(len(comp) == n and (not n or (comp.min() >= 0 and comp.max() == m - 1)), "a node is in no component")
    least = np.full(m, n, np.int64)
    np.minimum.at(least, comp, np.arange(n))
    need((least < n).all() and (np.diff(least) > 0).all(), "components aren't numbered by their least node")
    size = np.bincount(comp, minlength=m)
    need(np.array_equal(size, lay.size), "a component's size is wrong")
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
    row, rows, loops = np.asarray(lay.row), lay.rows, S._unique(down[size[down] > 1])
    has = row != S.NO_ROW
    need(np.array_equal(S._unique(up), np.flatnonzero(has)), "a component with a link has no row, or one without has")
    need(rows == len(loops) + has.sum() and len(lay.level) == rows, "the number of rows is wrong")
    need(np.array_equal(np.sort(row[has]), np.arange(len(loops), rows)), "two components share a row")
    level = np.zeros(m, np.int64)
    level[has] = np.asarray(lay.level)[row[has]]
    want = np.zeros(m, np.int64)
    np.maximum.at(want, up, level[down] + 1)
    need(np.array_equal(level, want), "a level isn't one over its highest child")
    need((np.asarray(lay.level)[:len(loops)] == 0).all() and (np.diff(lay.level) >= 0).all(), "rows aren't in level order")
    top = int(lay.level[-1]) if rows else -1
    need(np.array_equal(lay.first_row, np.searchsorted(lay.level, np.arange(top + 2))), "a level doesn't start where it says")

    column = np.asarray(lay.column)
    need(np.array_equal(np.sort(column), np.arange(n)), "two nodes share a column")
    members = np.full(m, S.NO_ROW, np.int64)
    members[loops] = np.arange(len(loops))

    def same(at: np.ndarray, to: np.ndarray, a: np.ndarray, b: np.ndarray, width: int, what: str) -> None:
        need(len(at) == len(to) == len(a), what)
        need(np.array_equal(np.sort(at.astype(np.int64) * width + to), np.sort(a * width + b)), what)
    loop = size[down] > 1
    need(lay.push_at[0] == 0 and lay.push_at[-1] == len(lay.push) and (np.diff(lay.push_at) >= 0).all(), "pushes aren't grouped")
    same(np.repeat(np.arange(rows), np.diff(lay.push_at)), lay.push,
         np.concatenate([row[down[has[down]]], members[down[loop]]]), np.concatenate([row[up[has[down]]], row[up[loop]]]),
         max(rows, 1), "a finished row doesn't go to its parents' rows, each once")
    of = np.flatnonzero(members[comp] != S.NO_ROW) if m else node[:0]
    same(lay.seed_col, lay.seed_row, np.concatenate([column[least[down[~loop]]], column[of]]),
         np.concatenate([row[up[~loop]], members[comp[of]]]), max(rows, 1), "the first bits aren't those of the links")
    need((np.diff(lay.seed_col.astype(np.int64)) >= 0).all(), "the first bits aren't in the order of their columns")

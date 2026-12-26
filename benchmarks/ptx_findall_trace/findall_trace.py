#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Workload traces for bounded findall/3 row kernels (findall design-space
doc, section 7 step 3).

Each config pairs a findall/3 predicate with a count control on the same
facts, key mode and rows ([dot]: the control shares the enumeration and
skips template collection and packing, so findall minus count is the extra
cost of producing a list, not "pure packing"):

    kids(F, L)  :- findall(C, child(F, C), L).        nkids(F, N)  :- aggregate_all(count, child(F, _), N).
    items(F, L) :- findall(I, placed(F, I), L).       nitems(F, N) :- aggregate_all(count, placed(F, _), N).
    ups(X, L)   :- findall(A, anc(X, A), L).          nups(X, N)   :- aggregate_all(count, anc(X, _), N).

with ``anc/2`` the bounded parent walk at ``max_depth(K)``.

Stages (run from the repo root):

    # Counts only, safe to share: sizes, fan-out bins, depth.
    python3 benchmarks/ptx_findall_trace/findall_trace.py stats --private-edges E.tsv [--private-placements P.tsv]

    # CPU: lower every config, IR ops, PTX instructions, emitted slots,
    # reference vs SWI oracle and simulator on a stratified row sample.
    python3 benchmarks/ptx_findall_trace/findall_trace.py size --synthetic powerlaw:4096 ... --out size.jsonl

    # GPU (CUDA): one fresh subprocess per config pair, RAM and wall caps.
    python3 benchmarks/ptx_findall_trace/findall_trace.py gpu --synthetic powerlaw:4096 ... --out gpu.jsonl

Step 4 (stable packing, PTX_PREDICATE_BODIES.md section 10.7): ``findall``
is lowered with ``--pack`` (``store``, the default, or ``select``).
``--compare`` adds the other packing as the role ``select`` next to
``findall`` (store) and ``count``; on the GPU, ``--jit-levels auto,1`` times
each kernel at each level in the same child, and ``--cold-alone`` also loads
each role in its own fresh process for cold JIT time and RSS ([dot]).
``--reads both`` with ``--compare`` times each packing with guarded value
reads (the default, roles ``findall`` and ``select``) and with every value
cell read (``findall_all`` and ``select_all``); the count control always
reads as before.

Step 5 (section 10.9): ``--folds`` adds, on ``kids`` with a distance for each
child, ``total`` (a list of child-distance pairs folded with ``foldl/4``) and
its control ``sum`` (``aggregate_all(sum(D), ...)``, the same answer), then
``nearest`` (a fold that keeps the pair) and ``pairs`` (the list as an output).

Step 5 (section 10.10): ``--items`` adds, on the same distances, ``kept`` (the
items of the list under 0, counted with ``member/2``) and its control ``scan``
(the same count straight from the facts), then ``first`` (the first such child,
by ``once/1``).

Private data (``--private-edges``/``--private-placements``) stays on the
machine: facts and rows are kept in memory or in ``--scratch`` (default
``~/.cache/ptx_findall_trace``, outside the repo) and every record written
to ``--out`` holds counts and timings only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

READERS = ("length", "last", "span")          # --consumers: a list read in the row (section 10.8)
FOLDS = ("sum", "total", "nearest", "pairs")  # --folds: lists of pairs and foldl/4 (section 10.9)
ITEMS = ("scan", "kept", "first")             # --items: member/2 over the list (section 10.10)
EXTRAS = ("select", "findall_all", "select_all", *READERS, *FOLDS, *ITEMS)
ROLES = ("findall", "count", *EXTRAS)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import workloads as W  # noqa: E402
from unifyweaver.targets.wam_circuit_py import ptx_rows as R  # noqa: E402

PREDS = {
    # name: (findall pred, count pred, table)
    "kids": ("kids/2", "nkids/2", "child"),
    "items": ("items/2", "nitems/2", "placed"),
    "ups": ("ups/2", "nups/2", "parent"),
}


# --------------------------------------------------------------------------
# Programs and the Python reference
# --------------------------------------------------------------------------
def program(pred: str, *, n: int, s: int, m: int, k: int) -> Tuple[str, str]:
    """(program text, facts table) for a findall pred and its count control."""
    head = f":- ptx_id_domain({n}).\n"
    if pred == "kids":
        return head + f"""
:- ptx_table(child/2, [max_answers({s})]).
:- mode(kids(+, -)).
:- ptx_id_inputs(kids/2, [1]).
:- ptx_list_output(kids/2, 2, max_length({m})).
kids(F, L) :- findall(C, child(F, C), L).
:- mode(nkids(+, -)).
:- ptx_id_inputs(nkids/2, [1]).
nkids(F, N) :- aggregate_all(count, child(F, _), N).
""", "child"
    if pred == "items":
        return head + f"""
:- ptx_table(placed/2, [max_answers({s})]).
:- mode(items(+, -)).
:- ptx_id_inputs(items/2, [1]).
:- ptx_list_output(items/2, 2, max_length({m})).
items(F, L) :- findall(I, placed(F, I), L).
:- mode(nitems(+, -)).
:- ptx_id_inputs(nitems/2, [1]).
nitems(F, N) :- aggregate_all(count, placed(F, _), N).
""", "placed"
    if pred == "ups":
        return head + f"""
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_bound(anc/2, max_depth({k})).
anc(X, X).
anc(X, A) :- parent(X, P), anc(P, A).
:- mode(ups(+, -)).
:- ptx_id_inputs(ups/2, [1]).
:- ptx_list_output(ups/2, 2, max_length({m})).
ups(X, L) :- findall(A, anc(X, A), L).
:- mode(nups(+, -)).
:- ptx_id_inputs(nups/2, [1]).
nups(X, N) :- aggregate_all(count, anc(X, _), N).
""", "parent"
    raise ValueError(pred)


def readers(pred: str) -> str:
    """The list consumers of ``--consumers`` on ``pred``'s own goal: the
    length of the list, its last element (an index known only in the row)
    and two reads of one list, last minus first; -1 when the list is empty.
    None of the lists is a kernel output."""
    goal = {"kids": "child(X, V)", "items": "placed(X, V)", "ups": "anc(X, V)"}[pred]
    return f"""
:- mode(length_of(+, -)).
:- ptx_id_inputs(length_of/2, [1]).
length_of(X, N) :- findall(V, {goal}, L), length(L, N).
:- mode(last_of(+, -)).
:- ptx_id_inputs(last_of/2, [1]).
last_of(X, E) :- findall(V, {goal}, L), length(L, N), ( nth1(N, L, E0) -> E = E0 ; E = -1 ).
:- mode(span_of(+, -)).
:- ptx_id_inputs(span_of/2, [1]).
span_of(X, D) :-
    findall(V, {goal}, L), length(L, N),
    ( nth0(0, L, A), nth1(N, L, E) -> D is E - A ; D = -1 ).
"""


def distance(x: int, c: int) -> int:
    """A made-up distance of child ``c`` from ``x``, -500 to 500."""
    return (7919 * c + 104729 * x) % 1001 - 500


def edge_distance(w: W.Workload, x: int, c: int) -> int:
    """``distance`` by the nodes' first IDs, so a renumbered graph keeps it."""
    return distance(w.names[x], w.names[c]) if w.names else distance(x, c)


def folds(w: W.Workload, s: int, m: int) -> Tuple[str, str]:
    """The ``--folds`` predicates, and their facts: hop/3 is child/2 with a
    distance. ``sum`` and ``total`` give the same answer."""
    text = f"""
:- ptx_table(hop/3, [max_answers({s}), ids([2])]).
:- mode(sum_of(+, -)).
:- ptx_id_inputs(sum_of/2, [1]).
sum_of(X, T) :- aggregate_all(sum(D), hop(X, _, D), T).
:- mode(total_of(+, -)).
:- ptx_id_inputs(total_of/2, [1]).
total_of(X, T) :- findall(C-D, hop(X, C, D), L), foldl(add_distance, L, 0, T).
add_distance(_-D, A0, A) :- A is A0 + D.
:- mode(nearest_of(+, -)).
:- ptx_id_inputs(nearest_of/2, [1]).
nearest_of(X, C) :-
    findall(C1-D1, hop(X, C1, D1), L),
    ( nth0(0, L, C0-D0) -> foldl(closer, L, C0-D0, C-_) ; C = -1 ).
closer(C-D, C0-D0, C1-D1) :- ( D < D0 -> C1 = C, D1 = D ; C1 = C0, D1 = D0 ).
:- mode(pairs_of(+, -)).
:- ptx_id_inputs(pairs_of/2, [1]).
:- ptx_list_output(pairs_of/2, 2, max_length({m})).
pairs_of(X, L) :- findall(C-D, hop(X, C, D), L).
"""
    return text, " ".join(f"hop({p}, {c}, {edge_distance(w, p, c)})." for p, c in w.child)


def items(w: W.Workload, s: int) -> Tuple[str, str]:
    """The ``--items`` predicates, and their facts, those of ``--folds`` under
    another name. ``scan`` and ``kept`` give the same answer."""
    text = f"""
:- ptx_table(step/3, [max_answers({s}), ids([2])]).
:- mode(scan_of(+, -)).
:- ptx_id_inputs(scan_of/2, [1]).
scan_of(X, N) :- aggregate_all(count, ( step(X, _, D), D < 0 ), N).
:- mode(kept_of(+, -)).
:- ptx_id_inputs(kept_of/2, [1]).
kept_of(X, N) :-
    findall(C-D, step(X, C, D), L), aggregate_all(count, ( member(_-D1, L), D1 < 0 ), N).
:- mode(first_of(+, -)).
:- ptx_id_inputs(first_of/2, [1]).
first_of(X, C) :-
    findall(C1-D1, step(X, C1, D1), L), ( member(C0-D, L), D < 0 -> C = C0 ; C = -1 ).
"""
    return text, " ".join(f"step({p}, {c}, {edge_distance(w, p, c)})." for p, c in w.child)


class Reference:
    """Every row's answer from the facts, in SWI's order, for the whole batch."""

    def __init__(self, w: W.Workload, pred: str, m: int, k: int) -> None:
        self.w, self.pred, self.m, self.k = w, pred, m, k
        if pred == "kids":
            self.lists = w.children()
        elif pred == "items":
            self.lists = w.items()
        else:
            par = w.parent_of()
            self.lists = {}
            depth = W.depths(w)
            for x in range(1, w.n + 1):
                path, y = [x], x
                while y in par and len(path) <= k + 1:
                    y = par[y]
                    path.append(y)
                self.lists[x] = path if depth[x] <= k else None   # None: past the bound

    def live(self, x: int) -> int:
        """Proofs findall/3 would collect (the bounded walk's count when complete)."""
        v = self.lists.get(x, [])
        return len(v) if v is not None else self.k + 2

    def findall(self, x: int) -> Dict[str, Any]:
        v = self.lists.get(x, [])
        if v is None or len(v) > self.m:
            return {"status": "incomplete", "outputs": None, "bad": 0}
        return {"status": "ok", "outputs": [list(v)], "bad": 0}

    def count(self, x: int) -> Dict[str, Any]:
        v = self.lists.get(x, [])
        if v is None:
            return {"status": "incomplete", "outputs": None, "bad": 0}
        return {"status": "ok", "outputs": [len(v)], "bad": 0}

    def last(self, x: int) -> Dict[str, Any]:
        v = self.lists.get(x, [])
        if v is None:
            return {"status": "incomplete", "outputs": None, "bad": 0}
        return {"status": "ok", "outputs": [v[-1] if v else -1], "bad": 0}

    def span(self, x: int) -> Dict[str, Any]:
        v = self.lists.get(x, [])
        if v is None:
            return {"status": "incomplete", "outputs": None, "bad": 0}
        return {"status": "ok", "outputs": [v[-1] - v[0] if v else -1], "bad": 0}

    def fold(self, role: str, x: int) -> Dict[str, Any]:
        """The ``--folds`` roles (``kids`` only, whose lists are complete)."""
        pairs = [[c, edge_distance(self.w, x, c)] for c in self.lists.get(x, [])]
        if role == "pairs":
            if len(pairs) > self.m:
                return {"status": "incomplete", "outputs": None, "bad": 0}
            out: Any = pairs
        elif role == "nearest":
            out = min(pairs, key=lambda e: e[1])[0] if pairs else -1     # the first that ties
        else:
            out = sum(d for _c, d in pairs)
        return {"status": "ok", "outputs": [out], "bad": 0}

    def item(self, role: str, x: int) -> Dict[str, Any]:
        """The ``--items`` roles (``kids`` only)."""
        near = [c for c in self.lists.get(x, []) if edge_distance(self.w, x, c) < 0]
        out = (near[0] if near else -1) if role == "first" else len(near)
        return {"status": "ok", "outputs": [out], "bad": 0}

    def want(self, role: str, x: int) -> Dict[str, Any]:
        """The answer of a role; a list's length is the count, whatever M is."""
        if role in ("count", "length"):
            return self.count(x)
        if role in FOLDS:
            return self.fold(role, x)
        if role in ITEMS:
            return self.item(role, x)
        return {"last": self.last, "span": self.span}.get(role, self.findall)(x)


def same(got: Dict[str, Any], want: Dict[str, Any]) -> bool:
    if got["status"] != want["status"] or int(got.get("bad", 0)) != int(want.get("bad", 0)):
        return False
    if want["status"] == "ok" and not int(want.get("bad", 0)):
        return R._ints(got["outputs"]) == R._ints(want["outputs"])
    return True


def stratified(w: W.Workload, ref: Reference, m: int, n_random: int, seed: int) -> List[int]:
    """Rows for the SWI and simulator checks: the widest key (hub), keys at
    M and M + 1 live answers, an empty key, a repeated-witness key, and a
    seeded uniform draw ([dot])."""
    rng = random.Random(seed)
    keys = list(range(1, w.n + 1))
    picks: List[int] = []

    def first(pred):
        for x in keys:
            if pred(x) and x not in picks:
                picks.append(x)
                return

    first(lambda x: ref.live(x) == max(ref.live(y) for y in keys))
    first(lambda x: ref.live(x) == m)
    first(lambda x: ref.live(x) == m + 1)
    first(lambda x: ref.live(x) == 0)
    first(lambda x: ref.lists.get(x) and len(set(ref.lists[x])) < len(ref.lists[x]))
    pool = [x for x in w.rows if x not in picks]
    picks += rng.sample(pool, min(n_random, len(pool)))
    return picks


# --------------------------------------------------------------------------
# Workload selection
# --------------------------------------------------------------------------
def build_workloads(args) -> List[W.Workload]:
    out: List[W.Workload] = []
    for spec in args.synthetic or []:
        parts = spec.split(":")
        fam = parts[0]
        nodes = int(parts[1]) if len(parts) > 1 else 4096
        width = int(parts[2]) if len(parts) > 2 else 16
        seed = int(parts[3]) if len(parts) > 3 else 0
        hist = None
        if fam == "matched":
            hist = json.loads(Path(args.histogram).read_text())["fanout_bins"]
        w = W.synthetic(fam, nodes=nodes, width=width, seed=seed, histogram=hist)
        w.name = spec
        out.append(w)
    if args.private_edges:
        out.append(W.load_private(args.private_edges, args.private_placements))
    final: List[W.Workload] = []
    for w in out:
        final.append(w)
        for k in args.trim or []:
            final.append(W.trim(w, k))
        for h in args.hub or []:
            final.append(W.add_hub(w, h))
    return final


def m_values(spec: str, ref_full: int) -> List[int]:
    out = []
    for tok in spec.split(","):
        out.append(ref_full if tok == "full" else int(tok))
    return sorted(set(out))


def configs(args, w: W.Workload) -> List[Dict[str, Any]]:
    cfgs = []
    depth = W.depths(w)
    for pred in args.preds.split(","):
        if pred == "items" and not w.placed:
            continue
        if pred == "ups" and (w.trimmed or w.hub):
            continue        # trimming or a hub changes the tree, not the walk's workload
        if pred == "ups":
            k = args.K if args.K is not None else max(depth[x] for x in w.rows)
            full = max(min(depth[x], k) + 1 for x in w.rows)
            s = 1
        else:
            k = 0
            table = "child" if pred == "kids" else "placed"
            s = max(1, w.max_per_key(table))
            groups = w.children() if pred == "kids" else w.items()
            full = max([len(groups.get(x, [])) for x in w.rows] + [1])
        for m in [v for v in m_values(args.M, full) if v <= full]:
            cfgs.append({"workload": w.name, "private": w.private, "trimmed": w.trimmed,
                         "hub": w.hub, "pred": pred, "S_declared": s, "M": m, "K": k,
                         "M_full": full})
    return cfgs


def facts_for(w: W.Workload, table: str) -> str:
    return w.facts(table)


def cfg_key(c: Dict[str, Any]) -> str:
    return f"{c['workload']}|t{c['trimmed']}|h{c['hub']}|{c['pred']}|M{c['M']}|K{c['K']}"


# --------------------------------------------------------------------------
# size (CPU)
# --------------------------------------------------------------------------
def ptx_instructions(ptx: str) -> int:
    n = 0
    for line in ptx.splitlines():
        t = line.strip()
        if not t or t.startswith(("//", ".", "{", "}")) or t.endswith(":"):
            continue
        n += 1
    return n


def classifier_slots(text: str, pi: str) -> Optional[int]:
    """The classifier's slots(N) for the findall or count label of ``pi``."""
    done = subprocess.run(["swipl", str(HERE / "classify_slots.pl")], input=f"{pi}.\n{text}",
                          capture_output=True, text=True, cwd=str(REPO))
    try:
        a, b = done.stdout.split()
        vals = json.loads(a) + json.loads(b)
        return max(vals) if vals else None
    except ValueError:
        return None


def lower_pair(w: W.Workload, c: Dict[str, Any], *, pack: str = "store",
               compare: bool = False, reads: str = "guarded",
               consumers: bool = False, fold: bool = False,
               item: bool = False, only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The findall kernel and its count control, and with ``compare`` the
    select packing as a third role (``pack`` is then ``store``). ``reads``
    is ``list_reads``, or ``both``: every list role again with ``all``.
    ``consumers`` adds the readers of a list the row keeps, ``fold`` and
    ``item`` the ``--folds`` and ``--items`` roles (``kids`` only); ``only``
    lowers just the named roles."""
    text, table = program(c["pred"], n=w.n, s=c["S_declared"], m=c["M"], k=c["K"])
    if consumers:
        text += readers(c["pred"])
    facts = facts_for(w, table)
    fold = fold and c["pred"] == "kids"
    if fold:
        more, hops = folds(w, c["S_declared"], c["M"])
        text, facts = text + more, facts + " " + hops
    item = item and c["pred"] == "kids"
    if item:
        more, steps = items(w, c["S_declared"])
        text, facts = text + more, facts + " " + steps
    fpred, cpred, _ = PREDS[c["pred"]]
    out: Dict[str, Any] = {"text": text, "facts": facts}
    if compare and pack != "store":
        raise ValueError("--compare is store against select: leave --pack at store")
    if reads == "both" and not compare:
        raise ValueError("--reads both needs --compare")
    first = "guarded" if reads == "both" else reads
    roles = [("findall", fpred, {"list_pack": pack, "list_reads": first}), ("count", cpred, {})]
    if compare:
        roles.append(("select", fpred, {"list_pack": "select", "list_reads": first}))
    if reads == "both":
        roles += [(f"{r}_all", fpred, {"list_pack": p, "list_reads": "all"})
                  for r, p in (("findall", "store"), ("select", "select"))]
    if consumers:
        roles += [(r, f"{r}_of/2", {"list_reads": first}) for r in READERS]
    if fold:
        roles += [(r, f"{r}_of/2", {} if r == "sum" else {"list_reads": first}) for r in FOLDS]
    if item:
        roles += [(r, f"{r}_of/2", {} if r == "scan" else {"list_reads": first}) for r in ITEMS]
    for role, p, options in roles:
        if only is not None and role not in only:
            continue
        t0 = time.perf_counter()
        try:
            e = R.lower([], p, facts, program_text=text, options=options)
        except Exception as exc:  # a refusal or a lowering failure is a result too
            out[role] = {"error": type(exc).__name__, "reason": str(exc)[:300],
                         "lower_s": round(time.perf_counter() - t0, 3)}
            continue
        lower_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        rp = R.RowPredicate(e)
        emit_s = time.perf_counter() - t0
        tables = [t["name"] for t in e["case"]["decls"]["tables"]]
        slots = sum(1 for t in tables if t.endswith("_present"))   # physical table width
        out[role] = {"export": e, "rp": rp, "ir_ops": len(e["case"]["ops"]),
                     "S_classifier": classifier_slots(text, p),
                     "ptx_instr": ptx_instructions(rp.ptx), "slot_tables": slots,
                     "table_cells": len(rp.host_tables), "lower_s": round(lower_s, 3),
                     "emit_s": round(emit_s, 3)}
    return out


def size_stage(args) -> None:
    ws = build_workloads(args)
    sink = open(args.out, "a") if args.out else None
    for w in ws:
        summ = W.summary(w)
        rec0 = {"kind": "workload", **summ}
        emit(rec0, sink)
        for c in configs(args, w):
            ref = Reference(w, c["pred"], c["M"], c["K"])
            live = [ref.live(x) for x in w.rows]
            rec: Dict[str, Any] = {"kind": "size", **c, "live": W.live_stats(live),
                                   "share_over_M": round(sum(1 for v in live if v > c["M"]) / len(live), 4)}
            pair = lower_pair(w, c, pack=args.pack, compare=args.compare, reads=args.reads,
                              consumers=args.consumers, fold=args.folds, item=args.items)
            rec["pack"], rec["reads"] = args.pack, args.reads
            for role in [r for r in ROLES if r in pair]:
                r = pair[role]
                rec[role] = {k: v for k, v in r.items() if k not in ("export", "rp")}
            if "rp" in pair["findall"] and "rp" in pair["count"]:
                rec["delta_ir_ops"] = pair["findall"]["ir_ops"] - pair["count"]["ir_ops"]
                rec["delta_ptx_instr"] = pair["findall"]["ptx_instr"] - pair["count"]["ptx_instr"]
                rec["parity"] = parity(w, c, ref, pair, args)
            emit(rec, sink)
    if sink:
        sink.close()


def parity(w, c, ref, pair, args) -> Dict[str, Any]:
    rows = stratified(w, ref, c["M"], args.sample, args.seed)
    fpred, cpred, _ = PREDS[c["pred"]]
    res: Dict[str, Any] = {"rows": len(rows)}
    want_f = [ref.findall(x) for x in rows]
    want_c = [ref.count(x) for x in rows]
    if not args.no_oracle:
        t0 = time.perf_counter()
        of = R.oracle([], fpred, pair["facts"], [[x] for x in rows], program_text=pair["text"])
        oc = R.oracle([], cpred, pair["facts"], [[x] for x in rows], program_text=pair["text"])
        res["oracle_s"] = round(time.perf_counter() - t0, 2)
        res["ref_vs_swi"] = sum(same(g, wt) for g, wt in zip(of, want_f)) + \
            sum(same(g, wt) for g, wt in zip(oc, want_c))
        res["of"] = 2 * len(rows)
        for role in [r for r in (*READERS, *FOLDS, *ITEMS) if r in pair]:
            os_ = R.oracle([], f"{role}_of/2", pair["facts"], [[x] for x in rows],
                           program_text=pair["text"])
            res["ref_vs_swi"] += sum(same(g, ref.want(role, x)) for g, x in zip(os_, rows))
            res["of"] += len(rows)
    # The simulator costs about a microsecond per instruction per row.
    budget = max(4, int(args.sim_budget / max(1, pair["findall"]["ptx_instr"])))
    srows = rows[:budget]
    t0 = time.perf_counter()
    sf = pair["findall"]["rp"].run_cpu([[x] for x in srows])
    sc = pair["count"]["rp"].run_cpu([[x] for x in srows])
    res["sim_rows"] = len(srows)
    res["sim_s"] = round(time.perf_counter() - t0, 2)
    res["sim_vs_ref"] = sum(same(g, ref.findall(x)) for g, x in zip(sf, srows)) + \
        sum(same(g, ref.count(x)) for g, x in zip(sc, srows))
    res["sim_of"] = 2 * len(srows)
    for role in EXTRAS:
        if "rp" not in pair.get(role, {}):
            continue
        n = max(4, int(args.sim_budget / max(1, pair[role]["ptx_instr"])))
        ss = pair[role]["rp"].run_cpu([[x] for x in rows[:n]])
        res[f"{role}_rows"] = len(ss)
        res["sim_vs_ref"] += sum(same(g, ref.want(role, x)) for g, x in zip(ss, rows))
        res["sim_of"] += len(ss)
    res["ok"] = res["sim_vs_ref"] == res["sim_of"] and res.get("ref_vs_swi", 0) == res.get("of", 0)
    return res


def emit(rec: Dict[str, Any], sink) -> None:
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    if sink:
        sink.write(line + "\n")
        sink.flush()


# --------------------------------------------------------------------------
# gpu (CUDA), parent side
# --------------------------------------------------------------------------
def rss_kb(pid: int) -> int:
    """Resident set of a process and its children (kB), from /proc."""
    total = 0
    try:
        out = subprocess.run(["ps", "-o", "rss=", "--ppid", str(pid)], capture_output=True, text=True)
        total += sum(int(x) for x in out.stdout.split() if x.isdigit())
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return total


def gpu_stage(args) -> None:
    ws = build_workloads(args)
    scratch = Path(os.path.expanduser(args.scratch))
    scratch.mkdir(parents=True, exist_ok=True)
    sink = open(args.out, "a") if args.out else None
    t_stage = time.perf_counter()
    for w in ws:
        emit({"kind": "workload", **W.summary(w)}, sink)
        for c in configs(args, w):
            if time.perf_counter() - t_stage > args.stage_budget_s:
                emit({"kind": "skipped", **c, "reason": "stage wall budget"}, sink)
                continue
            pair = lower_pair(w, c, pack=args.pack, compare=args.compare, reads=args.reads,
                              consumers=args.consumers, fold=args.folds, item=args.items)
            base = {"kind": "gpu", **c, "pack": args.pack, "reads": args.reads,
                    "findall_ir_ops": pair["findall"].get("ir_ops"),
                    "count_ir_ops": pair["count"].get("ir_ops")}
            if "export" not in pair["findall"] or "export" not in pair["count"]:
                emit({**base, "outcome": "lowering_refused",
                      "findall": {k: v for k, v in pair["findall"].items() if k not in ("export", "rp")},
                      "count": {k: v for k, v in pair["count"].items() if k not in ("export", "rp")}}, sink)
                continue
            roles = ["findall", "count"]
            if pair["findall"]["ir_ops"] > args.max_ops:
                # The count control still runs: if it alone hits a cap, that
                # points at proof iteration rather than packing ([dot]).
                roles = ["count"]
                base["findall_outcome"] = f"not_attempted: IR ops over --max-ops {args.max_ops}"
            for extra in [r for r in EXTRAS if r in pair]:
                base[f"{extra}_ir_ops"] = pair[extra].get("ir_ops")
                if "export" not in pair[extra]:
                    base[f"{extra}_outcome"] = pair[extra].get("reason")
                elif pair[extra]["ir_ops"] > args.max_ops:
                    base[f"{extra}_outcome"] = f"not_attempted: IR ops over --max-ops {args.max_ops}"
                else:
                    roles.append(extra)
            specs = role_specs(roles, {r: pair[r]["ir_ops"] for r in roles}, args)
            if pair["count"]["ir_ops"] > args.max_ops:
                emit({**base, "outcome": "not_attempted", "reason": f"IR ops over --max-ops {args.max_ops}"}, sink)
                continue
            ref = Reference(w, c["pred"], c["M"], c["K"])
            job = tempfile.NamedTemporaryFile("w", suffix=".json", dir=scratch, delete=False)
            rmax = max(args.R)
            rows = W.sample_rows(w, rmax, args.seed)
            json.dump({**{r: pair[r]["export"] for r in roles}, "roles": specs,
                       "rows": rows, "R": args.R, "warmups": args.warmups, "trials": args.trials,
                       "want": {r: [ref.want(r, x) for x in rows[:args.check_rows]]
                                for r in roles},
                       "live": [ref.live(x) for x in rows], "M": c["M"]}, job)
            job.close()
            rec = run_child(job.name, args)
            if args.cold_alone:
                # Cold JIT time and RSS of each role in a process of its own.
                rec["cold_alone"] = {}
                for spec in specs:
                    one = run_child(job.name, args, only=spec["name"])
                    rec["cold_alone"][spec["name"]] = {
                        "outcome": one["outcome"], "last_phase": one["last_phase"],
                        "peak_host_rss_mb": one["peak_host_rss_mb"],
                        "child_wall_s": one["child_wall_s"],
                        **one.get("cold", {}).get(spec["name"], {})}
            os.unlink(job.name)
            live = [ref.live(x) for x in rows]
            rec.update(base)
            rec["live_sampled"] = W.live_stats(live)
            emit(rec, sink)
    if sink:
        sink.close()


def role_specs(roles: Sequence[str], ops: Dict[str, int], args) -> List[Dict[str, Any]]:
    """One timed role per kernel and JIT level: the first level under the
    role's own name, others as ``role@level``. A level that ``auto``
    already resolves to for that kernel is not timed twice."""
    out = []
    for i, tok in enumerate(args.jit_levels.split(",")):
        for role in roles:
            level = None if tok == "default" else (
                (1 if ops[role] > R.LARGE_KERNEL_OPS else None) if tok == "auto" else int(tok))
            if any(s["export"] == role and s["level"] == level for s in out):
                continue
            out.append({"name": role if i == 0 else f"{role}@{tok}", "export": role,
                        "level": level})
    return out


def run_child(job: str, args, only: Optional[str] = None) -> Dict[str, Any]:
    """One child process on a job file; ``only``: the cold phases of that
    role alone."""
    env = dict(os.environ, CUDA_CACHE_DISABLE="1")
    t0 = time.perf_counter()
    errf = tempfile.TemporaryFile("w+")
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "child", job]
                         + ([only] if only else []),
                         stdout=subprocess.PIPE, stderr=errf, text=True, env=env,
                         cwd=str(REPO))
    peak, phase, lines = 0, "start", []
    import selectors
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    outcome = None
    while True:
        if p.poll() is not None:
            lines += p.stdout.read().splitlines()
            break
        for _key, _ in sel.select(timeout=0.2):
            line = p.stdout.readline()
            if line:
                lines.append(line.rstrip("\n"))
        for line in lines[-3:]:
            if line.startswith("PHASE "):
                phase = line.split(" ", 1)[1]
        peak = max(peak, rss_kb(p.pid))
        if peak > args.ram_cap_mb * 1024:
            p.kill()
            outcome = "censored_ram"
        elif time.perf_counter() - t0 > args.wall_cap_s:
            p.kill()
            outcome = "censored_wall"
        if outcome:
            p.wait()
            break
    wall = time.perf_counter() - t0
    result: Dict[str, Any] = {}
    for line in lines:
        if line.startswith("RESULT "):
            result = json.loads(line[7:])
    for line in lines:
        if line.startswith("PHASE "):
            phase = line.split(" ", 1)[1]
    errf.seek(0)
    err = errf.read()[-1500:]
    errf.close()
    if outcome is None:
        outcome = "ok" if p.returncode == 0 and result else f"child_exit_{p.returncode}"
    out = {"outcome": outcome, "last_phase": phase, "child_wall_s": round(wall, 2),
           "peak_host_rss_mb": round(peak / 1024, 1), **result}
    if outcome != "ok":
        out["stderr_tail"] = err
    return out


# --------------------------------------------------------------------------
# gpu (CUDA), child side: one fresh process per config pair
# --------------------------------------------------------------------------
def timed(fn, cuda: bool) -> float:
    """ms of one call: CUDA events on the GPU, the wall clock on the dry run."""
    import torch
    if not cuda:
        t = time.perf_counter()
        fn()
        return (time.perf_counter() - t) * 1e3
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def count_launches(op, dev):
    """Count the op's own row-kernel launches from here on."""
    kernel, n = op._kernel(dev), [0]
    launch = kernel.launch

    def counted(*a, **kw):
        n[0] += 1
        return launch(*a, **kw)

    kernel.launch = counted

    def done() -> int:
        del kernel.launch                              # back to the class's method
        return n[0]
    return done


def child(job_path: str, only: Optional[str] = None) -> None:
    job = json.loads(Path(job_path).read_text())
    specs = {s["name"]: s for s in job["roles"] if only is None or s["name"] == only}

    def phase(name):
        print(f"PHASE {name}", flush=True)

    res: Dict[str, Any] = {"cold": {}, "warm": {}}
    t0 = time.perf_counter()
    phase("cuda_init")
    import torch
    cuda = torch.cuda.is_available()
    # An indexed device: RowPredicateOp caches its loaded kernel by
    # str(device), and the op's own calls see "cuda:0", so a bare "cuda"
    # here would load (and JIT) the module a second time on the first call.
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    sync = torch.cuda.synchronize if cuda else (lambda *a: None)
    if cuda:
        torch.cuda.init()
        torch.zeros(1, device=dev)
        sync()
    res["cold"]["cuda_init_s"] = round(time.perf_counter() - t0, 3)
    res["gpu"] = torch.cuda.get_device_name(dev) if cuda else "none (dry run: simulator on CPU)"
    ops = {}
    roles = list(specs)
    for role in roles:
        cold: Dict[str, Any] = {}
        phase(f"{role}:emit")
        t = time.perf_counter()
        op = R.RowPredicateOp(job[specs[role]["export"]], jit_opt_level=specs[role]["level"])
        cold["emit_s"] = round(time.perf_counter() - t, 3)
        cold["jit_opt_level"] = op.jit_opt_level
        phase(f"{role}:tables")
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        t = time.perf_counter()
        op._tables_on(dev)
        sync()
        cold["table_upload_s"] = round(time.perf_counter() - t, 4)
        cold["table_bytes"] = 4 * max(1, len(op.rp.host_tables))
        phase(f"{role}:jit")
        t = time.perf_counter()
        if cuda:
            op._kernel(dev)
        cold["jit_s"] = round(time.perf_counter() - t, 3)
        cold["rss_after_jit_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        phase(f"{role}:first_call")
        x1 = torch.tensor([[job["rows"][0]]], dtype=torch.int64, device=dev)
        launches = count_launches(op, dev) if cuda else None
        t = time.perf_counter()
        op(x1)
        sync()
        cold["first_call_s"] = round(time.perf_counter() - t, 4)
        # Row-kernel launches of one call. The stores and the zero fill are
        # inside that launch: packing adds no launch of its own.
        cold["row_kernel_launches"] = launches() if launches else None
        # The preload and the first call must share one loaded kernel and one
        # table upload ([dot]): a second entry means a second JIT was timed.
        cold["kernel_cache_entries"] = len(op._kernels)
        cold["table_cache_entries"] = len(op._tables)
        if cuda and (len(op._kernels) != 1 or len(op._tables) != 1):
            res["cold"][role] = cold
            print("RESULT " + json.dumps(res), flush=True)
            raise SystemExit(f"{role}: {len(op._kernels)} kernel and {len(op._tables)} "
                             "table cache entries after the first call, expected 1 and 1")
        res["cold"][role] = cold
        ops[role] = op
    if only is not None:
        print("RESULT " + json.dumps(res), flush=True)
        return
    # Correctness gate: the whole checked slice against the reference.
    phase("check")
    nchk = len(next(iter(job["want"].values())))
    xc = torch.tensor([[r] for r in job["rows"][:nchk]], dtype=torch.int64, device=dev)
    bad_rows = {}
    for role in roles:
        outs, bad, st = ops[role](xc)
        outs, bad, st = outs.cpu().tolist(), bad.cpu().tolist(), st.cpu().tolist()
        wrong = 0
        for o, b, s, want in zip(outs, bad, st, job["want"][specs[role]["export"]]):
            g = {"status": R.STATUS_NAMES[int(s)], "bad": int(b),
                 "outputs": ops[role].rp.head_values(o)}
            wrong += 0 if same(g, want) else 1
        bad_rows[role] = wrong
    # complete rows: findall length == count
    res["check"] = {"rows": nchk, "wrong": bad_rows}
    if any(bad_rows.values()):
        print("RESULT " + json.dumps(res), flush=True)
        sys.exit(3)
    # Warmed timing, paired and rotated, per batch size R.
    phase("warm")
    m = job["M"]
    for r in job["R"]:
        rows = job["rows"][:r]
        x = torch.tensor([[v] for v in rows], dtype=torch.int64, device=dev)
        xh = x.cpu()
        kin = x.to(torch.float32).contiguous()
        for role in roles:
            for _ in range(job["warmups"]):
                ops[role](x)
                ops[role]._launch(kin)
        sync()
        samples = {f"{role}_{kind}": [] for role in roles
                   for kind in ("op_ms", "kernel_ms", "e2e_ms")}
        for trial in range(job["trials"]):
            k = (trial // 2) % len(roles)              # rotated, each order also reversed
            order = roles[k:] + roles[:k]
            for role in (order if trial % 2 == 0 else order[::-1]):
                op = ops[role]
                samples[f"{role}_op_ms"].append(timed(lambda: op(x), cuda))
                samples[f"{role}_kernel_ms"].append(timed(lambda: op._launch(kin), cuda))
                sync()
                t = time.perf_counter()
                o, bd, st = op(xh.to(dev))
                o.cpu(), bd.cpu(), st.cpu()
                samples[f"{role}_e2e_ms"].append((time.perf_counter() - t) * 1e3)
        live = job["live"][:r]
        stats = {k: {"median": round(statistics.median(v), 4),
                     "q1": round(statistics.quantiles(v, n=4)[0], 4) if len(v) >= 4 else None,
                     "q3": round(statistics.quantiles(v, n=4)[2], 4) if len(v) >= 4 else None}
                 for k, v in samples.items()}
        stats["bytes"] = {
            "findall_dense_out": r * 4 * (m + 3),                 # length, M elements, bad, status
            "count_out": r * 4 * 3,
            "csr_equivalent": 4 * (r + 1) + 4 * sum(min(v, m) for v in live if v <= m) + r * 8,
            "A_complete": sum(v for v in live if v <= m),
            "rows_over_M": sum(1 for v in live if v > m),
        }
        if "findall" in roles and "count" in roles:
            stats["delta_kernel_ms"] = round(stats["findall_kernel_ms"]["median"]
                                             - stats["count_kernel_ms"]["median"], 4)
        res["warm"][str(r)] = stats
    res["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1) if cuda else None
    print("RESULT " + json.dumps(res), flush=True)


# --------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["child"]:
        child(*argv[1:])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stats", "size", "gpu"])
    ap.add_argument("--synthetic", action="append",
                    help="family[:nodes[:width[:seed]]]; families: empty sparse dense repeated hub powerlaw matched")
    ap.add_argument("--histogram", help="a stats/size workload record (JSON) for 'matched'")
    ap.add_argument("--private-edges", help="TSV child<TAB>parent (stays on this machine)")
    ap.add_argument("--private-placements", help="TSV item<TAB>folder (stays on this machine)")
    ap.add_argument("--trim", type=int, action="append", help="also a copy trimmed to k per key")
    ap.add_argument("--hub", type=int, action="append", help="also a copy with a hub of w outside the rows")
    ap.add_argument("--preds", default="kids,ups", help="kids,items,ups")
    ap.add_argument("--M", default="1,4,16,full", help="list widths; 'full' = enough for every sampled row")
    ap.add_argument("--K", type=int, default=None, help="anc/2 bound (default: the deepest row)")
    ap.add_argument("--R", type=lambda s: [int(x) for x in s.split(",")], default=[1024, 16384, 262144])
    ap.add_argument("--sample", type=int, default=24, help="random rows in the SWI/simulator check")
    ap.add_argument("--sim-budget", type=float, default=2e6, help="simulator instruction-rows per config")
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--scratch", default="~/.cache/ptx_findall_trace")
    ap.add_argument("--max-ops", type=int, default=150000, help="don't attempt a findall kernel above this")
    ap.add_argument("--ram-cap-mb", type=int, default=6144)
    ap.add_argument("--wall-cap-s", type=float, default=600)
    ap.add_argument("--stage-budget-s", type=float, default=3 * 3600)
    ap.add_argument("--check-rows", type=int, default=16384)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--jit-levels", "--jit-opt-level", dest="jit_levels", default="auto",
                    help="comma-separated: auto, default or 0-4; the first is the plain role's")
    ap.add_argument("--pack", choices=["store", "select"], default="store",
                    help="the findall role's list packing (PTX_PREDICATE_BODIES.md section 10.7)")
    ap.add_argument("--compare", action="store_true", help="also the select packing, as role 'select'")
    ap.add_argument("--consumers", action="store_true",
                    help="also a list read in the row, as roles 'length', 'last' and "
                         "'span' (last minus first) (section 10.8)")
    ap.add_argument("--folds", action="store_true",
                    help="also, on kids, a list of pairs folded with foldl/4 as roles 'total' "
                         "(control: 'sum') and 'nearest', and stored as 'pairs' (section 10.9)")
    ap.add_argument("--items", action="store_true",
                    help="also, on kids, the items of a list that fit, by member/2, as roles 'kept' "
                         "(control: 'scan') and 'first' (section 10.10)")
    ap.add_argument("--reads", choices=["guarded", "all", "both"], default="guarded",
                    help="value reads of the list roles (section 10.7); both needs --compare")
    ap.add_argument("--cold-alone", action="store_true",
                    help="also each role's cold phases in a fresh process of its own")
    args = ap.parse_args(argv)
    if args.stage == "stats":
        for w in build_workloads(args):
            print(json.dumps({"kind": "workload", **W.summary(w)}, sort_keys=True))
    elif args.stage == "size":
        size_stage(args)
    else:
        gpu_stage(args)


if __name__ == "__main__":
    main()

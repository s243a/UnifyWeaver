# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""``tree_distance/3`` on the method list (PTX_PREDICATE_BODIES.md §4,
"tree_distance/3 on the method list").

``ptx_predicate_plan/5`` plans the named builder too. Its default list is::

    [named(builder), parent_walk([]), host(swi)]

* ``named(builder)`` (or ``named(ancestry)``): #4498's kernel, built on
  the whole tree. With the builder, a row with a node deeper than the
  bound is ``incomplete`` (``build_kernel_source(..., deep=True)``) instead
  of the tree being refused; the ancestry chain is as wide as the tree, so
  it answers every row.
* ``parent_walk(Opts)``: ``examples/ptx_rows/tree_walk.pl``'s
  ``walk_distance/3``, the addendum's parent walk written as clauses, lowered
  by ``ptx_row_lower.pl`` with its bound at ``max_depth(K)`` (default: the
  tree's depth) and the in-kernel loop (§11) unless ``Opts`` give
  ``loop(...)``. Skipped when a named method before it already answers
  every row (no node deeper than the bound).
* ``host(swi)``: the same walk in SWI with the bound lifted and an
  inference limit, the checked wrapper only.

The named kernel, the walk and the host read the same tree: the plan's
``walk.facts`` (``root/1`` and ``parent/2``), checked as ``ptx_tree/2``
checks it, and the same ID domain (``ids``, the node count). The walk's
clauses are the plan's ``walk.program_text``, so a saved plan needs no file.

**One input rule, at the chain** ([dot] on #4566): the named op's. An ID
that is an exact integer within ±2^24, as an int or an integral float, is
that integer; anything else (a fraction, NaN, infinity, out of range)
reads as the unknown ID 0. Rows are mapped once, before any tier, so a
shallow row and a deep row of the same tensor take the same input, and the
walk and the host see only integers. Each tier then reports an unknown ID
as ``bad`` with its position (1 or 2), so only ``incomplete`` rows move
on, as in ``ptx_methods.MethodChain``.

* ``NamedChain.run_cpu(rows)``: every row on the PTX simulator, then SWI.
* ``NamedChainOp``: ``op(x)`` is the first GPU method's no-sync op;
  ``op.checked(x)`` runs the later methods on the rows it leaves
  ``incomplete`` (reading them back: it synchronizes).

This module is separate from ``ptx_methods.py`` for now; the two chains
share the plan, the status rules and the result form.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import ptx_rows as R
from .backend import FP32_EXACT_INT_MAX
from .ptx_codegen import ROW_INCOMPLETE, ROW_OK, simulate_row

NAMED = "named"
PARENT_WALK = "parent_walk"
HOST = "host"


def is_named_plan(plan: Mapping[str, Any]) -> bool:
    return any(m["kind"] in (NAMED, PARENT_WALK) for m in plan["methods"])


def chain_id(v: Any) -> int:
    """The chain's input rule (``ptx_tree_distance.sanitize_ids`` on one
    value): an exact integer within ±2^24, given as an int or an integral
    float, is that integer; anything else is the unknown ID 0."""
    if isinstance(v, bool):
        return 0
    if isinstance(v, int):
        return v if -FP32_EXACT_INT_MAX <= v <= FP32_EXACT_INT_MAX else 0
    if isinstance(v, float) and math.isfinite(v) and v == int(v) \
            and -FP32_EXACT_INT_MAX <= v <= FP32_EXACT_INT_MAX:
        return int(v)
    return 0


def chain_rows(rows: Sequence[Sequence[Any]]) -> List[List[int]]:
    rows = [list(r) for r in rows]
    if any(len(r) != 2 for r in rows):
        raise ValueError("expected [a, b] rows")
    return [[chain_id(a), chain_id(b)] for a, b in rows]


class NamedChain:
    """``tree_distance/3``'s available methods, in its declared order."""

    def __init__(self, plan: Mapping[str, Any], *, options: Optional[Mapping[str, Any]] = None,
                 target: Optional[str] = None,
                 ptx_version: str = R.DEFAULT_PTX_VERSION) -> None:
        """``plan`` from ``ptx_methods.plan``; ``options`` the plan's own
        (the host reads them again, with the plan's ID domain)."""
        from .ptx_tree_distance import build_kernel_source

        if plan.get("predicate") != "tree_distance/3":
            raise ValueError(f"not a tree_distance/3 plan: {plan.get('predicate')}")
        self.plan = plan
        self.predicate = plan["predicate"]
        self.ids = int(plan["ids"])
        self.walk = dict(plan["walk"])
        self.options = {k: v for k, v in dict(options or {}).items() if k != "max_depth"}
        if "ids" in self.options and self.options["ids"] != self.ids:
            raise R.Refused(f"options ids {self.options['ids']} differ from the tree's "
                            f"{self.ids} nodes")
        self.methods = list(plan["methods"])
        self.available = [m for m in self.methods if m["status"] == "available"]
        if not any(m["kind"] != HOST for m in self.available):
            raise R.Refused(f"no GPU method in the plan for {self.predicate}")
        plan_target = plan.get("target") or R.DEFAULT_TARGET
        if target is not None and target != plan_target:
            raise ValueError(f"target {target} differs from the plan's {plan_target}")
        self.target = plan_target
        self.ptx_version = ptx_version
        self.named_sources: Dict[str, Dict[str, Any]] = {}
        self.row_predicates: Dict[str, R.RowPredicate] = {}
        for m in self.available:
            if m["kind"] == NAMED:
                self.named_sources[m["method"]] = build_kernel_source(
                    [int(p) for p in m["parents"]], max_depth=int(m["max_depth"]),
                    target=self.target, ptx_version=ptx_version,
                    lowering=m["lowering"], deep=True)
            elif m["kind"] == PARENT_WALK:
                rp = R.RowPredicate(m["export"], target=self.target, ptx_version=ptx_version)
                if rp.ids != self.ids:   # the walk's ptx_tree domain is the node count
                    raise R.Refused(f"the parent walk's ID domain {rp.ids} is not {self.ids}")
                self.row_predicates[m["method"]] = rp

    @property
    def device(self) -> Mapping[str, Any]:
        """The first available GPU method (the no-sync op's)."""
        return next(m for m in self.available if m["kind"] != HOST)

    @property
    def host(self) -> Optional[Mapping[str, Any]]:
        return next((m for m in self.available if m["kind"] == HOST), None)

    def named_rows(self, method: str, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """A named method's kernel on the simulator: the op's result form."""
        src = self.named_sources[method]
        out = []
        for a, b in chain_rows(rows):
            vals, st, _vi, _bd = simulate_row(src["prog"], inputs={"a": float(a), "b": float(b)},
                                              outputs=("dist", "bad"), init=src["init"],
                                              tables=src["host_tables"])
            bad = int(vals[1]) if st == ROW_OK else 0
            good = st == ROW_OK and bad == 0
            out.append({"status": R.STATUS_NAMES[st], "bad": bad,
                        "outputs": [int(vals[0]) if good else 0]})
        return out

    def host_rows(self, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """The host tier on ``rows``: the parent walk in SWI, bound lifted."""
        h = self.host
        if h is None or not rows:
            return []
        opts = dict(self.options, ids=self.ids, bounds="off",
                    inference_limit=int(h["inference_limit"]))
        return R.oracle([], self.walk["predicate"], self.walk["facts"], chain_rows(rows),
                        program_text=self.walk["program_text"], options=opts)

    def run_method_cpu(self, m: Mapping[str, Any], rows: Sequence[Sequence[Any]]
                       ) -> List[Dict[str, Any]]:
        rows = chain_rows(rows)
        if m["kind"] == NAMED:
            return self.named_rows(m["method"], rows)
        if m["kind"] == PARENT_WALK:
            rp = self.row_predicates[m["method"]]
            # The checked wrapper's cap for host passes; the in-kernel loop
            # takes none, its trips compiled in (note §11.10).
            host_passes = rp.loop and not rp.in_kernel
            got = rp.run_cpu(rows, passes=rp.default_max_passes if host_passes else None)
            return [{"status": g["status"], "bad": int(g["bad"]),
                     "outputs": [int(v) for v in g["outputs"]]} for g in got]
        return self.host_rows(rows)

    def run_cpu(self, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """Every row through the methods in order, on the PTX simulator and
        SWI, after the chain's input rule (``chain_id``)."""
        rows = chain_rows(rows)
        results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
        pending = list(range(len(rows)))
        for m in self.available:
            if not pending:
                break
            got = self.run_method_cpu(m, [rows[i] for i in pending])
            for i, g in zip(pending, got):
                results[i] = dict(g, method=m["method"])
            pending = [i for i in pending if results[i]["status"] == "incomplete"]
        return [r for r in results if r is not None]


class NamedChainOp:
    """The chain on PyTorch tensors. ``op(x)`` is the first GPU method's
    no-sync op, ``(outputs [batch, 1], bad, status)``; ``op.checked(x)``
    adds the later methods for the rows it leaves incomplete."""

    def __init__(self, chain: NamedChain, **op_kwargs: Any) -> None:
        if not R.HAVE_TORCH:
            raise RuntimeError("NamedChainOp needs torch")
        from .ptx_tree_distance import TreeDistanceOp

        self.chain = chain
        for k, v in (("target", chain.target), ("ptx_version", chain.ptx_version)):
            if op_kwargs.setdefault(k, v) != v:
                raise ValueError(f"{k} {op_kwargs[k]} differs from the chain's {v}")
        self.ops: Dict[str, Any] = {}
        for m in chain.available:
            if m["kind"] == NAMED:
                self.ops[m["method"]] = TreeDistanceOp(
                    [int(p) for p in m["parents"]], max_depth=int(m["max_depth"]),
                    lowering=m["lowering"], deep=True, **op_kwargs)
            elif m["kind"] == PARENT_WALK:
                self.ops[m["method"]] = R.RowPredicateOp(m["export"], **op_kwargs)
        self.method_names = [m["method"] for m in chain.available]

    @staticmethod
    def chain_input(x: "R.torch.Tensor") -> "R.torch.Tensor":
        """The chain's input rule on a ``[batch, 2]`` tensor, on the device
        and with no sync: ``sanitize_ids`` (integral values within ±2^24
        kept, anything else 0), as int64."""
        from .ptx_tree_distance import sanitize_ids

        return sanitize_ids(x).to(R.torch.int64)

    def _device_run(self, m: Mapping[str, Any], x: "R.torch.Tensor", checked: bool,
                    max_passes: Optional[int] = None):
        op = self.ops[m["method"]]
        if m["kind"] == NAMED:
            dist, bad, status = op(x)
            return dist.unsqueeze(1), bad, status
        if checked:
            r = op.checked(x, max_passes=max_passes)
            return r["outputs"], r["bad"], r["status"]
        return op(x)

    def __call__(self, x: "R.torch.Tensor"):
        """The first GPU method alone, with no read-back."""
        return self._device_run(self.chain.device, self.chain_input(x), checked=False)

    def checked(self, x: "R.torch.Tensor", *, max_passes: Optional[int] = None
                ) -> Dict[str, Any]:
        """``{"outputs", "bad", "status", "method"}``; ``method`` indexes
        ``method_names``. Each later method runs on the rows still
        ``incomplete`` (the walk with its checked wrapper's passes, up to
        ``max_passes``). Synchronizes."""
        torch = R.torch
        avail = self.chain.available
        x = self.chain_input(x)
        outs, bad, status = self._device_run(avail[0], x, checked=True, max_passes=max_passes)
        outs, bad, status = outs.clone(), bad.clone(), status.clone()
        method = torch.zeros_like(status)
        dev = x.device
        for k, m in enumerate(avail[1:], 1):
            incomplete = status == ROW_INCOMPLETE
            if not bool(incomplete.any()):
                break
            idx = incomplete.nonzero(as_tuple=True)[0]
            if m["kind"] == HOST:
                rows = x[idx].detach().to("cpu", torch.int64).tolist()
                got = self.chain.host_rows(rows)
                h_out = torch.tensor([[int(v) for v in g["outputs"]] if g["status"] == "ok"
                                      and int(g["bad"]) == 0 else [0] * outs.shape[1]
                                      for g in got],
                                     dtype=outs.dtype).reshape(len(got), outs.shape[1])
                o = h_out.to(dev)
                b = torch.tensor([int(g["bad"]) for g in got], dtype=bad.dtype).to(dev)
                s = torch.tensor([R.STATUS_CODES[g["status"]] for g in got],
                                 dtype=status.dtype).to(dev)
            else:
                o, b, s = self._device_run(m, x[idx], checked=True, max_passes=max_passes)
            outs[idx] = o.to(outs.dtype)
            bad[idx] = b.to(bad.dtype)
            status[idx] = s.to(status.dtype)
            method[idx] = k
        return {"outputs": outs, "bad": bad, "status": status, "method": method}

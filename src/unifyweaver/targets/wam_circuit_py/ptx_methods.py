# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The method policy of PTX_PREDICATE_BODIES.md §4, for predicates
classified from their clauses.

``ptx_predicate_plan/5`` (``ptx_predicate.pl``) runs a predicate's method
list against its clauses and the loaded facts, and refuses it, before
anything runs, when no GPU method is available. The default list is::

    [lowered(rows), host(swi)]

and ``wam(Opts)`` may be listed before ``host(swi)`` as a diagnostic tier.

Each method in the plan is ``available`` or ``skipped`` with its reason:

* ``lowered(rows)``: the row kernel compiled from the clauses
  (``ptx_row_lower.pl``, run by ``ptx_rows.RowPredicate``). Skipped when
  the classifier refuses the clauses, when a load check fails, and for a
  predicate with a named method, where it is a parity check only
  ([dot], note §4).
* ``wam(Opts)``: the WAM circuit. The plan says whether it compiles; no
  row op runs WAM circuits yet (addendum §5: resume and per-row state), so
  it is always skipped, with the reason.
* ``host(swi)``: SWI-Prolog with the recursion bounds lifted
  (``ptx_row_oracle.pl`` with ``bounds(off)``) and an inference limit.
  The checked wrapper only, never the no-sync op ([dot], note §4).

The host tier uses the device method's ID domain (its export's ``ids``),
and the same program, facts and options as the plan: only the row lowering
ran the load checks on them. A host answer for a list output
(``ptx_list_output/3``) is packed in the device method's list columns
(length, elements, zero padding); a list longer than the declared maximum
stays ``incomplete`` on the host too.

``MethodChain`` runs the available methods in order. Only a row whose
status is ``incomplete`` moves on to the next method; ``ok`` (answers and
bad rows), ``fail`` and ``check_failed`` are final where they first
appear (note §4). With several ``lowered(rows, [widths(..)])`` methods, each
wider than the one before, a row starts at the first that is wide enough for
its head inputs (PTX_STEPPED_PADDING_DESIGN.md), by the facts alone, or at the
last one; the kernel tests the width again where the scan runs. A row still incomplete after the last method stays
``incomplete``. Each result says which method gave it (``method``).

* ``run_cpu(rows)``: every row on the PTX simulator, then the host.
* ``MethodChainOp``: the PyTorch form. ``op(x)`` is the first GPU
  method's no-sync op; ``op.checked(x)`` is the checked wrapper (its
  passes up to the cap, then the wider methods and the host tier for the
  rows still incomplete), which synchronizes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from . import ptx_rows as R
from .ptx_widths import first_methods, share_tables

# How the plan names its methods' kinds.
LOWERED = "lowered"
WAM = "wam"
HOST = "host"


def plan(program: Sequence[str], predicate: str, facts: str, *,
         program_text: str = "", options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``ptx_predicate_plan/5``'s plan; raises ``ptx_rows.Refused`` with the reason."""
    out = R._swipl("plan", R._request(program, predicate, facts, program_text, options))
    if "refused" in out:
        raise R.Refused(out["refused"])
    return out


class MethodChain:
    """A predicate's available methods, in its declared order."""

    def __init__(self, plan: Mapping[str, Any], *, program: Sequence[str], facts: str,
                 program_text: str = "", options: Optional[Mapping[str, Any]] = None,
                 target: Optional[str] = None,
                 ptx_version: str = R.DEFAULT_PTX_VERSION) -> None:
        """``program``, ``program_text``, ``facts`` and ``options`` must be
        the snapshot the plan was made from: the host tier reads them again,
        and only the row lowering ran the load checks on them. ``target``
        defaults to the plan's (the declaration's ``target``); a different
        one is refused."""
        self.plan = plan
        self.predicate = plan["predicate"]
        self.program = [str(p) for p in program]
        self.facts = facts
        self.program_text = program_text
        self.options = dict(options or {})
        self.methods = list(plan["methods"])
        self.available = [m for m in self.methods if m["status"] == "available"]
        if not any(m["kind"] != HOST for m in self.available):
            raise R.Refused(f"no GPU method in the plan for {self.predicate}")
        if any(m["kind"] == WAM for m in self.available):
            # The plan never marks it available today; refuse rather than skip it.
            raise NotImplementedError("no row op runs WAM circuits yet")
        plan_target = plan.get("target") or R.DEFAULT_TARGET
        if target is not None and target != plan_target:
            raise ValueError(f"target {target} differs from the plan's {plan_target}")
        self.target = plan_target
        self.ptx_version = ptx_version
        lowered = [m for m in self.available if m["kind"] == LOWERED]
        exports = [m["export"] for m in lowered]
        if len(exports) > 1:                  # one copy of the tables for all
            exports = share_tables(exports)
        self.exports: Dict[str, Mapping[str, Any]] = {
            m["method"]: e for m, e in zip(lowered, exports)}
        self.row_predicates: Dict[str, R.RowPredicate] = {
            name: R.RowPredicate(e, target=self.target, ptx_version=self.ptx_version)
            for name, e in self.exports.items()}
        # The host's ID domain is the device method's ([dot] on #4561): a
        # lowered(rows, [ids(N)]) may be its only source, and the oracle
        # would otherwise resolve another domain and call valid IDs bad.
        self.host_ids = exports[0].get("ids") if exports else None
        if exports and any(e.get("ids") != self.host_ids for e in exports[1:]):
            raise R.Refused("the lowered methods disagree on the ID domain")
        if "ids" in self.options and self.options["ids"] != self.host_ids:
            raise R.Refused(f"options ids {self.options['ids']} differ from the "
                            f"lowered method's ID domain {self.host_ids}")
        # A host answer for a list output is packed in the device method's
        # list columns (length, elements, zero padding), so every lowered
        # method has to agree on them. The host keeps the declared maximum:
        # a longer list stays incomplete.
        lists = [sorted((int(l["position"]), int(l["max_length"]), l.get("functor", ""),
                         int(l.get("fields", 0))) for l in e.get("lists", []))
                 for e in exports]
        if lists and any(l != lists[0] for l in lists[1:]):
            raise R.Refused("the lowered methods disagree on the list outputs")
        # Head input -> ID -> the first method wide enough, as its index in
        # `available`, or the last lowered one where none is: the scan may
        # never run, so only a kernel can say that a row needs the host.
        self.first_method: Dict[int, List[int]] = first_methods(exports) if len(exports) > 1 else {}

    def start(self, row: Sequence[Any]) -> int:
        """The index in ``available`` of the method that ``row`` starts at."""
        at = 0
        by_pos = dict(zip(next(iter(self.row_predicates.values())).head_inputs, row))
        for p, first in self.first_method.items():
            v = by_pos[p]
            at = max(at, first[v] if type(v) is int and 0 < v < len(first) else 0)
        return at

    def check_prior(self, prior: Optional[Callable[..., Any]]) -> None:
        """A shared launch is one kernel's, so it can't stand in for several."""
        if prior is not None and len(self.row_predicates) > 1:
            raise ValueError("a shared prior launch needs one lowered method")

    @property
    def device(self) -> Mapping[str, Any]:
        """The first available GPU method (the no-sync op's)."""
        return next(m for m in self.available if m["kind"] != HOST)

    @property
    def host(self) -> Optional[Mapping[str, Any]]:
        return next((m for m in self.available if m["kind"] == HOST), None)

    def host_rows(self, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """The host tier on ``rows``: SWI with the bounds lifted."""
        h = self.host
        if h is None or not rows:
            return []
        opts = dict(self.options, ids=self.host_ids, bounds="off",
                    inference_limit=int(h["inference_limit"]))
        return R.oracle(self.program, self.predicate, self.facts, rows,
                        program_text=self.program_text, options=opts)

    def run_cpu(self, rows: Sequence[Sequence[int]], *,
                prior: Optional[Callable[..., Any]] = None) -> List[Dict[str, Any]]:
        """Every row through the methods in order, on the PTX simulator and
        SWI. ``prior``: ``RowPredicate.run_cpu``'s, by row of ``rows``, with one
        lowered method only."""
        self.check_prior(prior)
        rows = [list(r) for r in rows]
        results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
        starts = [self.start(r) for r in rows]
        waiting = list(range(len(rows)))
        for k, m in enumerate(self.available):
            pending = [i for i in waiting if starts[i] <= k]
            if not pending:
                continue
            todo = [rows[i] for i in pending]
            if m["kind"] == LOWERED:
                rp = self.row_predicates[m["method"]]
                # The checked wrapper's passes: up to its cap (note §8.5).
                # The in-kernel loop takes none: its trips are compiled in
                # (note §11.10).
                host_passes = rp.loop and not rp.in_kernel
                here = None if prior is None else (
                    lambda j, k, run, at=pending: prior(at[j], k, run))
                got = rp.run_cpu(todo, passes=rp.default_max_passes if host_passes else None,
                                 prior=here)
            else:
                got = self.host_rows(todo)
            for i, g in zip(pending, got):
                results[i] = dict(g, method=m["method"])
            done = {i for i in pending if results[i]["status"] != "incomplete"}
            waiting = [i for i in waiting if i not in done]
        return [r for r in results if r is not None]


class MethodChainOp:
    """The chain on PyTorch tensors. ``op(x)`` is the device method's
    no-sync op, ``(outputs, bad, status)``; ``op.checked(x)`` adds the
    methods after it for the rows it leaves incomplete. With several lowered
    methods ``ops`` has each one's, on one copy of the tables, and ``checked``
    sorts the rows by the method they start at."""

    def __init__(self, chain: MethodChain, **op_kwargs: Any) -> None:
        if not R.HAVE_TORCH:
            raise RuntimeError("MethodChainOp needs torch")
        self.chain = chain
        dev = chain.device
        if dev["kind"] != LOWERED:   # pragma: no cover (MethodChain refuses wam)
            raise NotImplementedError(dev["method"])
        for k, v in (("target", chain.target), ("ptx_version", chain.ptx_version)):
            if op_kwargs.setdefault(k, v) != v:
                raise ValueError(f"{k} {op_kwargs[k]} differs from the chain's {v}")
        self.ops = [R.RowPredicateOp(e, **op_kwargs) for e in chain.exports.values()]
        self.op = self.ops[0]
        for op in self.ops[1:]:
            if op.rp.host_tables != self.op.rp.host_tables:   # pragma: no cover
                raise ValueError("the lowered methods do not share their tables")
            op._tables = self.op._tables
        self._first: Dict[Any, Any] = {}
        # Called after each step of `checked` by width, with its name and the
        # method's index, by a benchmark that wants the steps apart.
        self.on_step: Optional[Callable[[str, int], None]] = None
        self.method_names = [m["method"] for m in chain.available]

    def __call__(self, x: "R.torch.Tensor"):
        return self.op(x)

    def checked(self, x: "R.torch.Tensor", *, max_passes: Optional[int] = None,
                prior: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
        """``{"outputs", "bad", "status", "method"}``; ``method`` indexes
        ``method_names``. Synchronizes. ``prior``: ``RowPredicateOp.run``'s."""
        torch = R.torch
        self.chain.check_prior(prior)
        if len(self.ops) > 1:
            return self._checked_by_width(x, max_passes)
        r = self.op.checked(x, max_passes=max_passes, prior=prior)
        outs, bad, status = r["outputs"], r["bad"], r["status"]
        method = torch.zeros_like(status)
        host = self.chain.host
        incomplete = (status == R.ROW_INCOMPLETE)
        if host is None or not bool(incomplete.any()):
            return {"outputs": outs, "bad": bad, "status": status, "method": method}
        idx = incomplete.nonzero(as_tuple=True)[0]
        outs, bad, status = outs.clone(), bad.clone(), status.clone()
        self._host_into(x, idx, outs, bad, status, method)
        return {"outputs": outs, "bad": bad, "status": status, "method": method}

    def starts(self, x: "R.torch.Tensor") -> "R.torch.Tensor":
        """``MethodChain.start`` of every row, on ``x``'s device. No sync once
        the arrays are there."""
        torch = R.torch
        at = torch.zeros((x.shape[0],), dtype=torch.int64, device=x.device)
        for p, first in self.chain.first_method.items():
            key = (p, str(x.device))
            if key not in self._first:
                self._first[key] = torch.tensor(first, dtype=torch.int64, device=x.device)
            v = x[:, self.op.rp.head_inputs.index(p)].to(torch.int64)
            v = torch.where((v > 0) & (v < len(first)), v, torch.zeros_like(v))
            at = torch.maximum(at, self._first[key][v])
        return at

    def _checked_by_width(self, x: "R.torch.Tensor", max_passes: Optional[int]) -> Dict[str, Any]:
        """Each method on the rows that start at it and those that the one
        before left incomplete. ``last_rows`` keeps how many of each. Reads back
        the sizes of the groups, and after each method how many rows go on."""
        torch = R.torch
        step = self.on_step or (lambda name, k: None)
        if x.dim() != 2 or x.shape[1] != len(self.op.rp.head_inputs):
            raise ValueError(f"expected [batch, {len(self.op.rp.head_inputs)}] inputs")
        if x.dtype not in R.INPUT_DTYPES:
            raise TypeError(f"signed integer inputs required, not {x.dtype}")
        batch, dev = int(x.shape[0]), x.device
        at = self.starts(x)
        order = torch.argsort(at, stable=True)
        sizes = torch.bincount(at, minlength=len(self.ops)).tolist()
        groups = torch.split(order, sizes)
        outs = torch.zeros((batch, self.op.rp.n_out), dtype=torch.int32, device=dev)
        bad = torch.zeros((batch,), dtype=torch.int32, device=dev)
        status = torch.full((batch,), R.ROW_INCOMPLETE, dtype=torch.int32, device=dev)
        method = torch.zeros((batch,), dtype=torch.int32, device=dev)
        left = order[:0]
        step("sort", 0)
        self.last_rows = {"start": sizes, "moved_on": []}
        for k, op in enumerate(self.ops):
            idx = torch.cat([groups[k], left]) if left.numel() else groups[k]
            if idx.numel():
                here = x[idx]
                step("gather", k)
                r = op.checked(here, max_passes=max_passes)
                step("kernel", k)
                outs[idx], bad[idx], status[idx] = r["outputs"], r["bad"], r["status"]
                method[idx] = k
                left = idx[r["status"] == R.ROW_INCOMPLETE]
                step("scatter", k)
            self.last_rows["moved_on"].append(int(left.numel()))
        if self.chain.host is not None and left.numel():
            self._host_into(x, left, outs, bad, status, method)
            step("host", len(self.ops))
        return {"outputs": outs, "bad": bad, "status": status, "method": method}

    def _host_into(self, x, idx, outs, bad, status, method) -> None:
        """The host tier's results for the rows ``idx``, written in place."""
        torch = R.torch
        host = self.chain.host
        rows = x[idx].detach().to("cpu", torch.int64).tolist()
        got = self.chain.host_rows(rows)
        rp = self.op.rp
        h_out = torch.tensor([rp.flat_outputs(g["outputs"]) if g["status"] == "ok"
                              and int(g["bad"]) == 0 else [0] * outs.shape[1] for g in got],
                             dtype=outs.dtype).reshape(len(got), outs.shape[1])
        h_bad = torch.tensor([int(g["bad"]) for g in got], dtype=bad.dtype)
        h_st = torch.tensor([R.STATUS_CODES[g["status"]] for g in got], dtype=status.dtype)
        dev = x.device
        outs[idx] = h_out.to(dev)
        bad[idx] = h_bad.to(dev)
        status[idx] = h_st.to(dev)
        method[idx] = self.method_names.index(host["method"])

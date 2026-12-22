# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The method policy of PTX_PREDICATE_BODIES.md §4, for predicates
classified from their clauses.

``ptx_predicate_plan/5`` (``ptx_predicate.pl``) runs a predicate's method
list against its clauses and the loaded facts, and refuses it, before
anything runs, when no GPU method is available. The default list is::

    [lowered(rows), wam([]), host(swi)]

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

``MethodChain`` runs the available methods in order. Only a row whose
status is ``incomplete`` moves on to the next method; ``ok`` (answers and
bad rows), ``fail`` and ``check_failed`` are final where they first
appear (note §4). A row still incomplete after the last method stays
``incomplete``. Each result says which method gave it (``method``).

* ``run_cpu(rows)``: every row on the PTX simulator, then the host.
* ``MethodChainOp``: the PyTorch form. ``op(x)`` is the first GPU
  method's no-sync op; ``op.checked(x)`` is the checked wrapper (its
  passes up to the cap, then the host tier for the rows still
  incomplete), which synchronizes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import ptx_rows as R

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
                 target: str = R.DEFAULT_TARGET,
                 ptx_version: str = R.DEFAULT_PTX_VERSION) -> None:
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
        self.row_predicates: Dict[str, R.RowPredicate] = {
            m["method"]: R.RowPredicate(m["export"], target=target, ptx_version=ptx_version)
            for m in self.available if m["kind"] == LOWERED}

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
        opts = dict(self.options, bounds="off", inference_limit=int(h["inference_limit"]))
        return R.oracle(self.program, self.predicate, self.facts, rows,
                        program_text=self.program_text, options=opts)

    def run_cpu(self, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """Every row through the methods in order, on the PTX simulator and SWI."""
        rows = [list(r) for r in rows]
        results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
        pending = list(range(len(rows)))
        for m in self.available:
            if not pending:
                break
            todo = [rows[i] for i in pending]
            if m["kind"] == LOWERED:
                rp = self.row_predicates[m["method"]]
                # The checked wrapper's passes: up to its cap (note §8.5).
                got = rp.run_cpu(todo, passes=rp.default_max_passes if rp.loop else None)
            else:
                got = self.host_rows(todo)
            for i, g in zip(pending, got):
                results[i] = dict(g, method=m["method"])
            pending = [i for i in pending if results[i]["status"] == "incomplete"]
        return [r for r in results if r is not None]


class MethodChainOp:
    """The chain on PyTorch tensors. ``op(x)`` is the device method's
    no-sync op, ``(outputs, bad, status)``; ``op.checked(x)`` adds the
    host tier for the rows it leaves incomplete."""

    def __init__(self, chain: MethodChain, **op_kwargs: Any) -> None:
        if not R.HAVE_TORCH:
            raise RuntimeError("MethodChainOp needs torch")
        self.chain = chain
        dev = chain.device
        if dev["kind"] != LOWERED:   # pragma: no cover (MethodChain refuses wam)
            raise NotImplementedError(dev["method"])
        self.op = R.RowPredicateOp(dev["export"], **op_kwargs)
        self.method_names = [m["method"] for m in chain.available]

    def __call__(self, x: "R.torch.Tensor"):
        return self.op(x)

    def checked(self, x: "R.torch.Tensor", *, max_passes: Optional[int] = None
                ) -> Dict[str, Any]:
        """``{"outputs", "bad", "status", "method"}``; ``method`` indexes
        ``method_names``. Synchronizes."""
        torch = R.torch
        r = self.op.checked(x, max_passes=max_passes)
        outs, bad, status = r["outputs"], r["bad"], r["status"]
        method = torch.zeros_like(status)
        host = self.chain.host
        incomplete = (status == R.ROW_INCOMPLETE)
        if host is None or not bool(incomplete.any()):
            return {"outputs": outs, "bad": bad, "status": status, "method": method}
        idx = incomplete.nonzero(as_tuple=True)[0]
        rows = x[idx].detach().to("cpu", torch.int64).tolist()
        got = self.chain.host_rows(rows)
        h_out = torch.tensor([[int(v) for v in g["outputs"]] if g["status"] == "ok"
                              and int(g["bad"]) == 0 else [0] * outs.shape[1] for g in got],
                             dtype=outs.dtype).reshape(len(got), outs.shape[1])
        h_bad = torch.tensor([int(g["bad"]) for g in got], dtype=bad.dtype)
        h_st = torch.tensor([R.STATUS_CODES[g["status"]] for g in got], dtype=status.dtype)
        dev = x.device
        outs = outs.clone()
        bad = bad.clone()
        status = status.clone()
        outs[idx] = h_out.to(dev)
        bad[idx] = h_bad.to(dev)
        status[idx] = h_st.to(dev)
        method[idx] = self.method_names.index(host["method"])
        return {"outputs": outs, "bad": bad, "status": status, "method": method}

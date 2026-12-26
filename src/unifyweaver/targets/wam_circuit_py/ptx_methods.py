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
appear (note §4). A row still incomplete after the last method stays
``incomplete``. Each result says which method gave it (``method``).

* ``run_cpu(rows)``: every row on the PTX simulator, then the host.
* ``MethodChainOp``: the PyTorch form. ``op(x)`` is the first GPU
  method's no-sync op; ``op.checked(x)`` is the checked wrapper (its
  passes up to the cap, then the host tier for the rows still
  incomplete), which synchronizes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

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
        self.row_predicates: Dict[str, R.RowPredicate] = {
            m["method"]: R.RowPredicate(m["export"], target=self.target,
                                        ptx_version=self.ptx_version)
            for m in self.available if m["kind"] == LOWERED}
        exports = [m["export"] for m in self.available if m["kind"] == LOWERED]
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
        SWI. ``prior``: ``RowPredicate.run_cpu``'s, by row of ``rows``."""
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
        for k, v in (("target", chain.target), ("ptx_version", chain.ptx_version)):
            if op_kwargs.setdefault(k, v) != v:
                raise ValueError(f"{k} {op_kwargs[k]} differs from the chain's {v}")
        self.op = R.RowPredicateOp(dev["export"], **op_kwargs)
        self.method_names = [m["method"] for m in chain.available]

    def __call__(self, x: "R.torch.Tensor"):
        return self.op(x)

    def checked(self, x: "R.torch.Tensor", *, max_passes: Optional[int] = None,
                prior: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
        """``{"outputs", "bad", "status", "method"}``; ``method`` indexes
        ``method_names``. Synchronizes. ``prior``: ``RowPredicateOp.run``'s."""
        torch = R.torch
        r = self.op.checked(x, max_passes=max_passes, prior=prior)
        outs, bad, status = r["outputs"], r["bad"], r["status"]
        method = torch.zeros_like(status)
        host = self.chain.host
        incomplete = (status == R.ROW_INCOMPLETE)
        if host is None or not bool(incomplete.any()):
            return {"outputs": outs, "bad": bad, "status": status, "method": method}
        idx = incomplete.nonzero(as_tuple=True)[0]
        rows = x[idx].detach().to("cpu", torch.int64).tolist()
        got = self.chain.host_rows(rows)
        rp = self.op.rp
        h_out = torch.tensor([rp.flat_outputs(g["outputs"]) if g["status"] == "ok"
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

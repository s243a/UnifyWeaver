# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Predicates called together on the same rows (PTX_PREDICATE_BODIES.md §12).

``:- ptx_group(Name, Goals, []).`` (``ptx_group.pl``) names the members and
the group columns they read. ``MethodGroup`` runs each member's own method
chain (``ptx_methods.MethodChain``) and makes a prior launch once where
several members need the same one::

    near(a, b, k, _)  weighted_distance(a, b, w, _)
        one tree_distance/3 launch on (a, b), then one kernel each

Two members share a prior launch only when all of these are the same
([dot] on #4611 and #4613):

* the compiled kernel: predicate, PTX text and initial values;
* its tables' contents, frozen when the group is built;
* for each argument, the group column and the ID domain it is checked
  against (the op replaces an ID outside the domain before the launch).

The match is made once, from the plan. No tensor is hashed or compared, so
a call reads nothing back. Within a call every column has the same length
and device, and one column is one list of rows: nothing is broadcast.

Only the prior's raw outputs and status are shared, and only within one
call. Each member checks its own inputs, applies its own order of failures
and its own argument positions for bad IDs, and runs its own kernel, so its
results are the ones it gives alone. Launches stay on the caller's stream,
in member order, a prior just before the first member that needs it.

* ``MethodGroup.run_cpu(columns)``: the PTX simulator, then the host tier.
* ``MethodGroupOp``: the PyTorch form. ``op(columns)`` is each member's
  no-sync op, ``op.checked(columns)`` its checked wrapper, and
  ``op.preload(device)`` compiles every kernel and uploads every table.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import ptx_rows as R
from .ptx_methods import MethodChain, MethodChainOp


def plan(program: Sequence[str], group: str, facts: str, *, program_text: str = "",
         options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``ptx_group_plan/5``'s plan; raises ``ptx_rows.Refused`` with the reason."""
    request = R._request(program, "", facts, program_text, options)
    out = R._swipl("group", dict(request, group=group))
    if "refused" in out:
        raise R.Refused(out["refused"])
    return out


def _kernel_key(pr: "R._Prior") -> Tuple[Any, ...]:
    """What makes two prior launches the same compiled kernel on the same
    table contents."""
    src = pr.src
    return (pr.spec["predicate"], src["ptx"], tuple(src["host_tables"]),
            tuple(sorted(src["init"].items())))


class MethodGroup:
    """A group's members, each with its method chain, and the launches they
    share."""

    def __init__(self, plan: Mapping[str, Any], *, program: Sequence[str], facts: str,
                 program_text: str = "", options: Optional[Mapping[str, Any]] = None) -> None:
        """``program``, ``facts``, ``program_text`` and ``options`` are the
        snapshot the plan was made from (``MethodChain``)."""
        self.name = plan["group"]
        self.columns: List[str] = list(plan["columns"])
        self.members: List[str] = [m["goal"] for m in plan["members"]]
        self.inputs: Dict[str, List[str]] = {m["goal"]: list(m["columns"])
                                             for m in plan["members"]}
        self.chains: Dict[str, MethodChain] = {
            m["goal"]: MethodChain(m["plan"], program=program, facts=facts,
                                   program_text=program_text, options=options)
            for m in plan["members"]}
        self.predicates: Dict[str, R.RowPredicate] = {
            goal: chain.row_predicates[chain.device["method"]]
            for goal, chain in self.chains.items()}
        # Every prior launch, in the order it is made: its predicate, its
        # columns, and the (member, prior index) pairs that read it.
        self.launches: List[Dict[str, Any]] = []
        self._launch_of: Dict[Tuple[str, int], int] = {}
        self._kernel_keys: Dict[Tuple[str, int], Tuple[Any, ...]] = {}
        kernels: Dict[Tuple[Any, ...], int] = {}
        keys: Dict[Tuple[Any, ...], int] = {}
        for goal in self.members:
            rp = self.predicates[goal]
            by_pos = dict(zip(rp.head_inputs, self.inputs[goal]))
            for k, pr in enumerate(rp.priors):
                # A table that could change in place would leave this match stale.
                pr.src["host_tables"] = tuple(pr.src["host_tables"])
                self._kernel_keys[goal, k] = _kernel_key(pr)
                kernel = kernels.setdefault(self._kernel_keys[goal, k], len(kernels))
                args = tuple((by_pos[p], rp.ids if p in rp.id_inputs else None)
                             for p in pr.in_positions)
                n = keys.setdefault((kernel, args), len(self.launches))
                if n == len(self.launches):
                    self.launches.append({"predicate": pr.spec["predicate"], "kernel": kernel,
                                          "columns": [c for c, _ids in args], "members": []})
                self.launches[n]["members"].append((goal, k))
                self._launch_of[goal, k] = n

    def _shared(self, goal: str, results: Dict[Any, Any]) -> Callable[..., Any]:
        """``MethodChain.run_cpu``'s ``prior`` for one member and one call."""
        def prior(i: int, k: int, run: Callable[[], Any]) -> Any:
            key = (self._launch_of[goal, k], i)
            if key not in results:
                results[key] = run()
            return results[key]
        return prior

    def run_cpu(self, columns: Mapping[str, Sequence[int]]) -> Dict[str, List[Dict[str, Any]]]:
        """Each member's results per row (``MethodChain.run_cpu``)."""
        self.check_columns(columns)
        if len({len(columns[c]) for c in self.columns}) > 1:
            raise ValueError("the group's columns differ in length: "
                             f"{ {c: len(columns[c]) for c in self.columns} }")
        results: Dict[Any, Any] = {}
        return {goal: self.chains[goal].run_cpu(
                    [list(r) for r in zip(*(columns[c] for c in self.inputs[goal]))],
                    prior=self._shared(goal, results))
                for goal in self.members}

    def check_columns(self, columns: Mapping[str, Any]) -> None:
        if set(columns) != set(self.columns):
            raise ValueError(f"group {self.name} takes the columns {self.columns}, "
                             f"not {sorted(columns)}")


class MethodGroupOp:
    """The group on PyTorch tensors, one 1-D integer tensor per column."""

    def __init__(self, group: MethodGroup, **op_kwargs: Any) -> None:
        if not R.HAVE_TORCH:
            raise RuntimeError("MethodGroupOp needs torch")
        self.group = group
        self.ops: Dict[str, MethodChainOp] = {
            goal: MethodChainOp(group.chains[goal], **op_kwargs) for goal in group.members}
        # One op per distinct prior kernel, so it is compiled and its tables
        # are uploaded once, also where its launches are on other columns.
        priors: Dict[int, Any] = {}
        kernels: Dict[Any, Dict[str, Any]] = {}
        tables: Dict[Any, Dict[str, Any]] = {}
        for goal in group.members:
            op = self.ops[goal].op
            for k, pr in enumerate(op.rp.priors):
                if _kernel_key(pr) != group._kernel_keys[goal, k]:
                    raise ValueError(f"{goal}: the plan's {pr.spec['predicate']} data changed "
                                     "after the group matched its launches; build it again")
                kernel = group.launches[group._launch_of[goal, k]]["kernel"]
                if kernel not in priors:
                    priors[kernel] = pr.torch_op()
                pr._torch_op = priors[kernel]
            # The same for the members' own kernels.
            op._kernels = kernels.setdefault((op.rp.ptx, op.jit_opt_level), op._kernels)
            op._tables = tables.setdefault(tuple(op.rp.host_tables), op._tables)

    def _inputs(self, columns: Mapping[str, "R.torch.Tensor"]) -> Dict[str, "R.torch.Tensor"]:
        torch = R.torch
        g = self.group
        g.check_columns(columns)
        first = columns[g.columns[0]]
        for c in g.columns:
            t = columns[c]
            if t.dim() != 1 or t.shape != first.shape or t.device != first.device:
                raise ValueError(f"column {c} is {tuple(t.shape)} on {t.device}; the group needs "
                                 f"1-D columns like {g.columns[0]}, {tuple(first.shape)} on "
                                 f"{first.device}")
            if t.dtype not in R.INPUT_DTYPES:
                raise TypeError(f"signed integer inputs required, not {t.dtype} ({c})")
        wide = {c: columns[c].detach().to(torch.int64) for c in g.columns}
        return {goal: torch.stack([wide[c] for c in g.inputs[goal]], dim=1)
                for goal in g.members}

    def _shared(self, goal: str, results: Dict[int, Any]) -> Callable[..., Any]:
        """``RowPredicateOp.run``'s ``prior`` for one member and one call."""
        def prior(k: int, launch: Callable[[], Any]) -> Any:
            n = self.group._launch_of[goal, k]
            if n not in results:
                results[n] = launch()
            return results[n]
        return prior

    def __call__(self, columns: Mapping[str, "R.torch.Tensor"]) -> Dict[str, Tuple[Any, ...]]:
        """Each member's ``(outputs, bad, status)``, with no read-back."""
        results: Dict[int, Any] = {}
        out = {}
        for goal, x in self._inputs(columns).items():
            r = self.ops[goal].op.run(x, prior=self._shared(goal, results))
            out[goal] = (r["outputs"], r["bad"], r["status"])
        return out

    def checked(self, columns: Mapping[str, "R.torch.Tensor"], *,
                max_passes: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
        """Each member's ``MethodChainOp.checked``: it synchronizes."""
        results: Dict[int, Any] = {}
        return {goal: self.ops[goal].checked(x, max_passes=max_passes,
                                             prior=self._shared(goal, results))
                for goal, x in self._inputs(columns).items()}

    def preload(self, device: Any) -> None:
        """Compile every kernel and upload every table for ``device`` now
        rather than in the first call."""
        dev = R.torch.device(device)
        for goal in self.group.members:
            op = self.ops[goal].op
            for k, pr in enumerate(op.rp.priors):
                op._bad_map(k, pr, dev)
                pr.torch_op().tables_on(dev)
                if dev.type == "cuda":
                    pr.torch_op()._kernel(dev)
            op._tables_on(dev)
            if dev.type == "cuda":
                op._kernel(dev)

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

The match is made once, from a copy of the plan. What it rests on is kept in
tuples and read-only mappings, and every call checks that these are still
the matched ones (by identity, so the check costs no table comparison). This
guards the match; it does not detect every internal change. The lowered
programs the simulator runs and the uploaded tables must not be written in
place. No tensor is hashed or compared, so a call reads nothing back. Within a call every column has the same length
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

import copy
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import ptx_rows as R
from .ptx_methods import HOST, LOWERED, MethodChain, MethodChainOp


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


def _freeze(rp: "R.RowPredicate") -> None:
    """Put what a match and its launches read from ``rp`` in tuples and
    read-only mappings."""
    for name in ("head_inputs", "id_inputs", "priors", "host_tables"):
        setattr(rp, name, tuple(getattr(rp, name)))
    rp.init = MappingProxyType(dict(rp.init))
    for pr in rp.priors:
        pr.in_positions = tuple(pr.in_positions)
        pr.out_wires = tuple(pr.out_wires)
        pr.parents = tuple(pr.parents)
        pr.bad_map = MappingProxyType(dict(pr.bad_map))
        pr.src = MappingProxyType(dict(
            pr.src, host_tables=tuple(pr.src["host_tables"]),
            init=MappingProxyType(dict(pr.src["init"]))))


def _content(rp: "R.RowPredicate") -> Tuple[Any, ...]:
    """What a frozen ``rp`` launches, and on which inputs."""
    return (rp.head_inputs, rp.id_inputs, rp.ids, rp.ptx, rp.init, rp.host_tables,
            tuple((pr.in_positions, pr.out_wires, pr.bad_map, pr.target, pr.ptx_version,
                   pr.src["ptx"], pr.src["init"], pr.src["host_tables"]) for pr in rp.priors))


def _objects(rp: "R.RowPredicate") -> Tuple[Any, ...]:
    """``_content``, and the objects themselves. Comparing two of these is
    quick while nothing changed: a tuple takes an identical item as equal."""
    return (rp, rp.prog, rp.priors, tuple(pr.src["prog"] for pr in rp.priors), _content(rp))


CHANGED = "changed after the group matched its launches; build it again"


class MethodGroup:
    """A group's members, each with its method chain, and the launches they
    share."""

    def __init__(self, plan: Mapping[str, Any], *, program: Sequence[str], facts: str,
                 program_text: str = "", options: Optional[Mapping[str, Any]] = None) -> None:
        """``program``, ``facts``, ``program_text`` and ``options`` are the
        snapshot the plan was made from (``MethodChain``).

        A member has one available lowered method, with at most the host
        after it: the match covers that method's priors only."""
        plan = copy.deepcopy(plan)
        self.name = plan["group"]
        self.columns: Tuple[str, ...] = tuple(plan["columns"])
        self.members: Tuple[str, ...] = tuple(m["goal"] for m in plan["members"])
        self.inputs: Mapping[str, Tuple[str, ...]] = MappingProxyType(
            {m["goal"]: tuple(m["columns"]) for m in plan["members"]})
        self.chains: Mapping[str, MethodChain] = MappingProxyType({
            m["goal"]: MethodChain(m["plan"], program=program, facts=facts,
                                   program_text=program_text, options=options)
            for m in plan["members"]})
        for goal, chain in self.chains.items():
            chain.available = tuple(MappingProxyType(m) for m in chain.available)
            chain.row_predicates = MappingProxyType(chain.row_predicates)
            if not self.inputs[goal]:
                raise R.Refused(f"{goal} has no inputs, so no rows")
            kinds = [m["kind"] for m in chain.available]
            if kinds not in ([LOWERED], [LOWERED, HOST]):
                raise R.Refused(f"{goal}: a group member has one lowered method, then at most "
                                f"the host, not {[m['method'] for m in chain.available]}")
        self.predicates: Mapping[str, R.RowPredicate] = MappingProxyType({
            goal: chain.row_predicates[chain.device["method"]]
            for goal, chain in self.chains.items()})
        launches: List[Dict[str, Any]] = []
        launch_of: Dict[Tuple[str, int], int] = {}
        kernels: Dict[Tuple[Any, ...], int] = {}
        keys: Dict[Tuple[Any, ...], int] = {}
        for goal in self.members:
            rp = self.predicates[goal]
            _freeze(rp)
            by_pos = dict(zip(rp.head_inputs, self.inputs[goal]))
            for k, pr in enumerate(rp.priors):
                kernel = kernels.setdefault(_kernel_key(pr), len(kernels))
                args = tuple((by_pos[p], rp.ids if p in rp.id_inputs else None)
                             for p in pr.in_positions)
                n = keys.setdefault((kernel, args), len(launches))
                if n == len(launches):
                    launches.append({"predicate": pr.spec["predicate"], "kernel": kernel,
                                     "columns": [c for c, _ids in args], "members": []})
                launches[n]["members"].append((goal, k))
                launch_of[goal, k] = n
        self._launches = tuple(launches)
        self._launch_of: Mapping[Tuple[str, int], int] = MappingProxyType(launch_of)
        self._matched = self._state()

    @property
    def launches(self) -> List[Dict[str, Any]]:
        """Every prior launch, in the order it is made: its predicate and
        kernel number, its columns, and the (member, prior index) pairs that
        read it. A copy."""
        return copy.deepcopy(list(self._launches))

    def _state(self) -> Tuple[Any, ...]:
        return (self.columns, self.members, self.inputs, self.chains, self.predicates,
                self._launch_of,
                tuple((chain.available, chain.row_predicates) for chain in self.chains.values()),
                tuple(_objects(rp) for rp in self.predicates.values()))

    def check_match(self) -> None:
        """Raise if anything the launches were matched on has changed."""
        if self._state() != self._matched:
            raise ValueError(f"group {self.name} {CHANGED}")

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
        self.check_match()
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
            raise ValueError(f"group {self.name} takes the columns {list(self.columns)}, "
                             f"not {sorted(columns)}")


class MethodGroupOp:
    """The group on PyTorch tensors, one 1-D integer tensor per column."""

    def __init__(self, group: MethodGroup, **op_kwargs: Any) -> None:
        if not R.HAVE_TORCH:
            raise RuntimeError("MethodGroupOp needs torch")
        group.check_match()
        self.group = group
        self.ops: Mapping[str, MethodChainOp] = MappingProxyType({
            goal: MethodChainOp(group.chains[goal], **op_kwargs) for goal in group.members})
        # One op per distinct prior kernel, so it is compiled and its tables
        # are uploaded once, also where its launches are on other columns.
        priors: Dict[int, Any] = {}
        kernels: Dict[Any, Dict[str, Any]] = {}
        tables: Dict[Any, Dict[str, Any]] = {}
        for goal in group.members:
            op = self.ops[goal].op
            _freeze(op.rp)
            # The op lowers the member's export again.
            if _content(op.rp) != _content(group.predicates[goal]):
                raise ValueError(f"{goal}: the plan's data {CHANGED}")
            for k, pr in enumerate(op.rp.priors):
                kernel = group._launches[group._launch_of[goal, k]]["kernel"]
                if kernel not in priors:
                    t = priors[kernel] = pr.torch_op()
                    t._host_tables = tuple(t._host_tables)
                    t.init = MappingProxyType(dict(t.init))
                    # The match is on the planned kernel: launch that one.
                    if (t.ptx, t.init, t._host_tables) != (
                            pr.src["ptx"], pr.src["init"], pr.src["host_tables"]):
                        raise RuntimeError(f"{goal}: the {pr.spec['predicate']} op's kernel is "
                                           "not the planned one")
                pr._torch_op = priors[kernel]
            # The same for the members' own kernels.
            op._kernels = kernels.setdefault((op.rp.ptx, op.jit_opt_level), op._kernels)
            op._tables = tables.setdefault(op.rp.host_tables, op._tables)
        self._matched = self._state()

    def _state(self) -> Tuple[Any, ...]:
        return (self.group, self.ops, tuple(
            (o, o.op, o.op._kernels, _objects(o.op.rp), tuple(
                (t, t.ptx, t.prog, t.init, t._host_tables)
                for t in (pr.torch_op() for pr in o.op.rp.priors)))
            for o in self.ops.values()))

    def check_match(self) -> None:
        """``MethodGroup.check_match``, and the ops' own data. The uploaded
        tables are not read back."""
        self.group.check_match()
        if self._state() != self._matched:
            raise ValueError(f"group {self.group.name}'s op {CHANGED}")

    def _inputs(self, columns: Mapping[str, "R.torch.Tensor"]) -> Dict[str, "R.torch.Tensor"]:
        torch = R.torch
        g = self.group
        self.check_match()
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
        rather than in the first call. ``"cuda"`` is the current device."""
        dev = R.torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            # What is kept is found by a tensor's device, which has its index.
            dev = R.torch.device("cuda", R.torch.cuda.current_device())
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

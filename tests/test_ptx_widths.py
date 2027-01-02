# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Stepped tables and kernels of several widths
(docs/proposals/PTX_STEPPED_PADDING_DESIGN.md), on the CPU:

* a kernel over a table with ``padding(Steps)`` gives the same four buffers as
  the one without, and both what SWI gives;
* one with ``widths([PI-W])`` gives the same row, or ``incomplete`` exactly where
  a scan that runs meets a key with more than ``W`` facts;
* a method list of several such kernels answers every row once, on the simulator
  and on CPU tensors, also when the rows are sent to the wrong one;
* a table that is not what its kernel reads is refused.
"""

from __future__ import annotations

import copy
import random
import shutil
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
from wam_circuit_py import ptx_widths as W  # noqa: E402

HAVE_SWIPL = shutil.which("swipl") is not None
BIG = 2 ** 24

# e(X, Y, V): X has the links Y, each with a number. {TABLE} is e's options.
PROGRAM = """
:- ptx_id_domain({N}).
:- dynamic(e/3).
:- ptx_table(e/3, [{TABLE}]).

:- mode(total(+, -)).            :- ptx_id_inputs(total/2, [1]).
total(X, S) :- aggregate_all(sum(V), e(X, _, V), S).

% Two keys.
:- mode(shared(+, +, -)).        :- ptx_id_inputs(shared/3, [1, 2]).
shared(X, Y, S) :-
    findall(P-V, e(X, P, V), LX), findall(Q, e(Y, Q, _), LY),
    aggregate_all(sum(V1), ( member(P1-V1, LX), member(P1, LY) ), S).

% A key found on the way.
:- mode(second(+, -)).           :- ptx_id_inputs(second/2, [1]).
second(X, N) :- aggregate_all(count, ( e(X, Y, _), e(Y, _, _) ), N).

% A scan that runs in some rows only.
:- mode(maybe(+, +, -)).         :- ptx_id_inputs(maybe/3, [1]).
maybe(X, F, N) :- ( F > 0 -> aggregate_all(max(V), e(X, _, V), N) ; N = 7 ).

% The same after a goal that fails, or that ends the row with an error
% (5,000 squared is no exact float32).
:- mode(gate(+, +, -)).          :- ptx_id_inputs(gate/3, [1]).
gate(X, F, N) :- F > 0, aggregate_all(count, e(X, _, _), N).
:- mode(late(+, +, -)).          :- ptx_id_inputs(late/3, [1]).
late(X, F, N) :- S is F * F, S > 0, aggregate_all(count, e(X, _, _), N).

% The first answer that fits, and none.
:- mode(first(+, -)).            :- ptx_id_inputs(first/2, [1]).
first(X, Y) :- once(( e(X, Y, V), V > 3 )).
:- mode(lacks(+)).               :- ptx_id_inputs(lacks/1, [1]).
lacks(X) :- \\+ ( e(X, _, V), V > 3 ).

% A key of two places.
:- mode(twice(+, +, -)).         :- ptx_id_inputs(twice/3, [1, 2]).
twice(X, Y, S) :- aggregate_all(sum(V), e(X, Y, V), S).

% A list of pairs handed out.
:- mode(all(+, -)).              :- ptx_id_inputs(all/2, [1]).
:- ptx_list_output(all/2, 2, max_length({M})).
all(X, L) :- findall(Y-V, e(X, Y, V), L).
"""
PREDS = {"total/2": 1, "shared/3": 2, "second/2": 1, "maybe/3": 2, "gate/3": 2, "late/3": 2,
         "first/2": 1, "lacks/1": 1, "twice/3": 2, "all/2": 1}
FLAGS = {"maybe/3": (0, 1), "gate/3": (0, 1), "late/3": (0, 1, 5000)}     # the scan runs at 1 only


class Case:
    """Links with a key of every width 0..``most``, in a random order of IDs."""

    def __init__(self, seed: int, most: int = 5, n: int = 9, over: int = 0) -> None:
        rng = random.Random(seed)
        self.n, ids = n, list(range(1, n + 1))
        rng.shuffle(ids)
        self.up = {x: [] for x in ids}
        for k, x in enumerate(ids):
            size = k if k <= most else rng.randint(0, 2)
            for _ in range(size):                     # a repeated fact is allowed
                self.up[x].append((rng.choice(ids), rng.randint(1, 6)))
        if over:                                      # a sum that leaves the exact range
            self.up[over] = [(ids[0], BIG), (ids[1], BIG)]
        facts = [(x, *f) for x in self.up for f in self.up[x]]
        rng.shuffle(facts)
        self.up = {x: [f[1:] for f in facts if f[0] == x] for x in self.up}
        self.facts = " ".join(f"e({x}, {y}, {v})." for x, y, v in facts)
        self.most = max(map(len, self.up.values()))

    def program(self, padding=None, methods: str = "") -> str:
        table = f"max_answers({self.most}), ids([2])" + (f", padding({padding})" if padding else "")
        return PROGRAM.replace("{N}", str(self.n)).replace("{TABLE}", table).replace(
            "{M}", str(self.most)) + methods

    def rows(self, pred: str):
        xs = range(0, self.n + 2)                     # 0 and N + 1 are no IDs
        if PREDS[pred] == 1:
            return [[x] for x in xs]
        return [[x, y] for x in xs for y in FLAGS.get(pred, xs)]

    def too_wide(self, pred: str, row, w: int) -> bool:
        """Whether a scan that runs for ``row`` meets a key with over ``w`` facts."""
        wide = lambda x: len(self.up[x]) > w                                    # noqa: E731
        x = row[0]
        if pred in FLAGS:
            return row[1] == 1 and wide(x)
        if pred == "shared/3":
            return wide(x) or wide(row[1])
        if pred == "second/2":
            return wide(x) or any(wide(y) for y, _ in self.up[x])
        if pred == "twice/3":
            return [y for y, _ in self.up[x]].count(row[1]) > w
        return wide(x)


def buffers(rp: R.RowPredicate, rows):
    """The kernel's own four buffers, before anything is made of them."""
    kin = [[float(v) if p not in rp.id_inputs or 1 <= v <= rp.ids else 0.0
            for p, v in zip(rp.head_inputs, r)] for r in rows]
    return [R.simulate_row(rp.prog, inputs=dict(zip(rp.kernel_inputs, k)), outputs=rp.kernel_outputs,
                           init=rp.init, tables=rp.host_tables) for k in kin]


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class WidthCase(unittest.TestCase):
    def lower(self, case: Case, pred: str, padding=None, width=None) -> R.RowPredicate:
        return R.RowPredicate(R.lower([], pred, case.facts, program_text=case.program(padding),
                                      options={"widths": {"e/3": width}} if width else None))

    def same(self, got, want, note) -> None:
        self.assertEqual(len(got), len(want), note)
        for g, w, in zip(got, want):
            self.assertTrue(R.same_result(g, w), (*note, g, w))


class KernelTest(WidthCase):
    def test_padding_changes_no_buffer(self):
        for seed, pred in enumerate(PREDS):
            case = Case(seed)
            rows = case.rows(pred)
            plain = self.lower(case, pred)
            want = R.oracle([], pred, case.facts, rows, program_text=case.program())
            self.same(plain.run_cpu(rows), want, (pred, "plain"))
            for steps in ([1], [2, 4], [1, 2, 3, 4, 5], [3, 9]):
                rp = self.lower(case, pred, steps)
                self.assertEqual(buffers(rp, rows), buffers(plain, rows), (pred, steps))
                self.same(rp.run_cpu(rows), want, (pred, steps))
                self.assertEqual("stepped" in rp.export, pred != "twice/3")   # one-place keys only
                if pred != "twice/3":
                    self.assertLess(len(rp.host_tables), len(plain.host_tables))

    def test_incomplete_where_a_key_that_runs_is_too_wide(self):
        for seed, pred in enumerate(PREDS):
            case = Case(seed + 20)
            rows = case.rows(pred)
            want = R.oracle([], pred, case.facts, rows, program_text=case.program())
            for padding in (None, [2, 4]):
                for width in range(1, case.most + 1):
                    got = self.lower(case, pred, padding, width).run_cpu(rows)
                    for r, g, w in zip(rows, got, want):
                        note = (pred, padding, width, r, g, w)
                        if w["bad"] or not case.too_wide(pred, r, width):
                            self.assertTrue(R.same_result(g, w), note)
                        else:
                            self.assertEqual((g["status"], g["bad"], set(g["outputs"])),
                                             ("incomplete", 0, {0} if g["outputs"] else set()), note)

    def test_the_cells_are_those_of_a_table_for_each_group(self):
        case = Case(3)
        e = self.lower(case, "total/2", [2, 4]).export
        degree = [len(f) for f in case.up.values()]
        t, = e["stepped"]
        self.assertEqual([(s["first"], s["last"]) for s in t["steps"]], [(1, 2), (3, 4), (5, 5)])
        cells = sum(len(v) for k, v in e["case"]["state0"]["tables"].items() if k.endswith("_present"))
        group = {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 5}
        self.assertEqual(cells, sum(group[d] for d in degree))

    def test_nothing_is_added_without_the_options(self):
        e = self.lower(Case(1), "shared/3").export
        self.assertFalse({"stepped", "width_scans"} & set(e))

    def test_no_facts(self):
        case = Case(1, most=0, n=3)
        case.up, case.facts, case.most = {1: [], 2: [], 3: []}, "", 2
        for pred in PREDS:
            rows = case.rows(pred)
            want = R.oracle([], pred, "", rows, program_text=case.program())
            self.same(self.lower(case, pred, [1], 1).run_cpu(rows), want, (pred,))


class RefusalTest(WidthCase):
    def refused(self, why, **options):
        case = Case(1)
        with self.assertRaisesRegex(R.Refused, why):
            R.lower([], "total/2", case.facts, program_text=case.program(**options.pop("program", {})), **options)

    def test_widths(self):
        for widths, why in (({"e/3": 0}, "one_positive_width"), ({"e/3": 1.5}, "one_positive_width"),
                            ({}, "one_positive_width"), ({"e/3": 9}, "width_over_max_answers"),
                            ({"f/3": 1}, "width_of_no_table"), ({"total/2": 1}, "width_of_no_table")):
            self.refused(why, options={"widths": widths})
        text = Case(1).program() + ":- dynamic(f/2).\n:- ptx_table(f/2, [max_answers(2)]).\n"
        with self.assertRaisesRegex(R.Refused, "width_of_no_scan"):
            R.lower([], "total/2", Case(1).facts, program_text=text, options={"widths": {"e/3": 1, "f/2": 1}})

    def test_the_item_limit_goes_by_the_width(self):
        case = Case(1)
        for width, limit in ((2, 16), (None, 16), (None, 200)):
            options = {"max_items": limit, **({"widths": {"e/3": width}} if width else {})}
            try:
                R.lower([], "shared/3", case.facts, program_text=case.program(), options=options)
                fits = True
            except R.Refused as exc:
                self.assertIn("list_items_past_limit", str(exc))
                fits = False
            self.assertEqual(fits, (width, limit) != (None, 16))

    def test_padding(self):
        for steps in ("[]", "[2, 1]", "[1, 1]", "[0]", "x"):
            self.refused("ascending_positive_integers", program={"padding": steps})

    def test_the_declared_maximum_still_holds(self):
        # A kernel of width 1 doesn't make a table that breaks its promise all right.
        case = Case(1)
        text = case.program([1]).replace(f"max_answers({case.most})", f"max_answers({case.most - 1})")
        with self.assertRaisesRegex(R.Refused, "at_most_answers"):
            R.lower([], "total/2", case.facts, program_text=text, options={"widths": {"e/3": 1}})


class TableCheckTest(WidthCase):
    def test_a_wrong_table_is_refused(self):
        export = self.lower(Case(3), "total/2", [2, 4]).export
        W.check_stepped(export)

        def spoiled(change, why):
            e = copy.deepcopy(export)
            change(e["case"]["state0"]["tables"], e["stepped"][0], e["stepped"][0]["base"], e)
            with self.assertRaisesRegex(ValueError, why):
                R.RowPredicate(e)

        # The layout is checked, not the facts: another order of the keys passes.
        e = copy.deepcopy(export)
        p = e["case"]["state0"]["tables"][e["stepped"][0]["base"] + "_place"]
        p[p.index(1)], p[p.index(2)] = 2, 1
        W.check_stepped(e)

        spoiled(lambda t, s, b, e: t[f"{b}_place"].__setitem__(0, 0), "places")
        spoiled(lambda t, s, b, e: t[f"{b}_place"].__setitem__(0, t[f"{b}_place"][1]), "places")
        spoiled(lambda t, s, b, e: t[f"{b}_place"].__setitem__(0, s["ids"] + 1), "places")
        spoiled(lambda t, s, b, e: t[f"{b}_place"].pop(), "places")
        spoiled(lambda t, s, b, e: t[f"{b}_s1_c3"].pop(), "slot 1 is not")
        spoiled(lambda t, s, b, e: t[f"{b}_s2_present"].reverse(), "not in order")
        spoiled(lambda t, s, b, e: t[f"{b}_s1_present"].__setitem__(-1, 0), "leaves a key out")
        spoiled(lambda t, s, b, e: s["steps"][1].update(length=s["steps"][0]["length"] + 1), "slot 3 is not")
        spoiled(lambda t, s, b, e: s["steps"][1].update(first=4), "the steps are not")
        spoiled(lambda t, s, b, e: s.update(version=2), "version")
        spoiled(lambda t, s, b, e: s.update(ids=s["ids"] + 1), "IDs")
        # A description with parts missing, or of another table.
        spoiled(lambda t, s, b, e: s["steps"].pop(), "the steps are not")
        spoiled(lambda t, s, b, e: (s["steps"].pop(), s.update(slots=4)), "4 slots, not 5")
        spoiled(lambda t, s, b, e: (s["steps"].pop(), s["padding"].pop(), s.update(slots=4, widest=4)), "its tables")
        spoiled(lambda t, s, b, e: s.update(widest=6), "padding")
        spoiled(lambda t, s, b, e: s.update(padding=[3, 4, 5]), "the steps are not")
        spoiled(lambda t, s, b, e: e.pop("stepped"), "described")
        spoiled(lambda t, s, b, e: e.update(stepped=e["stepped"] * 2), "described")
        spoiled(lambda t, s, b, e: t.pop(f"{b}_s5_c2"), "its tables")

    def test_the_slots_are_the_width(self):
        case = Case(3)
        for width, slots in ((1, 1), (2, 2), (3, 3), (5, 5)):
            e = self.lower(case, "total/2", [2, 4], width).export
            self.assertEqual(e["stepped"][0]["slots"], slots)
            W.check_stepped(e)
            e["width_scans"][0]["width"] = width + 1 if width < 5 else 4
            with self.assertRaisesRegex(ValueError, "slots, not"):
                W.check_stepped(e)


METHODS = """
:- ptx_predicate(%s, [methods([%s])]).
"""


def methods(pred: str, widths, host="host(swi)") -> str:
    ms = [f"lowered(rows, [widths([e/3-{w}])])" if w else "lowered(rows)" for w in widths]
    return METHODS % (pred, ", ".join(ms + [host] * bool(host)))


class ChainCase(WidthCase):
    def chain(self, case: Case, pred: str, widths, host="host(swi)", padding=(2, 4)) -> PM.MethodChain:
        text = case.program(list(padding) if padding else None, methods(pred, widths, host))
        return PM.MethodChain(PM.plan([], pred, case.facts, program_text=text), program=[],
                              facts=case.facts, program_text=text)


class ChainTest(ChainCase):
    def test_every_row_has_its_answer_once(self):
        for seed, pred in enumerate(PREDS):
            case = Case(seed + 40)
            rows = case.rows(pred)
            rows += rows[:5]                                       # the same input twice
            want = R.oracle([], pred, case.facts, rows, program_text=case.program())
            for widths in ((1, 2, 4), (2, None)):
                chain = self.chain(case, pred, widths)
                got = chain.run_cpu(rows)
                self.same(got, want, (pred, widths))
                names = [m["method"] for m in chain.available]
                for r, g, w in zip(rows, got, want):
                    if w["bad"]:
                        continue                                   # any method says so
                    fits = [k for k, x in enumerate(widths) if not x or not case.too_wide(pred, r, x)]
                    first = fits[0] if fits else len(widths)
                    # An untaken scan's width still sends the row on, though never
                    # to the host; nothing else may.
                    at = names.index(g["method"])
                    self.assertTrue(at == first or pred in FLAGS and r[1] != 1 and at < len(widths),
                                    (pred, widths, r, g))

    def test_sorting_is_the_ordered_chain(self):
        # [dot]: a wide key whose scan doesn't run must not cost the row its
        # kernels. With a host that gives up at once, that would show.
        for seed, pred in enumerate([*FLAGS, "second/2", "shared/3"]):
            case = Case(seed + 80)
            rows = case.rows(pred)
            for host in ("host(swi, [inference_limit(1)])", "host(swi)", None):
                for widths in ((1, 2), (1, 2, 4), (2, None)):
                    sorted_, ordered = (self.chain(case, pred, widths, host) for _ in range(2))
                    ordered.first_method = {}
                    a, b = sorted_.run_cpu(rows), ordered.run_cpu(rows)
                    strip = lambda gs: [{k: v for k, v in g.items() if k != "method"} for g in gs]  # noqa: E731
                    self.assertEqual(strip(a), strip(b), (pred, host, widths))
        case = Case(80)
        wide = next(x for x, f in case.up.items() if len(f) == case.most)
        chain = self.chain(case, "maybe/3", (1, 2), "host(swi, [inference_limit(1)])")
        free, taken = chain.run_cpu([[wide, 0], [wide, 1]])
        self.assertEqual((free["status"], free["outputs"], free["method"]), ("ok", [7], chain.available[1]["method"]))
        self.assertEqual((taken["status"], taken["method"]), ("incomplete", chain.host["method"]))

    def test_the_widths_that_hold_are_the_resolved_ones(self):
        # [dot]: lowered(rows) takes the plan's widths, where it is given some.
        case = Case(81)

        def plan(pred, ms, **options):
            text = case.program([2, 4], METHODS % (pred, ms))
            return PM.plan([], pred, case.facts, program_text=text, options=options)
        two = "lowered(rows, [widths([e/3-2])]), lowered(rows)"
        for pred in ("total/2", "second/2"):                       # by a head key, and on the way
            self.assertEqual(len(plan(pred, two)["methods"]), 2)
            self.assertEqual(len(plan(pred, two, widths={"e/3": 3})["methods"]), 2)
            for w in (1, 2):
                with self.assertRaisesRegex(R.Refused, "each_wider"):
                    plan(pred, two, widths={"e/3": w})
        self.assertEqual(len(plan("total/2", "lowered(rows)", widths={"e/3": 1})["methods"]), 1)
        for own in ("loop(passes(2))", "max_depth(3)", "ids(9)"):
            with self.assertRaisesRegex(R.Refused, "by_width_only"):
                plan("total/2", f"lowered(rows, [widths([e/3-2]), {own}]), lowered(rows)")
        with self.assertRaisesRegex(R.Refused, "by_width_only"):
            plan("total/2", two, max_ops=5000)
        for own in ("max_items(500)", "list_pack(store)", "list_reads(all)"):
            self.assertEqual(len(plan("total/2", f"lowered(rows, [widths([e/3-2]), {own}]), lowered(rows)")["methods"]), 2)

    def test_a_shared_launch_is_refused(self):
        chain = self.chain(Case(82), "total/2", (1, None))
        with self.assertRaisesRegex(ValueError, "one lowered method"):
            chain.run_cpu([[1]], prior=lambda i, k, run: run())

    def test_a_row_sent_to_the_wrong_method(self):
        case = Case(50)
        rows = case.rows("shared/3")
        want = R.oracle([], "shared/3", case.facts, rows, program_text=case.program())
        chain = self.chain(case, "shared/3", (1, 2, 4))
        chain.first_method = {p: [0] * len(f) for p, f in chain.first_method.items()}
        self.same(chain.run_cpu(rows), want, ("all at the narrowest",))

    def test_without_a_host_a_row_stays_incomplete(self):
        case = Case(51)
        chain = self.chain(case, "total/2", (1, 2), host=None)
        for (x,), g in zip(case.rows("total/2"), chain.run_cpu(case.rows("total/2"))):
            wide = 1 <= x <= case.n and len(case.up[x]) > 2
            self.assertEqual(g["status"] == "incomplete", wide, (x, g))

    def test_an_error_is_not_tried_again(self):
        # Two facts of 2^24 each: the sum is not exact, in any method and in SWI.
        case = Case(52, over=4)
        got = self.chain(case, "total/2", (2, 4)).run_cpu([[4]])
        self.assertEqual((got[0]["status"], got[0]["method"]),
                         ("check_failed", "lowered(rows,[widths([e/3-2])])"))

    def test_one_copy_of_the_tables(self):
        for padding in ((2, 4), None):
            chain = self.chain(Case(53), "shared/3", (1, 2, None), padding=padding)
            a, b, c = chain.row_predicates.values()
            self.assertEqual(a.host_tables, b.host_tables)
            self.assertEqual(a.host_tables, c.host_tables)
            self.assertLess(len(a.prog.ir), len(c.prog.ir))

    def test_different_tables_of_one_name_are_refused(self):
        chain = self.chain(Case(53), "total/2", (1, None))
        exports = [copy.deepcopy(m["export"]) for m in chain.available if m["kind"] == PM.LOWERED]
        tables = exports[0]["case"]["state0"]["tables"]
        next(v for k, v in tables.items() if k.endswith("_s1_c3"))[0] += 1
        with self.assertRaisesRegex(ValueError, "different tables"):
            W.share_tables(exports)

    def test_a_wider_method_may_not_turn_down_more(self):
        scan = {"table": "e/3", "key": [1], "input": 1, "width": 1}
        with self.assertRaisesRegex(ValueError, "turns down"):
            W.first_methods([{"ids": 3, "width_scans": [dict(scan, wider=[1])]},
                             {"ids": 3, "width_scans": [dict(scan, wider=[2])]}])


@unittest.skipUnless(R.HAVE_TORCH, "needs torch")
class TorchChainTest(ChainCase):
    def check(self, case, pred, widths, rows, spoil=None, **kw):
        import torch
        chain = self.chain(case, pred, widths, **kw)
        op = PM.MethodChainOp(chain)
        if spoil:
            spoil(chain)
        got = op.checked(torch.tensor(rows, dtype=torch.int64).reshape(len(rows), PREDS[pred]))
        rp = op.op.rp
        want = R.oracle([], pred, case.facts, rows, program_text=case.program()) if rows else []
        for i, w in enumerate(want):
            good = w["status"] == "ok" and not w["bad"]
            self.assertEqual(got["status"][i], R.STATUS_CODES[w["status"]], (pred, rows[i], w))
            self.assertEqual(got["bad"][i], w["bad"])
            self.assertEqual(got["outputs"][i].tolist(), rp.flat_outputs(w["outputs"]) if good else [0] * rp.n_out)
        return op, got

    def test_every_row(self):
        for seed, pred in enumerate(PREDS):
            case = Case(seed + 60)
            rows = case.rows(pred) * 2
            random.Random(seed).shuffle(rows)
            for widths in ((1, 2, 4), (2, None)):
                op, got = self.check(case, pred, widths, rows)
                self.assertEqual(sum(op.last_rows["start"]), len(rows))
                cpu = op.chain.run_cpu(rows)
                self.assertEqual([op.method_names[m] for m in got["method"].tolist()],
                                 [g["method"] for g in cpu], (pred, widths))

    def test_sorting_is_the_ordered_chain(self):
        import torch
        for seed, pred in enumerate(FLAGS):
            case = Case(seed + 90)
            x = torch.tensor(case.rows(pred))
            chain = self.chain(case, pred, (1, 2), "host(swi, [inference_limit(1)])")
            a = PM.MethodChainOp(chain).checked(x)
            cpu = chain.run_cpu(x.tolist())
            chain.first_method = {}
            b = PM.MethodChainOp(chain).checked(x)
            for k in ("outputs", "bad", "status"):
                self.assertTrue(torch.equal(a[k], b[k]), (pred, k))
            self.assertEqual(a["status"].tolist(), [R.STATUS_CODES[g["status"]] for g in cpu])

    def test_a_shared_launch_is_refused(self):
        import torch
        op = PM.MethodChainOp(self.chain(Case(82), "total/2", (1, None)))
        with self.assertRaisesRegex(ValueError, "one lowered method"):
            op.checked(torch.tensor([[1]]), prior=lambda k, launch: launch())

    def test_rows_that_go_on(self):
        # second/2 meets keys on the way, so some rows start narrow and end wide.
        case = Case(70)
        op, _ = self.check(case, "second/2", (1, 2, 4), case.rows("second/2"))
        self.assertTrue(any(op.last_rows["moved_on"]), op.last_rows)
        op, _ = self.check(case, "shared/3", (1, 2, 4), case.rows("shared/3"))
        self.assertEqual(op.last_rows["moved_on"][:2], [0, 0])         # the host's rows come last

    def test_all_at_the_narrowest(self):
        case = Case(71)

        def spoil(chain):
            chain.first_method = {p: [0] * len(f) for p, f in chain.first_method.items()}
        op, _ = self.check(case, "shared/3", (1, 2, 4), case.rows("shared/3"), spoil)
        self.assertEqual(op.last_rows["start"][1:], [0, 0])

    def test_empty_and_one_sided_batches(self):
        case = Case(72)
        wide = next(x for x, f in case.up.items() if len(f) == case.most)
        self.check(case, "total/2", (1, 2, 4), [])
        op, _ = self.check(case, "total/2", (1, 2, 4), [[wide]] * 3)
        self.assertEqual(op.last_rows, {"start": [0, 0, 3], "moved_on": [0, 0, 3]})     # then the host's
        self.check(case, "total/2", (1, 2, 4), [[0], [case.n + 1], [-5]])

    def test_floats_are_refused(self):
        import torch
        op = PM.MethodChainOp(self.chain(Case(73), "total/2", (1, None)))
        with self.assertRaises(TypeError):
            op.checked(torch.tensor([[1.0]]))
        with self.assertRaises(ValueError):
            op.checked(torch.tensor([[1, 2]]))


if __name__ == "__main__":
    unittest.main()

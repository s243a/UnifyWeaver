:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Smoke tests for Circuit IR JSON export (NumPy / numeric backends).
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_json.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(plunit)).
:- use_module(library(http/json)).
:- use_module(library(lists)).

nth0_set([_|T], 0, V, [V|T]) :- !.
nth0_set([H|T], I, V, [H|T2]) :-
    I > 0, I1 is I - 1,
    nth0_set(T, I1, V, T2).

:- begin_tests(wam_circuit_json).

test(compile_ops_expands_select_and_materializes_write) :-
    cir_default_decls(4, 2, Decls),
    Ops0 = [
        select(out, c, t, e),
        table_write(heap_val, idx, v, en)
    ],
    cir_compile_ops(Decls, Ops0, Compiled),
    assertion(\+ memberchk(select(_, _, _, _), Compiled)),
    assertion(\+ memberchk(table_write(_, _, _, _), Compiled)),
    assertion(memberchk(slot_assign(heap_val, 0, _), Compiled)),
    assertion(memberchk(reglu(_, _, _), Compiled)).

test(export_eval_case_roundtrips_atoms_and_numbers) :-
    cir_default_decls(4, 2, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_table(S1, heap_val, [10, 20, 30, 40], S2),
    Ops = [affine(idx, 2.0, []), index_read(out, heap_val, idx)],
    cir_export_eval_case(index_read_exact, Decls, S2, Ops, Case),
    assertion(Case.name == "index_read_exact"),
    assertion(Case.expected.status == "ok"),
    get_dict(heap_val, Case.expected.tables, HV),
    assertion(HV == [10, 20, 30, 40]),
    OpsJson = Case.ops,
    assertion(memberchk(_{op:"affine", out:"idx", bias:2.0, terms:[]}, OpsJson)),
    assertion(memberchk(_{op:"index_read", out:"out", table:"heap_val", index:"idx"}, OpsJson)).

test(export_reglu_numeric_literal_val) :-
    cir_default_decls(4, 2, Decls),
    cir_init_state(Decls, S0),
    Config = config{decls: Decls, deref_k: 8, heap_size: 4, reg_size: 2},
    cir_lower_put_variable(0, 1, Config, Ops),
    cir_export_eval_case(put_var, Decls, S0, Ops, Case),
    assertion(Case.expected.status == "ok"),
    assertion(Case.expected.wires.heap_top =:= 1),
    % Materialized writes use numeric tag 0 as a reglu Val literal.
    assertion(memberchk(_{op:"reglu", out:_, gate:_, val:0}, Case.ops)).

test(export_step_case_includes_code_tables_p_done_and_trace) :-
    cir_step_decls(8, 4, 2, 20, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    cir_set_table(S3, code_op, [OGC, OPR], S4),
    cir_set_table(S4, code_a1, [5, 0], S5),
    cir_set_table(S5, code_a2, [0, 0], S6),
    cir_tag_ref(REF),
    cir_get_table(S6, heap_tag, HT0),
    cir_get_table(S6, heap_val, HV0),
    length(HT0, _),
    nth0_set(HT0, 0, REF, HT),
    nth0_set(HV0, 0, 0, HV),
    cir_set_table(S6, heap_tag, HT, S7),
    cir_set_table(S7, heap_val, HV, S8),
    cir_set_wire(S8, heap_top, 1, S9),
    cir_set_table(S9, reg_tag, [REF, 0, 0, 0], S10),
    cir_set_table(S10, reg_val, [0, 0, 0, 0], S11),
    S12 = S11.put(deref_k, 4),
    Config = config{decls: Decls, deref_k: 4, heap_size: 8, reg_size: 4},
    cir_require_matching_deref_k(Config, S12),
    cir_lower_step(Config, 2, Ops),
    cir_export_step_case(step_gc, Decls, S12, Ops, 4, Case),
    assertion(Case.mode == "step"),
    assertion(Case.max_steps == 4),
    assertion(memberchk(_{name:"code_op", size:2, grid:_}, Case.decls.tables)),
    assertion(memberchk(_{name:"p", grid:[0, 2]}, Case.decls.wires)),
    assertion(memberchk(_{name:"done", grid:[0, 1]}, Case.decls.wires)),
    assertion(is_list(Case.expected_trace)),
    assertion(Case.expected_trace \== []),
    assertion(get_dict(p, Case.expected.wires, _)),
    assertion(get_dict(done, Case.expected.wires, _)),
    assertion(get_dict(code_op, Case.expected.tables, _)),
    LastTrace = Case.expected_trace,
    last(LastTrace, Last),
    assertion(Last.status == Case.expected.status),
    assertion(\+ get_dict(expected_direct, Case, _)).

test(export_step_case_halted_includes_expected_direct) :-
    cir_step_decls(8, 4, 2, 20, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    cir_set_table(S3, code_op, [OGC, OPR], S4),
    cir_set_table(S4, code_a1, [5, 0], S5),
    cir_set_table(S5, code_a2, [0, 0], S6),
    cir_set_wire(S6, fail, 1, S7),
    put_dict(status, S7, fail, S8),
    put_dict(deref_k, S8, 4, S9),
    Config = config{decls: Decls, deref_k: 4, heap_size: 8, reg_size: 4},
    cir_require_matching_deref_k(Config, S9),
    cir_lower_step(Config, 2, Ops),
    cir_export_step_case(step_halt_fail, Decls, S9, Ops, 1, Case),
    assertion(Case.mode == "step"),
    get_dict(expected_trace, Case, Trace),
    assertion(Trace == []),
    get_dict(expected_direct, Case, Direct),
    get_dict(status, Direct, DirectStatus),
    assertion(DirectStatus == "fail"),
    get_dict(wires, Direct, Wires),
    get_dict(fail, Wires, FailW),
    get_dict(p, Wires, PW),
    get_dict(done, Wires, DoneW),
    assertion(FailW =:= 1),
    assertion(PW =:= 0),
    assertion(DoneW =:= 0).

:- end_tests(wam_circuit_json).

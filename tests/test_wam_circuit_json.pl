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

:- end_tests(wam_circuit_json).

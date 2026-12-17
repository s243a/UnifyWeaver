:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% anc_tree_dist_row_case.pl - export wam_circuit_ancestry's tree_dist
% lowering, on the PTX row interface, as a Circuit IR case (JSON).
%
% Reads {"parents": [...], "count": "table" | "rowsum"} on stdin, where
% parents[i-1] is node i's parent (0 for the root), topologically
% numbered. Writes the case to stdout: name, decls, state0 (with the
% chain and anc_count tables filled in), ops. Python's
% ptx_tree_distance.ancestry_case/2 calls this; the op then runs the case
% through ptx_codegen.emit_row_ptx, like #4498's own builder.
%
% Usage: swipl scripts/anc_tree_dist_row_case.pl < in.json > case.json

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module('../src/unifyweaver/targets/wam_circuit_ancestry').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').

:- initialization(main, main).

main(_) :-
    json_read_dict(user_input, In),
    must_be(list(nonneg), In.parents),
    atom_string(Cnt, In.get(count, "table")),
    anc_forest_from_parents(In.parents, F),
    anc_lower_rows(tree_dist(Cnt), F, Decls, Ops),
    anc_build_tables(F, Tables, _),
    anc_init_state(Decls, Tables, State0),
    anc_forest_info(F, N, D, _),
    format(atom(Name), 'anc_tree_dist_rows_~w_n~d_d~d', [Cnt, N, D]),
    cir_export_eval_case(Name, Decls, State0, Ops, Case0),
    del_dict(expected, Case0, _, Case),
    json_write_dict(user_output, Case, [width(0)]),
    nl.

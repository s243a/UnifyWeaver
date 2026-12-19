:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for three-valued quantifiers as min/max trees (proposal A7):
% K3 (one wire, scaled 0/1/2) and Belnap (two channels), each checked
% against a reference fold that does not use the circuit, exhaustively on
% small domains, plus hand-written fixtures with stated answers.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_quantifiers.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).

:- begin_tests(wam_circuit_quantifiers).

k3_values([false, unknown, true]).
belnap_values([false, unknown, true, both]).

% All rows of length N over atoms Atoms, each atom taking a value in Vals.
rows(N, Atoms, Vals, Rows) :-
    length(Rows, N),
    maplist(row(Atoms, Vals), Rows).
row(Atoms, Vals, Row) :-
    maplist([A, A-V]>>member(V, Vals), Atoms, Row).

bodies([ p,
         not(p),
         and(p, q),
         or(p, q),
         implies(p, q),
         and(p, not(q)),
         or(not(p), and(p, q)) ]).

% ---------------------------------------------------------------------
% min / max nodes
% ---------------------------------------------------------------------

% Evaluate one min/max node on constants; read it back through a declared
% wire named out.
eval_node(Lower, A, B, V) :-
    Decls = decls([], [state_wire(fail, grid(0, 1)),
                       state_wire(incomplete, grid(0, 1)),
                       state_wire(out, grid(0, 2))]),
    cir_init_state(Decls, S0),
    call(Lower, out, A, B, Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, ok),
    cir_get_wire(S, out, V).

test(min_max_exhaustive) :-
    forall(( between(0, 2, A), between(0, 2, B) ),
           ( eval_node(cir_lower_min2, A, B, Mn), Mn =:= min(A, B),
             eval_node(cir_lower_max2, A, B, Mx), Mx =:= max(A, B) )).

test(tree_shape) :-
    forall(between(1, 9, N),
           ( cir_lower_k3_quant(forall, p, N, q, Ops),
             include([O]>>(O = reglu(_, _, _)), Ops, Relus),
             length(Relus, R),
             R =:= N - 1 )),
    cir_reduce_depth(1, 0),
    cir_reduce_depth(2, 1),
    cir_reduce_depth(5, 3),
    cir_reduce_depth(8, 3),
    cir_reduce_depth(9, 4).

% ---------------------------------------------------------------------
% Exhaustive parity with the reference folds
% ---------------------------------------------------------------------

test(k3_and_belnap_match_reference_k3_inputs) :-
    k3_values(Vals),
    bodies(Bodies),
    forall(( member(Body, Bodies),
             quant_body_atoms(Body, Atoms),
             between(0, 3, N),
             rows(N, Atoms, Vals, Rows),
             member(Q, [forall, exists]) ),
           ( k3_ref_quant(Q, Body, Rows, Ref),
             cir_run_k3_quant(Q, Body, Rows, K3),
             cir_run_belnap_quant(Q, Body, Rows, Bel),
             k3_to_belnap(Ref, RefBel),
             (   K3 == Ref, Bel == RefBel
             ->  true
             ;   format(user_error, "mismatch ~w ~w ~w: ref ~w k3 ~w belnap ~w~n",
                        [Q, Body, Rows, Ref, K3, Bel]),
                 fail
             ) )).

test(single_atom_k3_up_to_six_members) :-
    k3_values(Vals),
    forall(( between(4, 6, N),
             rows(N, [p], Vals, Rows),
             member(Q, [forall, exists]) ),
           ( k3_ref_quant(Q, p, Rows, Ref),
             cir_run_k3_quant(Q, p, Rows, Ref) )).

test(belnap_with_conflicts) :-
    belnap_values(Vals),
    forall(( member(Body, [p, not(p), and(p, q), or(p, q), implies(p, q)]),
             quant_body_atoms(Body, Atoms),
             between(0, 2, N),
             rows(N, Atoms, Vals, Rows),
             member(Q, [forall, exists]) ),
           ( belnap_ref_quant(Q, Body, Rows, Ref),
             cir_run_belnap_quant(Q, Body, Rows, Ref) )).

% ---------------------------------------------------------------------
% Fixtures with stated answers (Cyc / PyroLogi style KB questions)
% ---------------------------------------------------------------------

% "Every bird has feathers": eagle and sparrow known, nothing known
% about the third bird -> unknown, not false.
test(fixture_forall_open_world, Got == unknown) :-
    cir_run_k3_quant(forall, feathers,
                     [[feathers-true], [feathers-true], [feathers-unknown]], Got).

% One explicit counterexample decides forall, whatever else is unknown.
test(fixture_forall_counterexample, Got == false) :-
    cir_run_k3_quant(forall, feathers,
                     [[feathers-unknown], [feathers-false], [feathers-true]], Got).

% One witness decides exists.
test(fixture_exists_witness, Got == true) :-
    cir_run_k3_quant(exists, flies,
                     [[flies-false], [flies-unknown], [flies-true]], Got).

% exists is false only when every member is known false.
test(fixture_exists_all_false, Got == false) :-
    cir_run_k3_quant(exists, flies, [[flies-false], [flies-false]], Got).

test(fixture_exists_unknown, Got == unknown) :-
    cir_run_k3_quant(exists, flies, [[flies-false], [flies-unknown]], Got).

% Empty domain: forall is true, exists is false, in both encodings.
test(fixture_empty_domain) :-
    cir_run_k3_quant(forall, p, [], true),
    cir_run_k3_quant(exists, p, [], false),
    cir_run_belnap_quant(forall, p, [], true),
    cir_run_belnap_quant(exists, p, [], false).

% "Every bird that flies has wings": the penguin doesn't fly, so the
% implication holds for it even with wings unknown.
test(fixture_implication, Got == true) :-
    cir_run_k3_quant(forall, implies(flies, wings),
                     [[flies-true, wings-true],
                      [flies-false, wings-unknown]], Got).

% Belnap keeps a pro/con conflict visible; K3 has no value for it.
test(fixture_belnap_conflict, Got == both) :-
    cir_run_belnap_quant(forall, p, [[p-true], [p-both]], Got).

test(fixture_belnap_conflict_and_counterexample, Got == false) :-
    % for = min(1, 0) = 0 and against = max(1, 1) = 1, so the result is
    % false: the counterexample settles it and the conflict adds nothing.
    cir_run_belnap_quant(forall, p, [[p-both], [p-false]], Got).

:- end_tests(wam_circuit_quantifiers).

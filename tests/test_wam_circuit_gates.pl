:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for wam_circuit_gates: two-channel connectives, the staged
% hard-then-soft gate and the keep mask, on the exact (CPU) evaluator.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_gates.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module('../src/unifyweaver/targets/wam_circuit_gates').
:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').

truths([true, false, unknown, both]).

% ---------------------------------------------------------------------------
% Connectives
% ---------------------------------------------------------------------------

% Belnap's four-valued tables, written out (for, against bits are not used
% here, so this does not restate the circuit's formulas).
and_table([ true-true-true,       true-false-false,     true-unknown-unknown,  true-both-both,
            false-true-false,     false-false-false,    false-unknown-false,   false-both-false,
            unknown-true-unknown, unknown-false-false,  unknown-unknown-unknown, unknown-both-false,
            both-true-both,       both-false-false,     both-unknown-false,    both-both-both ]).

or_table([  true-true-true,       true-false-true,      true-unknown-true,     true-both-true,
            false-true-true,      false-false-false,    false-unknown-unknown, false-both-both,
            unknown-true-true,    unknown-false-unknown, unknown-unknown-unknown, unknown-both-true,
            both-true-true,       both-false-both,      both-unknown-true,     both-both-both ]).

:- begin_tests(gate_connectives).

test(and_stated_table) :-
    and_table(T),
    forall(member(A-B-Want, T),
           ( cir_run_connective(and, A, B, Got), assertion(Got == Want),
             connective_ref(and, A, B, Ref), assertion(Ref == Want) )).

test(or_stated_table) :-
    or_table(T),
    forall(member(A-B-Want, T),
           ( cir_run_connective(or, A, B, Got), assertion(Got == Want),
             connective_ref(or, A, B, Ref), assertion(Ref == Want) )).

test(not_table) :-
    forall(member(A-Want, [true-false, false-true, unknown-unknown, both-both]),
           ( cir_run_connective(not, A, unknown, Got), assertion(Got == Want) )).

% Same answers as the A7 quantifier circuits: a two-member forall is and,
% a two-member exists is or.
test(agrees_with_a7_quantifiers) :-
    truths(Ts),
    forall(( member(A, Ts), member(B, Ts) ),
           ( cir_run_belnap_quant(forall, p, [[p-A], [p-B]], QAnd),
             cir_run_connective(and, A, B, GAnd), assertion(GAnd == QAnd),
             cir_run_belnap_quant(exists, p, [[p-A], [p-B]], QOr),
             cir_run_connective(or, A, B, GOr), assertion(GOr == QOr) )).

test(de_morgan) :-
    truths(Ts),
    forall(( member(A, Ts), member(B, Ts) ),
           ( cir_run_connective(and, A, B, AB), cir_run_connective(not, AB, unknown, L),
             cir_run_connective(not, A, unknown, NA), cir_run_connective(not, B, unknown, NB),
             cir_run_connective(or, NA, NB, R),
             assertion(L == R) )).

% not in place: the output wires are the input wires swapped
test(not_in_place) :-
    cir_lower_gate_not(f, a, a, f, Ops),
    Decls = decls([], [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
                        state_wire(f, grid(0, 1)), state_wire(a, grid(0, 1)) ]),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, f, 1, S1),
    cir_eval(Decls, Ops, S1, S),
    cir_get_wire(S, f, F), cir_get_wire(S, a, A),
    assertion(F-A == 1-0).

test(reserved_prefix, [throws(error(domain_error(_, cirg_x), _))]) :-
    cir_lower_gate_and(cirg_x, a1, f2, a2, f, a, _).

test(same_output_wires, [throws(error(domain_error(_, f), _))]) :-
    cir_lower_gate_or(f1, a1, f2, a2, f, f, _).

% An output may alias an input: AND of true (f1,a1) and false (f2,a2)
% written back over the false input's against wire must still be false
test(and_output_aliases_input) :-
    alias_run(and, 1-0, 0-1, fo, a2, F-A), assertion(F-A == 0-1),
    alias_run(or, 1-0, 0-1, f2, ao, F2-A2), assertion(F2-A2 == 1-0).

:- end_tests(gate_connectives).

alias_run(Op, F1-A1, F2-A2, OutF, OutA, F-A) :-
    findall(state_wire(W, grid(0, 1)),
            member(W, [fail, incomplete, f1, a1, f2, a2, fo, ao]), Ws),
    Decls = decls([], Ws),
    cir_init_state(Decls, S0),
    foldl([W-V, Si, So]>>cir_set_wire(Si, W, V, So),
          [f1-F1, a1-A1, f2-F2, a2-A2], S0, S1),
    (   Op == and -> cir_lower_gate_and(f1, a1, f2, a2, OutF, OutA, Ops)
    ;   cir_lower_gate_or(f1, a1, f2, a2, OutF, OutA, Ops)
    ),
    cir_eval(Decls, Ops, S1, S),
    cir_get_wire(S, OutF, F), cir_get_wire(S, OutA, A).

% ---------------------------------------------------------------------------
% The staged gate
% ---------------------------------------------------------------------------

% Hard evidence first; with none, the soft verdict decides. A conflict is
% kept and flagged, never pruned.
gate_table([ true-true-gate(show, hard),          true-false-gate(show, hard),
             true-unknown-gate(show, hard),       true-both-gate(show, hard),
             false-true-gate(prune, hard),        false-false-gate(prune, hard),
             false-unknown-gate(prune, hard),     false-both-gate(prune, hard),
             both-true-gate(keep, hard_conflict), both-false-gate(keep, hard_conflict),
             both-unknown-gate(keep, hard_conflict), both-both-gate(keep, hard_conflict),
             unknown-true-gate(show, soft),       unknown-false-gate(prune, soft),
             unknown-unknown-gate(keep, unknown), unknown-both-gate(keep, soft_conflict) ]).

:- begin_tests(staged_gate).

test(stated_table) :-
    gate_table(T),
    length(T, 16),
    forall(member(H-S-Want, T),
           ( cir_run_gate(H, S, Got), assertion(Got == Want),
             gate_ref(H, S, Ref), assertion(Ref == Want) )).

% Hard evidence blocks every soft addition: the readout channels equal the
% hard channels whenever any hard evidence is present.
test(hard_blocks_soft) :-
    truths(Ts),
    forall(( member(H, [true, false, both]), member(S, Ts) ),
           ( gate_wires(H, S, W),
             belnap_code(H, HF, HA),
             assertion(W.for-W.against == HF-HA),
             assertion(W.soft_conflict == 0) )).

% Only "against only" prunes; keep is never 0 when for is 1
test(keep_mask_rule) :-
    truths(Ts),
    forall(( member(H, Ts), member(S, Ts) ),
           ( gate_wires(H, S, W),
             Want is 1 - (W.against * (1 - W.for)),
             assertion(W.keep =:= Want),
             ( W.show =:= 1 -> assertion(W.keep =:= 1) ; true ) )).

test(one_answer) :-
    findall(G, cir_run_gate(unknown, both, G), Gs), assertion(length(Gs, 1)).

test(outputs_must_differ_from_inputs, [throws(error(domain_error(_, _), _))]) :-
    cir_lower_gate(gate_in(hf, ha, sf, sa), gate_out(hf, a, show, keep, hc, sc), _).

:- end_tests(staged_gate).

gate_wires(H, S, _{for:F, against:A, show:Show, keep:Keep, soft_conflict:SC}) :-
    belnap_code(H, HF, HA),
    belnap_code(S, SF, SA),
    findall(state_wire(W, grid(0, 1)),
            member(W, [fail, incomplete, h_for, h_against, s_for, s_against,
                       g_for, g_against, g_show, g_keep, g_hc, g_sc]),
            Ws),
    Decls = decls([], Ws),
    cir_init_state(Decls, S0),
    foldl([W-V, Si, So]>>cir_set_wire(Si, W, V, So),
          [h_for-HF, h_against-HA, s_for-SF, s_against-SA], S0, S1),
    cir_lower_gate(gate_in(h_for, h_against, s_for, s_against),
                   gate_out(g_for, g_against, g_show, g_keep, g_hc, g_sc), Ops),
    cir_eval(Decls, Ops, S1, Sx),
    maplist([N, V]>>cir_get_wire(Sx, N, V),
            [g_for, g_against, g_show, g_keep, g_sc], [F, A, Show, Keep, SC]).

% ---------------------------------------------------------------------------
% Keep mask over a table of candidates
% ---------------------------------------------------------------------------

:- begin_tests(keep_mask).

test(stated_example) :-
    Rows = [ row(unknown, true, 5),     % soft show
             row(unknown, false, 7),    % soft prune -> score 0
             row(true, false, 3),       % hard show beats soft against
             row(both, unknown, 2),     % hard conflict: kept
             row(unknown, both, 4),     % soft conflict: kept
             row(unknown, unknown, 9),  % unknown: kept
             row(false, true, 6) ],     % hard prune beats soft for
    cir_run_keep_mask(Rows, C, K, G),
    assertion(C == counts(5, 2, 1, 1)),
    assertion(K == [1, 0, 1, 1, 1, 1, 0]),
    assertion(G == [5, 0, 3, 2, 4, 9, 0]).

% A pruned zero must not outrank a kept negative score: the keep bit says
% which zeros are pruned
test(keep_bit_separates_pruned_zero_from_kept_negative) :-
    cir_run_keep_mask([row(unknown, false, 8), row(unknown, unknown, -3),
                       row(unknown, true, 0)], _, K, G),
    assertion(K == [0, 1, 1]),
    assertion(G == [0, -3, 0]).

test(empty) :-
    cir_run_keep_mask([], C, K, G),
    assertion(C == counts(0, 0, 0, 0)),
    assertion(K == []), assertion(G == []).

% Seeded random tables, several add-tree layers deep, against gate_ref/3
test(random_tables) :-
    set_random(seed(4535)),
    truths(Ts),
    forall(member(N, [1, 2, 3, 8, 17, 64]),
           ( length(Rows, N),
             maplist([row(H, S, X)]>>( random_member(H, Ts), random_member(S, Ts),
                                       random_between(-50, 50, X) ), Rows),
             cir_run_keep_mask(Rows, counts(K, Sh, HC, SC), KB, G),
             maplist([row(H, S, _), A-B]>>gate_ref(H, S, gate(A, B)), Rows, Refs),
             aggregate_all(count, member(show-_, Refs), WShow),
             aggregate_all(count, ( member(A0-_, Refs), A0 \== prune ), WKept),
             aggregate_all(count, member(_-hard_conflict, Refs), WHC),
             aggregate_all(count, member(_-soft_conflict, Refs), WSC),
             maplist([row(_, _, X), A1-_, Y]>>( A1 == prune -> Y = 0 ; Y = X ),
                     Rows, Refs, WG),
             maplist([A2-_, B2]>>( A2 == prune -> B2 = 0 ; B2 = 1 ), Refs, WKB),
             assertion(KB == WKB),
             assertion(K-Sh-HC-SC == WKept-WShow-WHC-WSC),
             assertion(G == WG) )).

test(count_wires_distinct, [throws(error(domain_error(distinct_kept_and_shown_wires, n), _))]) :-
    cir_lower_keep_mask(2, n, n, _).

test(count_wire_not_generated_name, [throws(error(domain_error(_, gs_0), _))]) :-
    cir_lower_keep_mask(2, gs_0, shown, _).

test(count_wire_not_fixed_name, [throws(error(domain_error(_, hard_conflicts), _))]) :-
    cir_lower_keep_mask(2, kept, hard_conflicts, _).

test(generated_like_but_free_name_ok) :-
    cir_lower_keep_mask(1, gs_total, kp_x, _).

test(domain_limit, [throws(error(domain_error(_, 16777217), _))]) :-
    cir_lower_keep_mask(16777217, kept, shown, _).

:- end_tests(keep_mask).

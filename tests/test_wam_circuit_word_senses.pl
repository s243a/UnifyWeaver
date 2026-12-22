:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for examples/wam_circuit_word_senses/normal_senses.pl: the word
% "normal" as three field contexts (A7, #4521), and the three things the
% gate could pass (a sense id, Booleans, an embedding) on today's IR ops.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_word_senses.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module('../examples/wam_circuit_word_senses/normal_senses').
:- use_module('../src/unifyweaver/targets/wam_circuit_contexts').

answers(Q, As) :-
    query_tables(Q, T),
    cir_run_context_all(T, As).

:- begin_tests(normal_fields).

% Each definition lives in one field; the others have no rule for it.
test(definitions_are_field_local) :-
    answers(perpendicular, As1),
    assertion(As1 == [geometry-answer(true, hard), statistics-answer(unknown, none),
                      everyday-answer(unknown, none)]),
    answers(bell_shaped, As2),
    assertion(As2 == [geometry-answer(unknown, none), statistics-answer(true, hard),
                      everyday-answer(unknown, none)]),
    answers(skewed, As3),
    assertion(As3 == [geometry-answer(unknown, none), statistics-answer(false, hard),
                      everyday-answer(unknown, none)]).

% "typical" is answered by two fields, softly: the honest split case.
test(typical_is_answered_by_two_fields) :-
    answers(typical, As),
    assertion(As == [geometry-answer(unknown, none), statistics-answer(true, soft),
                     everyday-answer(true, soft)]).

% A clear classifier margin picks one field; a near tie reports every field.
test(infer_picks_or_reports) :-
    query_tables(perpendicular, T),
    cir_run_context_infer(T, [9, 1, 2], 4, R1),
    assertion(R1 == picked(geometry, answer(true, hard))),
    query_tables(typical, T2),
    cir_run_context_infer(T2, [0, 5, 6], 4, R2),
    assertion(R2 = report(_)).

test(sense_ids_follow_field_order) :-
    fields(Fs),
    findall(S, ( member(F, Fs), sense_of_normal(F, S) ), Ss),
    assertion(Ss == [0, 1, 2]).

:- end_tests(normal_fields).

:- begin_tests(gate_passes).

% The id: a sense lookup then the rule read, equal to the routed answer
% for every field, and incomplete (not a wrong row) out of range.
test(id_equals_route) :-
    forall(( query(Q, _), between(0, 2, I) ),
           ( gate_pass_id(Q, I, A, St),
             query_tables(Q, T), context_ref(T, I, Ref),
             assertion(St == ok), assertion(A == Ref) )).

test(id_out_of_range_is_incomplete) :-
    forall(( query(Q, _), member(I, [-1, 3, 16777216]) ),
           ( gate_pass_id(Q, I, A, St),
             assertion(St == incomplete), assertion(A == answer(unknown, none)) )).

% One-hot Booleans are the id in unary: same answer as the route.
test(one_hot_booleans_equal_the_id) :-
    forall(( query(Q, _), member(Bits-I, [[1, 0, 0]-0, [0, 1, 0]-1, [0, 0, 1]-2]) ),
           ( gate_pass_bool(Q, Bits, answer(Tr, _), ok),
             query_tables(Q, T), context_ref(T, I, answer(RTr, _)),
             assertion(Tr == RTr) )).

% A single Boolean "technical sense" switches geometry and statistics on
% together. In a geometry sentence, the statistics rule leaks in: "normal
% means average" comes out true, although the geometry sense says nothing.
test(one_boolean_loses_the_sense) :-
    gate_pass_bool(typical, [1, 0, 0], answer(G, _), ok),
    assertion(G == unknown),
    gate_pass_bool(typical, [1, 1, 0], answer(Tech, Basis), ok),
    assertion(Tech-Basis == true-soft).

% The embedding: gated by a reglu (gate 0 zeroes it), and turned into a
% bit by a dot product and a threshold, ANDed with the gate. One unit on
% one dimension flips the bit: it is derived from a classifier, not stated.
test(embedding_gate_and_threshold) :-
    gate_pass_embedding([3, 1, 0, 2], [2, 1, 0, -1], 5, 1, B1, ok),
    assertion(B1 == 1),
    gate_pass_embedding([3, 1, 0, 3], [2, 1, 0, -1], 5, 1, B2, ok),
    assertion(B2 == 0),
    gate_pass_embedding([3, 1, 0, 2], [2, 1, 0, -1], 5, 0, B3, ok),
    assertion(B3 == 0).

% A closed gate gives 0 even when the threshold is 0 or negative, where the
% zeroed embedding would otherwise pass the threshold.
test(embedding_closed_gate_with_low_threshold) :-
    forall(member(Theta, [0, -1, -16777216]),
           ( gate_pass_embedding([3, 1, 0, 2], [2, 1, 0, -1], Theta, 0, B, ok),
             assertion(B == 0) )),
    gate_pass_embedding([0, 0, 0, 0], [2, 1, 0, -1], 0, 1, B1, ok),
    assertion(B1 == 1).

% Exact mode keeps the embedding on the integer grid: a fractional value
% is a contract error, not a rounding.
test(embedding_must_be_on_the_grid, [throws(error(domain_error(_, _), _))]) :-
    gate_pass_embedding([0.5, 1, 0, 2], [2, 1, 0, -1], 5, 1, _, _).

:- end_tests(gate_passes).

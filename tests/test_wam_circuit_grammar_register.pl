:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for examples/wam_circuit_grammar_register/grammar_register.pl:
% the parse state as a context, the toy grammar as soft rules with a few
% hard ones, the casual register inheriting the formal grammar, and the
% nested lookup (register -> grammar row, state -> role -> sense) as one
% exact circuit with a guard on every lookup.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_grammar_register.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module('../examples/wam_circuit_grammar_register/grammar_register').
:- use_module('../src/unifyweaver/targets/wam_circuit_contexts').

answers(S, C, As) :-
    fits_tables(S, C, T),
    cir_run_context_all(T, As).

word_id(W, I) :- words(Ws), once(nth0(I, Ws, W)).
state_id(S, I) :- states(Ss), once(nth0(I, Ss, S)).

:- begin_tests(parser).

% The parse state is the context: "the" opens a noun phrase.
test(determiner_opens_a_noun_phrase) :-
    parse_state([the], S1), assertion(S1 == after_det),
    parse_state([furthermore, the, old], S2), assertion(S2 == after_adj),
    parse_state([lol, we], S3), assertion(S3 == after_subj),
    parse_state([we, gonna], S4), assertion(S4 == after_aux),
    parse_state([we, sent, the, report], S5), assertion(S5 == after_obj),
    parse_state([], S6), assertion(S6 == start).

% Markers ("lol", "furthermore") are register cues the parser steps over.
test(markers_do_not_move_the_state) :-
    parse_state([we], A), parse_state([lol, we, btw], B),
    assertion(A == B).

% "can" and "fly" play a noun inside a noun phrase and keep their lexicon
% class (a modal, a verb) elsewhere: the grammar picks the role.
test(role_depends_on_the_state) :-
    role(can, after_det, C1), assertion(C1 == noun),
    role(can, after_subj, C2), assertion(C2 == aux),
    role(fly, after_adj, C3), assertion(C3 == noun),
    role(fly, after_aux, C4), assertion(C4 == verb).

:- end_tests(parser).

:- begin_tests(grammar).

% Hard rules only where the toy grammar truly forbids the word, and the
% same in both registers.
test(hard_rules_are_the_forbidden_cases) :-
    forall(member(S-C, [after_det-det, after_adj-det, after_prep-prep]),
           ( answers(S, C, As),
             assertion(As == [formal-answer(false, hard), casual-answer(false, hard)]) )).

% Every hard row is the same in both registers, so a hard mask doesn't
% depend on which register is picked (the demo relies on this when no
% register is picked).
test(hard_rows_agree_across_registers) :-
    states(Ss), classes(Cs),
    forall(( member(S, Ss), member(C, Cs) ),
           ( answers(S, C, [formal-F, casual-K]),
             (   ( F = answer(_, hard) ; K = answer(_, hard) )
             ->  assertion(F == K)
             ;   true
             ) )).

test(no_other_hard_rule) :-
    states(Ss), classes(Cs),
    forall(( member(S, Ss), member(C, Cs),
             \+ memberchk(S-C, [after_det-det, after_adj-det, after_prep-prep]) ),
           ( answers(S, C, As),
             assertion(\+ member(_-answer(_, hard), As)) )).

% Soft constraints: after a determiner a noun fits, a verb doesn't, by
% default; a pair the toy grammar doesn't decide is unknown.
test(soft_defaults) :-
    answers(after_det, noun, A1),
    assertion(A1 == [formal-answer(true, soft), casual-answer(true, soft)]),
    answers(after_det, verb, A2),
    assertion(A2 == [formal-answer(false, soft), casual-answer(false, soft)]),
    answers(after_obj, noun, A3),
    assertion(A3 == [formal-answer(unknown, none), casual-answer(unknown, none)]).

% The register picks the grammar: casual inherits formal and overrides
% subject drop and "gonna" after the subject, by rule id.
test(casual_overrides) :-
    forall(member(S-C, [start-verb, start-aux, start-slang_aux, after_subj-slang_aux]),
           ( answers(S, C, As),
             assertion(As == [formal-answer(false, soft), casual-answer(true, soft)]) )).

test(casual_equals_formal_elsewhere) :-
    states(Ss), classes(Cs),
    forall(( member(S, Ss), member(C, Cs),
             \+ memberchk(S-C, [start-verb, start-aux, start-slang_aux, after_subj-slang_aux]) ),
           ( answers(S, C, [formal-F, casual-K]), assertion(F == K) )).

% Pick and route: a clear register margin reads that register's grammar;
% a near tie reports both.
test(infer_picks_or_reports) :-
    fits_tables(after_subj, slang_aux, T),
    cir_run_context_infer(T, [0, 9], 4, R1),
    assertion(R1 == picked(casual, answer(true, soft))),
    cir_run_context_infer(T, [9, 0], 4, R2),
    assertion(R2 == picked(formal, answer(false, soft))),
    cir_run_context_infer(T, [3, 4], 4, R3),
    assertion(R3 == report([formal-answer(false, soft), casual-answer(true, soft)])).

:- end_tests(grammar).

:- begin_tests(nested_lookup).

% The chained circuit equals the per-register answer of the context
% tables for every register, state and word.
test(lookup_equals_context_tables) :-
    registers(Rs), states(Ss), words(Ws), senses(Ns),
    forall(( nth0(RI, Rs, R), nth0(SI, Ss, S), nth0(WI, Ws, W) ),
           ( fill_lookup(RI, SI, WI, Ans, SenseId, St),
             role(W, S, C), answers(S, C, As), memberchk(R-Ref, As),
             word_sense(W, C, R, Sense), nth0(RefId, Ns, Sense),
             assertion(St == ok), assertion(Ans == Ref),
             assertion(SenseId == RefId) )).

% Register and role pick the sense.
test(senses) :-
    senses(Ns),
    state_id(after_det, D), state_id(after_subj, Sb), state_id(after_verb, V),
    word_id(can, Can), word_id(sick, Sick), word_id(cool, Cool),
    fill_lookup(0, D, Can, _, N1, ok),  nth0(N1, Ns, X1), assertion(X1 == container),
    fill_lookup(1, Sb, Can, _, N2, ok), nth0(N2, Ns, X2), assertion(X2 == able),
    fill_lookup(0, V, Sick, _, N3, ok), nth0(N3, Ns, X3), assertion(X3 == ill),
    fill_lookup(1, V, Sick, _, N4, ok), nth0(N4, Ns, X4), assertion(X4 == great),
    fill_lookup(1, V, Cool, _, N5, ok), nth0(N5, Ns, X5), assertion(X5 == excellent).

% Every lookup is guarded: an id out of range in any position is
% incomplete with no answer and no sense, never slot 0 (which would be a
% valid register, state, word and class).
test(out_of_range_is_incomplete_everywhere) :-
    forall(member(In, [ [-1, 0, 0], [2, 0, 0], [16777216, 0, 0],
                        [0, -1, 0], [0, 8, 0], [0, 16777216, 0],
                        [0, 0, -1], [0, 0, 1000], [0, 0, 16777216],
                        [-16777216, -16777216, -16777216] ]),
           ( In = [R, S, W],
             fill_lookup(R, S, W, Ans, Sense, St),
             assertion(St == incomplete),
             assertion(Ans == answer(unknown, none)),
             assertion(Sense == none) )).

:- end_tests(nested_lookup).

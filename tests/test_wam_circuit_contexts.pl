:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for wam_circuit_contexts: contexts gate which hard rules apply
% (A7, #4521), on the exact (CPU) evaluator.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_contexts.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module('../src/unifyweaver/targets/wam_circuit_contexts').
:- use_module('../src/unifyweaver/targets/wam_circuit_gates').
:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers', [belnap_code/3]).
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').

truths([true, false, unknown, both]).

% All 16 cells: any mix of the four evidence bits.
cell(cell(HF, HA, SF, SA)) :-
    member(HF, [0, 1]), member(HA, [0, 1]), member(SF, [0, 1]), member(SA, [0, 1]).

cells(0, []) :- !.
cells(N, [C | Cs]) :- cell(C), N1 is N - 1, cells(N1, Cs).

tables(Rows, ctx_tables(Names, Ids, Rows)) :-
    length(Rows, C),
    Rows = [R0 | _], length(R0, N),
    numlist_names(c, C, Names),
    numlist_names(r, N, Ids).

numlist_names(_, 0, []) :- !.
numlist_names(P, K, Names) :-
    Max is K - 1,
    findall(Nm, ( between(0, Max, I), atomic_list_concat([P, I], Nm) ), Names).

random_tables(C, N, T) :-
    length(Rows, C),
    maplist([R]>>( length(R, N), maplist([X]>>random_cell(X), R) ), Rows),
    (   N =:= 0
    ->  numlist_names(c, C, Names), T = ctx_tables(Names, [], Rows)
    ;   tables(Rows, T)
    ).

% Mostly empty cells, so that hard and soft evidence are both common.
random_cell(cell(HF, HA, SF, SA)) :-
    maplist([B]>>( random_between(0, 3, X), ( X =:= 0 -> B = 1 ; B = 0 ) ),
            [HF, HA, SF, SA]).

penguin_spec([
    context(real_world, none,
            [rule(birds_fly, soft, true), rule(penguins_dont_fly, hard, false)]),
    context(story, real_world,
            [off(penguins_dont_fly), rule(this_penguin_flies, hard, true)]),
    context(story_without_override, real_world,
            [rule(this_penguin_flies, hard, true)])
]).

% "The car was red", reported by a witness. Camera footage says it was
% not; the witness's report is recorded in a reported-claim context; there
% is no evidence about what the witness believed.
witness_spec([
    context(real_world, none, [rule(camera_footage, hard, false)]),
    context(said_by_witness, none, [rule(witness_report, hard, true)]),
    context(believed_by_witness, none, [])
]).

% ---------------------------------------------------------------------------

:- begin_tests(context_rows).

% One context, one or two rule rows, every cell: the circuit matches the
% reference, in both the per-context and the routed form.
test(exhaustive_one_context) :-
    forall(( between(1, 2, N), cells(N, Cells) ),
           ( tables([Cells], T),
             context_ref(T, 0, Ref),
             cir_run_context_all(T, [c0-All]), assertion(All == Ref),
             cir_run_context_route(T, 0, Rt), assertion(Rt == Ref) )).

% With one row, the context circuit is the staged gate of wam_circuit_gates.
test(one_row_is_the_staged_gate) :-
    truths(Ts),
    forall(( member(H, Ts), member(S, Ts) ),
           ( belnap_code(H, HF, HA), belnap_code(S, SF, SA),
             tables([[cell(HF, HA, SF, SA)]], T),
             cir_run_context_route(T, 0, answer(Truth, Basis)),
             cir_run_gate(H, S, gate(Action, GBasis)),
             gate_ref(H, S, gate(Action, GBasis)),
             expected_action(Truth, Action),
             assertion(basis_agrees(Basis, GBasis)) )).

expected_action(true, show).
expected_action(false, prune).
expected_action(unknown, keep).
expected_action(both, keep).

basis_agrees(B, B) :- !.
basis_agrees(none, unknown).

% Rows pool evidence (Belnap's knowledge join on both channels), so one
% hard row for and one hard row against give both, not or(true, false).
test(rows_pool_evidence) :-
    tables([[cell(1, 0, 0, 0), cell(0, 1, 0, 0)]], T),
    cir_run_context_route(T, 0, A),
    assertion(A == answer(both, hard_conflict)).

% A soft row never reopens what a hard row decided.
test(hard_blocks_soft_across_rows) :-
    tables([[cell(0, 1, 0, 0), cell(0, 0, 1, 0), cell(0, 0, 1, 0)]], T),
    cir_run_context_route(T, 0, A),
    assertion(A == answer(false, hard)).

test(no_rows) :-
    T = ctx_tables([a, b], [], [[], []]),
    cir_run_context_all(T, As),
    assertion(As == [a-answer(unknown, none), b-answer(unknown, none)]),
    cir_run_context_route(T, 1, R),
    assertion(R == answer(unknown, none)).

:- end_tests(context_rows).

% ---------------------------------------------------------------------------

:- begin_tests(context_route).

test(random_route_matches_all_and_ref) :-
    set_random(seed(4521)),
    forall(( member(C-N, [1-3, 2-1, 2-4, 3-3, 4-5, 5-2]), between(1, 6, _) ),
           ( random_tables(C, N, T),
             cir_run_context_all(T, All),
             CMax is C - 1,
             forall(between(0, CMax, Ci),
                    ( context_ref(T, Ci, Ref),
                      T = ctx_tables(Names, _, _), nth0(Ci, Names, Nm),
                      memberchk(Nm-A, All), assertion(A == Ref),
                      cir_run_context_route(T, Ci, R), assertion(R == Ref) )) )).

% An id outside 0..C-1 is incomplete (A4), not clamped, also with no rows.
test(out_of_range_id_is_incomplete) :-
    set_random(seed(1)),
    forall(( member(C-N, [1-0, 1-2, 3-0, 3-4]), member(Id, [-1, C, 7]) ),
           ( random_tables(C, N, T),
             catch(( cir_run_context_route(T, Id, _), Got = ok ),
                   error(domain_error(circuit_status_ok, St), _), Got = St),
             assertion(Got == incomplete) )).

% Ids at the ends of the wire grid: incomplete, and no exact-grid error
% from multiplying the id by N (the rows are read at a masked, safe id).
test(grid_end_ids_are_incomplete) :-
    forall(( member(C-N, [1-2, 3-4, 2-0]), member(Id, [16777216, -16777216]) ),
           ( set_random(seed(5)), random_tables(C, N, T),
             catch(( cir_run_context_route(T, Id, _), Got = ok ),
                   error(domain_error(circuit_status_ok, St), _), Got = St),
             assertion(Got == incomplete) )).

% On a bad id every routed output is 0, even where context 0 has evidence.
test(bad_id_outputs_masked) :-
    tables([[cell(1, 1, 1, 1)]], T),
    cir_context_decls(1, 1, Decls),
    cir_context_state0(T, [], 16777216, S0),
    cir_lower_context_route(1, 1, cx_ctx, Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, incomplete),
    forall(member(W, [rt_for, rt_against, rt_hard, rt_hard_conflict, rt_soft_conflict]),
           ( cir_get_wire(S, W, V), assertion(V =:= 0) )).

% The route reads 4N rows plus one guard, at computed indices.
test(route_shape) :-
    cir_lower_context_route(3, 5, cx_ctx, Ops),
    aggregate_all(count, member(index_read(_, _, _), Ops), Reads),
    assertion(Reads =:= 21),
    forall(member(index_read(_, Tab, Idx), Ops),
           ( Tab == cx_score -> assertion(Idx == cx_ctx) ; assertion(atom(Idx)) )),
    % Row indices come from the safe id, never from cx_ctx itself.
    forall(member(affine(_, _, Terms), Ops),
           assertion(\+ memberchk(_ * cx_ctx, Terms))).

% The per-context form reads each context only at its own indices.
test(all_reads_own_indices) :-
    cir_lower_context_all(3, 4, Ops),
    findall(Idx, member(index_read(_, _, Idx), Ops), Idxs),
    msort(Idxs, Sorted),
    findall(I, ( between(0, 11, I), between(1, 4, _) ), Want),
    assertion(Sorted == Want).

:- end_tests(context_route).

% ---------------------------------------------------------------------------

:- begin_tests(context_pick).

pick_circuit(Scores, Theta, Picked, Id) :-
    length(Scores, C),
    cir_context_decls(C, 0, Decls),
    cir_init_state(Decls, S0),
    cir_set_table(S0, cx_score, Scores, S1),
    cir_lower_context_pick(C, Theta, cx_score, Ops),
    cir_eval(Decls, Ops, S1, S),
    cir_get_status(S, ok),
    cir_get_wire(S, cx_picked, Picked),
    cir_get_wire(S, cx_id, Id).

score_lists(C, Lo, Hi, Ss) :-
    length(Ss, C), maplist([X]>>between(Lo, Hi, X), Ss).

test(exhaustive_small_scores) :-
    forall(( between(1, 3, C), score_lists(C, -2, 2, Ss), between(1, 3, Theta) ),
           ( pick_circuit(Ss, Theta, P, Id),
             context_pick_ref(Ss, Theta, Ref),
             (   Ref = picked(I)
             ->  assertion(P =:= 1), assertion(Id =:= I)
             ;   assertion(P =:= 0), assertion(Id =:= 0)
             ) )).

test(ties_never_pick) :-
    pick_circuit([4, 4, 0], 1, P, _), assertion(P =:= 0).

test(one_context_always_picked) :-
    pick_circuit([-9], 5, P, Id), assertion(P-Id == 1-0).

% Scores at the ends of the grid: differences stay exact.
test(grid_ends) :-
    pick_circuit([8388608, -8388608], 16777216, P1, Id1),
    assertion(P1-Id1 == 1-0),
    pick_circuit([-8388608, 8388608, 8388607], 1, P2, Id2),
    assertion(P2-Id2 == 1-1),
    pick_circuit([-8388608, 8388608, 8388608], 1, P3, _),
    assertion(P3 =:= 0).

test(score_off_grid, [throws(error(_, _))]) :-
    pick_circuit([8388609, 0], 1, _, _).

test(theta_zero_rejected, [throws(error(type_error(positive_integer, 0), _))]) :-
    cir_lower_context_pick(2, 0, cx_score, _).

test(theta_too_big, [throws(error(domain_error(context_margin_at_most_2_pow_24, _), _))]) :-
    cir_lower_context_pick(2, 16777217, cx_score, _).

:- end_tests(context_pick).

% ---------------------------------------------------------------------------

:- begin_tests(context_infer).

test(random_infer_matches_ref) :-
    set_random(seed(17)),
    forall(( member(C-N, [1-2, 2-3, 3-2, 4-4]), between(1, 8, _) ),
           ( random_tables(C, N, T),
             length(Ss, C), maplist([X]>>random_between(-3, 3, X), Ss),
             random_between(1, 3, Theta),
             cir_run_context_infer(T, Ss, Theta, Got),
             context_infer_ref(T, Ss, Theta, Ref),
             assertion(Got == Ref) )).

% Scores choose scope, never truth: each context's own answer is the same
% whatever the scores are.
test(scores_do_not_change_answers) :-
    set_random(seed(3)),
    random_tables(3, 4, T),
    cir_run_context_all(T, All),
    forall(member(Ss, [[9, 0, 0], [0, 9, 0], [0, 0, 9], [1, 1, 1]]),
           ( cir_run_context_infer(T, Ss, 2, R),
             (   R = picked(Nm, A) -> memberchk(Nm-A0, All), assertion(A == A0)
             ;   assertion(R == report(All))
             ) )).

% ans_for / ans_against are unknown when nothing is picked.
test(no_pick_answer_unknown) :-
    penguin_spec(Spec), cir_context_tables(Spec, T),
    cir_context_decls(3, 3, Decls),
    cir_context_state0(T, [2, 2, 0], 0, S0),
    cir_lower_context_infer(3, 3, 1, Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_wire(S, cx_picked, 0),
    cir_get_wire(S, ans_for, F), cir_get_wire(S, ans_against, A),
    assertion(F-A == 0-0).

:- end_tests(context_infer).

% ---------------------------------------------------------------------------

:- begin_tests(context_inheritance).

test(penguin_contexts) :-
    penguin_spec(Spec),
    cir_context_tables(Spec, T),
    T = ctx_tables(Names, Ids, _),
    assertion(Names == [real_world, story, story_without_override]),
    assertion(Ids == [birds_fly, penguins_dont_fly, this_penguin_flies]),
    cir_run_context_all(T, All),
    assertion(All == [ real_world-answer(false, hard),
                       story-answer(true, hard),
                       story_without_override-answer(both, hard_conflict) ]).

% Picked by the classifier: the story's flying penguin needs no override
% of the logic, and the real world still says penguins don't fly.
test(penguin_picked) :-
    penguin_spec(Spec), cir_context_tables(Spec, T),
    cir_run_context_infer(T, [0, 6, 1], 3, R1),
    assertion(R1 == picked(story, answer(true, hard))),
    cir_run_context_infer(T, [6, 0, 1], 3, R2),
    assertion(R2 == picked(real_world, answer(false, hard))),
    cir_run_context_infer(T, [5, 4, 0], 3, R3),
    assertion(R3 = report(_)).

% A plain bird gets the default in both contexts.
test(default_inherited) :-
    cir_context_tables([ context(world, none, [rule(birds_fly, soft, true)]),
                         context(story, world, []) ], T),
    cir_run_context_all(T, All),
    assertion(All == [world-answer(true, soft), story-answer(true, soft)]).

% A child rule with the parent's id replaces it (select by specificity).
test(child_replaces_parent_rule) :-
    cir_context_tables([ context(world, none, [rule(birds_fly, soft, true)]),
                         context(odd_story, world, [rule(birds_fly, soft, false)]) ], T),
    cir_run_context_all(T, All),
    assertion(All == [world-answer(true, soft), odd_story-answer(false, soft)]).

% Grandchild inherits the resolved parent, overrides included.
test(chain) :-
    cir_context_tables([ context(a, none, [rule(r1, hard, false)]),
                         context(b, a, [off(r1), rule(r2, soft, true)]),
                         context(c, b, []) ], T),
    cir_run_context_all(T, All),
    assertion(All == [a-answer(false, hard), b-answer(true, soft), c-answer(true, soft)]).

% Picking a context and judging a claim are different operations: the
% reported claim is true in the witness's report, false in the world, and
% the witness's belief is unknown, so nothing here says "lie".
test(mistaken_witness) :-
    witness_spec(Spec), cir_context_tables(Spec, T),
    cir_run_context_all(T, All),
    assertion(All == [ real_world-answer(false, hard),
                       said_by_witness-answer(true, hard),
                       believed_by_witness-answer(unknown, none) ]),
    cir_run_context_infer(T, [0, 5, 0], 2, R),
    assertion(R == picked(said_by_witness, answer(true, hard))).

test(off_unknown_rule, [throws(error(existence_error(inherited_rule_to_turn_off(b), r9), _))]) :-
    cir_context_tables([ context(a, none, []), context(b, a, [off(r9)]) ], _).

test(parent_must_come_first, [throws(error(existence_error(earlier_parent_context, b), _))]) :-
    cir_context_tables([ context(a, b, []), context(b, none, []) ], _).

test(duplicate_name, [throws(error(domain_error(unique_context_name, a), _))]) :-
    cir_context_tables([ context(a, none, []), context(a, none, []) ], _).

test(bad_kind, [throws(error(type_error(oneof([hard, soft]), firm), _))]) :-
    cir_context_tables([ context(a, none, [rule(r, firm, true)]) ], _).

test(off_unbound, [throws(error(instantiation_error, _))]) :-
    cir_context_tables([ context(a, none, [rule(r1, hard, true)]),
                         context(b, a, [off(_)]) ], _).

test(no_contexts, [throws(error(domain_error(at_least_one_context, []), _))]) :-
    cir_context_tables([], _).

:- end_tests(context_inheritance).

% ---------------------------------------------------------------------------

:- begin_tests(context_validation).

test(zero_contexts, [throws(error(type_error(positive_integer, 0), _))]) :-
    cir_context_decls(0, 1, _).

test(too_many_entries, [throws(error(domain_error(context_tables_at_most_2_pow_24_entries, _), _))]) :-
    cir_lower_context_all(4097, 4097, _).

test(too_many_contexts, [throws(error(domain_error(contexts_at_most_2_pow_24, _), _))]) :-
    cir_context_decls(16777217, 0, _).

test(pick_too_many_contexts, [throws(error(domain_error(contexts_at_most_2_pow_24, _), _))]) :-
    cir_lower_context_pick(16777217, 1, cx_score, _).

% Rows must have the declared shape: right total, wrong split is refused.
test(rows_shape_checked, [throws(error(domain_error(rule_rows_per_context(1), []), _))]) :-
    T = ctx_tables([a, b], [r], [[], [cell(1, 0, 0, 0), cell(0, 1, 0, 0)]]),
    cir_context_state0(T, [], 0, _).

test(rows_count_checked, [throws(error(domain_error(context_rows(2), _), _))]) :-
    cir_context_state0(ctx_tables([a, b], [r], [[cell(0, 0, 0, 0)]]), [], 0, _).

test(cell_bits_checked, [throws(error(domain_error(rule_row_cell, cell(2, 0, 0, 0)), _))]) :-
    cir_context_state0(ctx_tables([a], [r], [[cell(2, 0, 0, 0)]]), [], 0, _).

test(reserved_ctx_wire, [throws(error(domain_error(wire_name_without_reserved_prefix_cirx_, cirx_1), _))]) :-
    cir_lower_context_route(2, 2, cirx_1, _).

:- end_tests(context_validation).

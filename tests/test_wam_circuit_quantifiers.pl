:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for three-valued quantifiers as min/max trees (proposal A7):
% K3 (one wire, scaled 0/1/2) and Belnap (two channels), each checked
% against a reference fold that does not use the circuit, exhaustively on
% small domains, plus hand-written fixtures with stated answers. The
% counting quantifiers (at_least/at_most/exactly/most) are checked the
% same way, and also against forall/exists and a supervaluation over the
% open members.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_quantifiers.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).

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
% Scratch-wire names never collide with the caller's wires
% ---------------------------------------------------------------------

% Reduce Ins (declared wires with the given values) into Out.
eval_reduce(Kind, Identity, Named, Out, V) :-
    pairs_keys(Named, Ins),
    findall(state_wire(W, grid(0, 2)), member(W-_, Named), InWires),
    append([ [state_wire(fail, grid(0, 1)),
              state_wire(incomplete, grid(0, 1)),
              state_wire(Out, grid(0, 2))],
             InWires ], Wires),
    Decls = decls([], Wires),
    cir_init_state(Decls, S0),
    foldl([W-X, A0, A]>>cir_set_wire(A0, W, X, A), Named, S0, S1),
    cir_lower_reduce(Kind, Identity, Ins, Out, Ops),
    cir_eval(Decls, Ops, S1, S),
    cir_get_status(S, ok),
    cir_get_wire(S, Out, V).

% Before the fix, reducing into q wrote the scratch wire q_l0_0 before
% reading the input of the same name.
test(reduce_input_named_like_old_scratch_wire) :-
    eval_reduce(min, 2, [q_l0_0-2, b-0, c-2, q_l1_0-1], q, Min),
    Min =:= 0,
    eval_reduce(max, 0, [q_l0_0-0, b-1, q_d-2, q_r-0], q, Max),
    Max =:= 2.

test(min_max_input_named_like_old_scratch_wire) :-
    Decls = decls([], [state_wire(fail, grid(0, 1)),
                       state_wire(incomplete, grid(0, 1)),
                       state_wire(out, grid(0, 2)),
                       state_wire(out_d, grid(0, 2)),
                       state_wire(out_r, grid(0, 2))]),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, out_d, 2, S1),
    cir_set_wire(S1, out_r, 1, S2),
    cir_lower_min2(out, out_d, out_r, Ops),
    cir_eval(Decls, Ops, S2, S),
    cir_get_wire(S, out, 1).

test(reserved_prefix_rejected,
     error(domain_error(wire_name_without_reserved_prefix_cirq_, cirq_7), _)) :-
    cir_lower_reduce(min, 2, [a, cirq_7], q, _).

test(reserved_prefix_rejected_for_outputs,
     error(domain_error(wire_name_without_reserved_prefix_cirq_, cirq_out), _)) :-
    cir_lower_reduce(min, 2, [a, b], cirq_out, _).

test(reserved_prefix_rejected_k3_output,
     error(domain_error(wire_name_without_reserved_prefix_cirq_, cirq_q), _)) :-
    cir_lower_k3_quant(forall, p, 2, cirq_q, _).

test(reserved_prefix_rejected_belnap_output,
     error(domain_error(wire_name_without_reserved_prefix_cirq_, cirq_a), _)) :-
    cir_lower_belnap_quant(exists, p, 2, f, cirq_a, _).

test(reserved_prefix_rejected_max2_output,
     error(domain_error(wire_name_without_reserved_prefix_cirq_, cirq_m), _)) :-
    cir_lower_max2(cirq_m, a, b, _).

% dot, after #4516: the same wire for both Belnap channels lost (1,0).
test(belnap_outputs_must_differ,
     error(domain_error(distinct_belnap_output_wires, q-q), _)) :-
    cir_lower_belnap_quant(forall, p, 1, q, q, _).

% A malformed body is rejected even on an empty domain, where no member
% would reach it.
test(malformed_body_empty_domain_k3, error(type_error(atom, and(p)), _)) :-
    cir_lower_k3_quant(forall, and(p), 0, q, _).

test(malformed_body_empty_domain_belnap,
     error(type_error(atom, foo(p, q)), _)) :-
    cir_lower_belnap_quant(exists, foo(p, q), 0, f, a, _).

test(malformed_body_nonempty, error(type_error(atom, 'P'-1), _)) :-
    cir_lower_k3_quant(forall, 'P'-1, 3, q, _).

% dot, on #4519: a variable body used to recurse without end, and so did
% a cyclic one.
test(variable_body_empty_domain, error(instantiation_error, _)) :-
    cir_lower_k3_quant(forall, _, 0, q, _).

test(variable_body_nonempty, error(instantiation_error, _)) :-
    cir_lower_belnap_quant(exists, and(p, _), 2, f, a, _).

test(variable_body_runner, error(instantiation_error, _)) :-
    cir_run_k3_quant(forall, or(_, p), [[p-true]], _).

test(cyclic_body_empty_domain,
     error(domain_error(acyclic_quantifier_body, cyclic), _)) :-
    B = not(B),
    cir_lower_k3_quant(forall, B, 0, q, _).

test(cyclic_body_nonempty,
     error(domain_error(acyclic_quantifier_body, cyclic), _)) :-
    B = and(p, B),
    cir_lower_belnap_quant(forall, B, 2, f, a, _).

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

% ---------------------------------------------------------------------
% Counting quantifiers: at_least(K), at_most(K), exactly(K), most
% ---------------------------------------------------------------------

% Every counting quantifier worth trying on D members: K from 0 to D + 1
% (K = D + 1 can never be reached) and most.
count_quant(D, Q) :-
    D1 is D + 1,
    (   member(F, [at_least, at_most, exactly]),
        between(0, D1, K),
        Q =.. [F, K]
    ;   Q = most
    ).

count_bodies([p, not(p), and(p, q), implies(p, q)]).

test(counting_matches_reference_k3_inputs) :-
    k3_values(Vals),
    count_bodies(Bodies),
    forall(( member(Body, Bodies),
             quant_body_atoms(Body, Atoms),
             between(0, 3, N),
             count_quant(N, Q),
             rows(N, Atoms, Vals, Rows) ),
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

test(counting_single_atom_k3_up_to_six_members) :-
    k3_values(Vals),
    forall(( between(4, 6, N),
             count_quant(N, Q),
             rows(N, [p], Vals, Rows) ),
           ( k3_ref_quant(Q, p, Rows, Ref),
             cir_run_k3_quant(Q, p, Rows, Ref) )).

test(counting_belnap_with_conflicts) :-
    belnap_values(Vals),
    forall(( member(Body, [p, not(p), and(p, q)]),
             quant_body_atoms(Body, Atoms),
             between(0, 2, N),
             count_quant(N, Q),
             rows(N, Atoms, Vals, Rows) ),
           ( belnap_ref_quant(Q, Body, Rows, Ref),
             cir_run_belnap_quant(Q, Body, Rows, Ref) )).

% at_least(D) is forall and at_least(1) is exists, in both encodings and
% with conflicts, on the circuits and on the reference folds.
test(counting_agrees_with_forall_and_exists) :-
    belnap_values(BV),
    k3_values(KV),
    forall(( between(0, 3, N),
             member(Enc-Vals, [k3-KV, belnap-BV]),
             rows(N, [p], Vals, Rows),
             member(Q-C, [forall-at_least(N), exists-at_least(1)]) ),
           ( run(Enc, Q, p, Rows, A),
             run(Enc, C, p, Rows, B),
             ref(Enc, C, p, Rows, R),
             (   A == B, B == R
             ->  true
             ;   format(user_error, "~w ~w vs ~w on ~w: ~w ~w ~w~n",
                        [Enc, Q, C, Rows, A, B, R]),
                 fail
             ) )).

run(k3, Q, B, Rows, T) :- cir_run_k3_quant(Q, B, Rows, T).
run(belnap, Q, B, Rows, T) :- cir_run_belnap_quant(Q, B, Rows, T).
ref(k3, Q, B, Rows, T) :- k3_ref_quant(Q, B, Rows, T).
ref(belnap, Q, B, Rows, T) :- belnap_ref_quant(Q, B, Rows, T).

% The K3 reference agrees with a supervaluation: settle each unknown
% member both ways; true if the count statement holds every way, false if
% it holds no way, unknown otherwise. (Over member values, so the body is
% a single atom: a supervaluation over atoms would also decide p or not p.)
test(counting_k3_reference_is_supervaluation) :-
    k3_values(Vals),
    forall(( between(0, 5, N),
             count_quant(N, Q),
             rows(N, [p], Vals, Rows) ),
           ( supervaluate(Q, Rows, Sup),
             k3_ref_quant(Q, p, Rows, Ref),
             (   Sup == Ref
             ->  true
             ;   format(user_error, "~w on ~w: supervaluation ~w, reference ~w~n",
                        [Q, Rows, Sup, Ref]),
                 fail
             ) )).

supervaluate(Q, Rows, Truth) :-
    findall(Holds,
            ( maplist(settle, Rows, Bits),
              sum_list(Bits, C),
              length(Rows, D),
              holds(Q, D, C, Holds) ),
            Outcomes),
    sort(Outcomes, Set),
    (   Set == [yes] -> Truth = true
    ;   Set == [no]  -> Truth = false
    ;   Truth = unknown
    ).

settle([p-true], 1).
settle([p-false], 0).
settle([p-unknown], B) :- member(B, [0, 1]).

holds(at_least(K), _, C, H) :- ( C >= K -> H = yes ; H = no ).
holds(at_most(K), _, C, H) :- ( C =< K -> H = yes ; H = no ).
holds(exactly(K), _, C, H) :- ( C =:= K -> H = yes ; H = no ).
holds(most, D, C, H) :- ( 2 * C > D -> H = yes ; H = no ).

% Shape: K3 adds one relu per member and two booleans; Belnap adds only
% the two booleans (one per channel) and no relu beyond the body. (On
% fewer than 2 members at_least(2) is decided at compile time.)
test(counting_shape) :-
    forall(between(2, 9, N),
           ( cir_lower_k3_quant(at_least(2), p, N, q, K3Ops),
             include([O]>>(O = reglu(_, _, _)), K3Ops, KR), length(KR, N),
             include([O]>>(O = boolean(_, _)), K3Ops, KB), length(KB, 2),
             cir_lower_belnap_quant(most, p, N, f, a, BOps),
             include([O]>>(O = reglu(_, _, _)), BOps, []),
             include([O]>>(O = boolean(_, _)), BOps, BB), length(BB, 2) )).

% The counts are add trees of two-term affines (the whole-circuit JAX
% scan takes at most two terms), as deep as the min/max trees.
test(counting_affines_have_two_terms) :-
    forall(( member(N, [0, 1, 2, 3, 8, 17, 128]),
             member(Q, [at_least(1), most, exactly(2)]),
             ( cir_lower_k3_quant(Q, implies(p, q), N, q, Ops)
             ; cir_lower_belnap_quant(Q, implies(p, q), N, f, a, Ops) ) ),
           forall(member(affine(_, _, Ts), Ops),
                  ( length(Ts, L), L =< 2 ))).

test(sum_tree) :-
    eval_reduce(sum, 0, [a-1, b-0, c-1, d-0, e-0], q, S),
    S =:= 2,
    eval_reduce(sum, 0, [], q, Z),
    Z =:= 0.

% dot, on #4530: a K beyond the domain is decided at compile time, so
% no comparison literal leaves the exact FP32 grid (2^24 + 1 is not on it).
test(counting_large_k) :-
    Big = 16777217,
    forall(member(Enc-Rows, [k3-[[p-true]], belnap-[[p-true]], belnap-[[p-both]]]),
           ( run(Enc, at_least(Big), p, Rows, false),
             run(Enc, exactly(Big), p, Rows, false),
             run(Enc, at_most(Big), p, Rows, true),
             ref(Enc, at_least(Big), p, Rows, false),
             ref(Enc, at_most(Big), p, Rows, true) )),
    cir_lower_k3_quant(at_least(Big), p, 1, q, [affine(q, 0, [])]),
    cir_lower_belnap_quant(at_most(Big), p, 1, f, a,
                           [affine(f, 1, []), affine(a, 0, [])]).

% The K3 sum of codes reaches 2D, a Belnap channel sum D: both must stay
% on the exact grid, checked before any member is lowered.
test(counting_k3_domain_limit,
     error(domain_error(exact_count_domain_size(k3), 8388609), _)) :-
    cir_lower_k3_quant(at_least(1), p, 8388609, q, _).

test(counting_belnap_domain_limit,
     error(domain_error(exact_count_domain_size(belnap), 16777217), _)) :-
    cir_lower_belnap_quant(most, p, 16777217, f, a, _).

test(counting_quant_negative_k, error(type_error(nonneg, -1), _)) :-
    cir_lower_k3_quant(at_least(-1), p, 2, q, _).

test(counting_quant_non_integer_k, error(type_error(nonneg, two), _)) :-
    cir_lower_belnap_quant(exactly(two), p, 2, f, a, _).

test(counting_quant_unknown, error(domain_error(circuit_quantifier, few), _)) :-
    cir_lower_k3_quant(few, p, 2, q, _).

test(counting_quant_variable, error(instantiation_error, _)) :-
    cir_lower_belnap_quant(_, p, 2, f, a, _).

test(counting_quant_reference_validates, error(domain_error(circuit_quantifier, at_least(1, 2)), _)) :-
    k3_ref_quant(at_least(1, 2), p, [], _).

% "At least two of the three birds fly": two are known to.
test(fixture_at_least_two, Got == true) :-
    cir_run_k3_quant(at_least(2), flies,
                     [[flies-true], [flies-unknown], [flies-true]], Got).

% One known flier and one open member: two is reachable but not proven.
test(fixture_at_least_two_open, Got == unknown) :-
    cir_run_k3_quant(at_least(2), flies,
                     [[flies-true], [flies-unknown], [flies-false]], Got).

% Two known fliers already break "at most one", whatever the third does.
test(fixture_at_most_one_broken, Got == false) :-
    cir_run_k3_quant(at_most(1), flies,
                     [[flies-true], [flies-true], [flies-unknown]], Got).

% Most of four: two known, one open, one known not. Three are needed and
% three are still possible.
test(fixture_most_open, Got == unknown) :-
    cir_run_k3_quant(most, flies,
                     [[flies-true], [flies-true], [flies-unknown], [flies-false]],
                     Got).

test(fixture_most_settled, Got == true) :-
    cir_run_k3_quant(most, flies,
                     [[flies-true], [flies-true], [flies-true], [flies-unknown]],
                     Got).

% Half is not most.
test(fixture_most_half, Got == false) :-
    cir_run_k3_quant(most, flies,
                     [[flies-true], [flies-true], [flies-false], [flies-false]],
                     Got).

% Empty domain: nothing to count. exactly(0) holds, most does not.
test(fixture_counting_empty_domain) :-
    cir_run_k3_quant(exactly(0), p, [], true),
    cir_run_k3_quant(most, p, [], false),
    cir_run_belnap_quant(at_least(0), p, [], true),
    cir_run_belnap_quant(at_most(0), p, [], true),
    cir_run_belnap_quant(at_least(1), p, [], false).

% A conflicting member counts on both sides.
test(fixture_counting_conflict, Got == both) :-
    cir_run_belnap_quant(exactly(1), p, [[p-both], [p-false]], Got).

:- end_tests(wam_circuit_quantifiers).

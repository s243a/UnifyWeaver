% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Witness-group continuation for JavaScript WAM bagof/3 and setof/3.
% A caller that rejects the first group must resume the next group.
% Checks use ==/2, \==/2, var/1 and unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_witness_group_next.pl

:- module(test_wam_javascript_witness_group_next,
          [test_wam_javascript_witness_group_next/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_explain_lower/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).
:- ensure_loaded('wam_conformance_fixtures.pl').

:- dynamic modes_ready/0.
:- dynamic user:wgc_link/2.
:- dynamic user:wgc_mark/2.
:- dynamic user:wgc_row/3.
:- dynamic user:wgc_src/3.
:- dynamic user:wgc_pair/3.
:- dynamic user:wgc_free/2.
:- dynamic user:wgc_extra/3.
:- dynamic user:wgc_p/1.
:- dynamic user:wgc_q/2.
:- dynamic user:wgc_n/2.
:- dynamic user:wgc_tag/1.
:- dynamic user:wgc_bag/2.
:- dynamic user:wgc_set/2.
:- dynamic user:wgc_pair_bag/2.
:- dynamic user:wgc_pair_set/2.
:- dynamic user:wgc_locals_bag/2.
:- dynamic user:wgc_locals_set/2.
:- dynamic user:wgc_hat/2.
:- dynamic user:wgc_after_bag/3.
:- dynamic user:wgc_after_set/3.
:- dynamic user:wgc_nest_bag/2.
:- dynamic user:wgc_nest_set/2.
:- dynamic user:wgc_nestw_bag/2.
:- dynamic user:wgc_nestw_set/2.
:- dynamic user:wgc_print_bag/0.
:- dynamic user:wgc_print_set/0.
:- dynamic user:wgc_print_after_bag/0.
:- dynamic user:wgc_print_after_set/0.
:- dynamic user:wgc_print_findall_bag/0.
:- dynamic user:wgc_print_findall_set/0.
:- dynamic user:wgc_print_nest_bag/0.
:- dynamic user:wgc_print_nest_set/0.
:- dynamic user:wgc_print_nestw_bag/0.
:- dynamic user:wgc_print_nestw_set/0.
:- dynamic user:wgc_k2_bag/0.
:- dynamic user:wgc_k3_bag/0.
:- dynamic user:wgc_k2_set/0.
:- dynamic user:wgc_k3_set/0.
:- dynamic user:wgc_after_bag_k2/0.
:- dynamic user:wgc_after_set_k2/0.
:- dynamic user:wgc_share_bag/0.
:- dynamic user:wgc_share_set/0.
:- dynamic user:wgc_locals_bag_k2/0.
:- dynamic user:wgc_locals_set_k2/0.
:- dynamic user:wgc_roll_bag/0.
:- dynamic user:wgc_roll_set/0.
:- dynamic user:wgc_force_bag/0.
:- dynamic user:wgc_force_set/0.
:- dynamic user:wgc_exhaust_bag/0.
:- dynamic user:wgc_exhaust_set/0.
:- dynamic user:wgc_hat_ok/0.
:- dynamic user:wgc_dup_bag/0.
:- dynamic user:wgc_dup_set/0.
:- dynamic user:wgc_once_bag/0.
:- dynamic user:wgc_once_set/0.
:- dynamic user:wgc_forall_bag/0.
:- dynamic user:wgc_forall_set/0.
:- dynamic user:wgc_forall_only_k1_bag/0.
:- dynamic user:wgc_forall_only_k1_set/0.
:- dynamic user:wgc_reject_all_bag/0.
:- dynamic user:wgc_reject_all_set/0.
:- dynamic user:wgc_nested_set/2.
:- dynamic user:wgc_print_nested_set/0.
:- dynamic user:wgc_findall_bag/0.
:- dynamic user:wgc_findall_set/0.
:- dynamic user:wgc_agg_bag/0.
:- dynamic user:wgc_agg_set/0.
:- dynamic user:wgc_nest_bag_groups/0.
:- dynamic user:wgc_nest_set_groups/0.
:- dynamic user:wgc_once_link/0.
:- dynamic user:wgc_g0/0.
:- dynamic user:wgc_wrap0/0.
:- dynamic user:wgc_g0_set/0.
:- dynamic user:wgc_wrap0_set/0.
:- dynamic user:wgc_mid0/0.
:- dynamic user:wgc_chain0/0.
:- dynamic user:wgc_mid0_set/0.
:- dynamic user:wgc_chain0_set/0.
:- dynamic user:wgc_once_g0/0.
:- dynamic user:wgc_once_g0_set/0.
:- dynamic user:wgc_forall_g0/0.
:- dynamic user:wgc_forall_g0_set/0.
:- dynamic user:wgc_forall_wrap0/0.
:- dynamic user:wgc_forall_wrap0_set/0.
:- dynamic user:wgc_unrel0/0.
:- dynamic user:wgc_unrel0_wrap/0.
:- dynamic user:wgc_once_call_k3_bag/0.
:- dynamic user:wgc_once_call_k3_set/0.
:- dynamic user:wgc_forall_call_bag/0.
:- dynamic user:wgc_forall_call_set/0.
:- dynamic user:wgc_forall_call_only_k1_bag/0.
:- dynamic user:wgc_forall_call_only_k1_set/0.
:- dynamic user:wgc_ite_call_k3_bag/0.
:- dynamic user:wgc_ite_call_k3_set/0.
:- dynamic user:wgc_print_wrap0/0.
:- dynamic user:wgc_print_wrap0_set/0.
:- dynamic user:wgc_print_chain0/0.
:- dynamic user:wgc_print_retry0/0.
:- dynamic user:wgc_print_retry0_set/0.
:- dynamic user:wgc_print_exhaust_fail_bag/0.
:- dynamic user:wgc_print_exhaust_fail_set/0.
:- dynamic user:wgc_print_forall_pos_bag/0.
:- dynamic user:wgc_print_forall_pos_set/0.
:- dynamic user:wgc_print_forall_pos0/0.
:- dynamic user:wgc_print_forall_pos0_set/0.

% k2 is stored out of order so setof sorting is visible. bagof keeps
% encounter order and the duplicate a/1 and e/5 rows. setof drops them.
user:wgc_link(X, X).
user:wgc_mark(K, K).
user:wgc_row(k1, a, 1).
user:wgc_row(k1, a, 1).
user:wgc_row(k1, b, 2).
user:wgc_row(k2, d, 4).
user:wgc_row(k2, c, 3).
user:wgc_row(k3, e, 5).
user:wgc_row(k3, e, 5).
user:wgc_row(k3, f, 6).
user:wgc_src(K, X, N) :-
    user:wgc_row(K, X0, N),
    user:wgc_link(X0, X).
user:wgc_pair(k1, X, X).
user:wgc_pair(k2, Y, Y).
user:wgc_pair(k3, Z, Z).
user:wgc_free(k1, _).
user:wgc_free(k1, _).
user:wgc_free(k2, _).
user:wgc_free(k2, _).
user:wgc_free(k3, _).
user:wgc_extra(k1, a, extra_a).
user:wgc_extra(k1, a, extra_a2).
user:wgc_extra(k1, b, extra_b).
user:wgc_extra(k2, d, extra_d).
user:wgc_extra(k2, c, extra_c).
user:wgc_extra(k3, e, extra_e).
user:wgc_extra(k3, e, extra_e2).
user:wgc_extra(k3, f, extra_f).
user:wgc_p(a).
user:wgc_p(b).
user:wgc_p(c).
user:wgc_q(a, 2).
user:wgc_q(b, 1).
user:wgc_q(c, 2).
user:wgc_n(a, 7).
user:wgc_n(a, 8).
user:wgc_n(b, 7).
user:wgc_n(c, 8).
user:wgc_n(c, 9).

user:wgc_bag(K, L) :-
    bagof(row(X, N), user:wgc_src(K, X, N), L).
user:wgc_set(K, L) :-
    setof(row(X, N), user:wgc_src(K, X, N), L).
user:wgc_pair_bag(K, L) :-
    bagof(A-B, user:wgc_pair(K, A, B), L).
user:wgc_pair_set(K, L) :-
    setof(A-B, user:wgc_pair(K, A, B), L).
user:wgc_locals_bag(K, L) :-
    bagof(X, user:wgc_free(K, X), L).
user:wgc_locals_set(K, L) :-
    setof(X, user:wgc_free(K, X), L).
user:wgc_hat(K, L) :-
    bagof(X, Extra^(user:wgc_extra(K, X, Extra)), L).
user:wgc_after_bag(K, L, Mark) :-
    user:wgc_bag(K, L),
    user:wgc_mark(K, Mark).
user:wgc_after_set(K, L, Mark) :-
    user:wgc_set(K, L),
    user:wgc_mark(K, Mark).
user:wgc_nest_bag(K, L) :-
    bagof(X, ( user:wgc_p(X), findall(Y, user:wgc_q(X, Y), K) ), L).
user:wgc_nest_set(K, L) :-
    setof(X, ( user:wgc_p(X), findall(Y, user:wgc_q(X, Y), K) ), L).
user:wgc_tag(t1).
user:wgc_tag(t2).
user:wgc_nested_set(K, L) :-
    setof(X, ( user:wgc_p(X), setof(Y, user:wgc_q(X, Y), K) ), L).
user:wgc_nestw_bag(W, Groups) :-
    bagof(K-L, K^( user:wgc_tag(W), bagof(row(X, N), user:wgc_src(K, X, N), L) ), Groups).
user:wgc_nestw_set(W, Groups) :-
    setof(K-L, K^( user:wgc_tag(W), setof(row(X, N), user:wgc_src(K, X, N), L) ), Groups).

user:wgc_print_bag :-
    user:wgc_bag(K, L), write(bag(K, L)), nl, fail.
user:wgc_print_bag.
user:wgc_print_set :-
    user:wgc_set(K, L), write(set(K, L)), nl, fail.
user:wgc_print_set.
user:wgc_print_after_bag :-
    user:wgc_after_bag(K, L, Mark), write(after_bag(K, Mark, L)), nl, fail.
user:wgc_print_after_bag.
user:wgc_print_after_set :-
    user:wgc_after_set(K, L, Mark), write(after_set(K, Mark, L)), nl, fail.
user:wgc_print_after_set.
user:wgc_print_findall_bag :-
    findall(K-L, user:wgc_bag(K, L), Groups),
    write(Groups), nl.
user:wgc_print_findall_set :-
    findall(K-L, user:wgc_set(K, L), Groups),
    write(Groups), nl.
user:wgc_print_nest_bag :-
    user:wgc_nest_bag(K, L), write(nest_bag(K, L)), nl, fail.
user:wgc_print_nest_bag.
user:wgc_print_nest_set :-
    user:wgc_nest_set(K, L), write(nest_set(K, L)), nl, fail.
user:wgc_print_nest_set.
user:wgc_print_nestw_bag :-
    user:wgc_nestw_bag(W, Groups), write(nestw_bag(W, Groups)), nl, fail.
user:wgc_print_nestw_bag.
user:wgc_print_nestw_set :-
    user:wgc_nestw_set(W, Groups), write(nestw_set(W, Groups)), nl, fail.
user:wgc_print_nestw_set.
user:wgc_print_nested_set :-
    user:wgc_nested_set(K, L), write(nested_set(K, L)), nl, fail.
user:wgc_print_nested_set.

% Straight-line later-group callers. Base lowers these and keeps only k1.
user:wgc_k2_bag :-
    user:wgc_bag(K, L),
    K == k2,
    L = [row(D, N1), row(C, N2)],
    D == d, N1 =:= 4, C == c, N2 =:= 3.
user:wgc_k3_bag :-
    user:wgc_bag(K, L),
    K == k3,
    L = [row(E1, N1), row(E2, N2), row(F, N3)],
    E1 == e, N1 =:= 5, E2 == e, N2 =:= 5, F == f, N3 =:= 6.
user:wgc_k2_set :-
    user:wgc_set(K, L),
    K == k2,
    L = [row(C, N1), row(D, N2)],
    C == c, N1 =:= 3, D == d, N2 =:= 4.
user:wgc_k3_set :-
    user:wgc_set(K, L),
    K == k3,
    L = [row(E, N1), row(F, N2)],
    E == e, N1 =:= 5, F == f, N2 =:= 6.
user:wgc_after_bag_k2 :-
    user:wgc_after_bag(K, L, Mark),
    K == k2,
    Mark == k2,
    L = [row(d, 4), row(c, 3)].
user:wgc_after_set_k2 :-
    user:wgc_after_set(K, L, Mark),
    K == k2,
    Mark == k2,
    L = [row(c, 3), row(d, 4)].
user:wgc_share_bag :-
    user:wgc_pair_bag(K, L),
    K == k2,
    L = [X-Y],
    var(X), var(Y),
    X == Y,
    X \== K,
    X = shared,
    Y == shared.
user:wgc_share_set :-
    user:wgc_pair_set(K, L),
    K == k2,
    L = [X-Y],
    var(X), var(Y),
    X == Y,
    X \== K,
    X = shared,
    Y == shared.
user:wgc_locals_bag_k2 :-
    user:wgc_locals_bag(K, L),
    K == k2,
    L = [X, Y],
    var(X), var(Y),
    X \== Y,
    X = left,
    Y \== left.
user:wgc_locals_set_k2 :-
    user:wgc_locals_set(K, L),
    K == k2,
    L = [X, Y],
    var(X), var(Y),
    X \== Y,
    X = left,
    Y \== left.
% Bind Mark in the rejected first group, then require the next group of
% the same generator and check Mark was undone.
user:wgc_roll_bag :-
    var(Mark),
    user:wgc_bag(K, L),
    (   K == k1
    ->  Mark = leaked,
        fail
    ;   K == k2,
        var(Mark),
        L = [row(D, N1), row(C, N2)],
        D == d, N1 =:= 4, C == c, N2 =:= 3
    ).
user:wgc_roll_set :-
    var(Mark),
    user:wgc_set(K, L),
    (   K == k1
    ->  Mark = leaked,
        fail
    ;   K == k2,
        var(Mark),
        L = [row(C, N1), row(D, N2)],
        C == c, N1 =:= 3, D == d, N2 =:= 4
    ).
user:wgc_force_bag :-
    var(K), var(L),
    \+ ( user:wgc_bag(K, L),
         K == k1,
         L = [row(a, 1), row(a, 1), row(b, 2)],
         fail
       ),
    var(K), var(L),
    user:wgc_bag(K, L),
    K == k1,
    L = [row(A1, N1), row(A2, N2), row(B, N3)],
    A1 == a, N1 =:= 1, A2 == a, N2 =:= 1, B == b, N3 =:= 2.
user:wgc_force_set :-
    var(K), var(L),
    \+ ( user:wgc_set(K, L),
         K == k1,
         L = [row(a, 1), row(b, 2)],
         fail
       ),
    var(K), var(L),
    user:wgc_set(K, L),
    K == k1,
    L = [row(A, N1), row(B, N2)],
    A == a, N1 =:= 1, B == b, N2 =:= 2.
% Direct caller that rejects every produced group. SWI fails after the
% third group. A first-solution caller also fails, so this boolean is
% not exhaustion evidence. The fail-driven tag printers are.
user:wgc_reject_all_bag :-
    user:wgc_bag(K, _),
    K == none.
user:wgc_reject_all_set :-
    user:wgc_set(K, _),
    K == none.
user:wgc_exhaust_bag :-
    \+ user:wgc_reject_all_bag,
    user:wgc_bag(K, L),
    K == k3,
    L = [row(e, 5), row(e, 5), row(f, 6)].
user:wgc_exhaust_set :-
    \+ user:wgc_reject_all_set,
    user:wgc_set(K, L),
    K == k3,
    L = [row(e, 5), row(f, 6)].
user:wgc_hat_ok :-
    findall(K-L, user:wgc_hat(K, L), Groups),
    Groups = [k1-L1, k2-L2, k3-L3],
    L1 = [a, a, b],
    L2 = [d, c],
    L3 = [e, e, f].
user:wgc_dup_bag :-
    user:wgc_bag(K, L),
    K == k1,
    L = [row(A1, N1), row(A2, N2), row(B, N3)],
    A1 == a, N1 =:= 1, A2 == a, N2 =:= 1, B == b, N3 =:= 2.
user:wgc_dup_set :-
    user:wgc_set(K, L),
    K == k1,
    L = [row(A, N1), row(B, N2)],
    A == a, N1 =:= 1, B == b, N2 =:= 2.
user:wgc_once_bag :-
    once(( user:wgc_bag(K, L),
           K == k3,
           L = [row(e, 5), row(e, 5), row(f, 6)]
         )).
user:wgc_once_set :-
    once(( user:wgc_set(K, L),
           K == k3,
           L = [row(e, 5), row(f, 6)]
         )).
user:wgc_forall_bag :-
    \+ user:wgc_forall_only_k1_bag.
user:wgc_forall_only_k1_bag :-
    forall(user:wgc_bag(K, _), K == k1).
user:wgc_forall_set :-
    \+ user:wgc_forall_only_k1_set.
user:wgc_forall_only_k1_set :-
    forall(user:wgc_set(K, _), K == k1).
user:wgc_findall_bag :-
    findall(K-L, user:wgc_bag(K, L), Groups),
    Groups = [k1-[row(a, 1), row(a, 1), row(b, 2)],
              k2-[row(d, 4), row(c, 3)],
              k3-[row(e, 5), row(e, 5), row(f, 6)]].
user:wgc_findall_set :-
    findall(K-L, user:wgc_set(K, L), Groups),
    Groups = [k1-[row(a, 1), row(b, 2)],
              k2-[row(c, 3), row(d, 4)],
              k3-[row(e, 5), row(f, 6)]].
user:wgc_agg_bag :-
    aggregate_all(count, user:wgc_bag(_, _), N),
    N =:= 3.
user:wgc_agg_set :-
    aggregate_all(count, user:wgc_set(_, _), N),
    N =:= 3.
user:wgc_nest_bag_groups :-
    findall(K-L, user:wgc_nest_bag(K, L), Groups),
    Groups = [[1]-[b], [2]-[a, c]].
user:wgc_nest_set_groups :-
    findall(K-L, user:wgc_nest_set(K, L), Groups),
    Groups = [[1]-[b], [2]-[a, c]].
user:wgc_nested_set_groups :-
    findall(K-L, user:wgc_nested_set(K, L), Groups),
    Groups = [[1]-[b], [2]-[a, c]].
user:wgc_nestw_bag_groups :-
    findall(W-Groups, user:wgc_nestw_bag(W, Groups), Outer),
    Outer = [t1-BagGroups, t2-BagGroups],
    BagGroups = [k1-[row(a, 1), row(a, 1), row(b, 2)],
                 k2-[row(d, 4), row(c, 3)],
                 k3-[row(e, 5), row(e, 5), row(f, 6)]].
user:wgc_nestw_set_groups :-
    findall(W-Groups, user:wgc_nestw_set(W, Groups), Outer),
    Outer = [t1-SetGroups, t2-SetGroups],
    SetGroups = [k1-[row(a, 1), row(b, 2)],
                 k2-[row(c, 3), row(d, 4)],
                 k3-[row(e, 5), row(f, 6)]].
user:wgc_once_link :-
    once(( user:wgc_link(ok, X), X == ok )).

% Arity-0 callers. wrap0 and the transitive chain must retry every group.
user:wgc_g0 :-
    user:wgc_bag(K, L),
    nonvar(K),
    nonvar(L).
user:wgc_wrap0 :-
    user:wgc_g0.
user:wgc_g0_set :-
    user:wgc_set(K, L),
    nonvar(K),
    nonvar(L).
user:wgc_wrap0_set :-
    user:wgc_g0_set.
user:wgc_mid0 :-
    user:wgc_g0.
user:wgc_chain0 :-
    user:wgc_mid0.
user:wgc_mid0_set :-
    user:wgc_g0_set.
user:wgc_chain0_set :-
    user:wgc_mid0_set.
user:wgc_once_g0 :-
    once(( user:wgc_wrap0, fail ; user:wgc_link(tail, T), T == tail )).
user:wgc_once_g0_set :-
    once(( user:wgc_wrap0_set, fail ; user:wgc_link(tail, T), T == tail )).
user:wgc_forall_wrap0 :-
    forall(user:wgc_wrap0, true).
user:wgc_forall_wrap0_set :-
    forall(user:wgc_wrap0_set, true).
user:wgc_forall_g0 :-
    \+ user:wgc_forall_only_k1_bag.
user:wgc_forall_g0_set :-
    \+ user:wgc_forall_only_k1_set.
% Unrelated arity-0 nondeterminism. The wrapper keeps its previous
% lowering decision.
user:wgc_unrel0 :-
    member(X, [a, b]),
    X == a.
user:wgc_unrel0_wrap :-
    user:wgc_unrel0.
user:wgc_once_call_k3_bag :-
    once(call(( user:wgc_bag(K, L),
                K == k3,
                L = [row(e, 5), row(e, 5), row(f, 6)]
              ))).
user:wgc_once_call_k3_set :-
    once(call(( user:wgc_set(K, L),
                K == k3,
                L = [row(e, 5), row(f, 6)]
              ))).
user:wgc_forall_call_bag :-
    \+ user:wgc_forall_call_only_k1_bag.
user:wgc_forall_call_only_k1_bag :-
    forall(call(user:wgc_bag(K, _)), K == k1).
user:wgc_forall_call_set :-
    \+ user:wgc_forall_call_only_k1_set.
user:wgc_forall_call_only_k1_set :-
    forall(call(user:wgc_set(K, _)), K == k1).
user:wgc_ite_call_k3_bag :-
    (   call(( user:wgc_bag(K, L), K == k3 ))
    ->  L = [row(e, 5), row(e, 5), row(f, 6)]
    ;   fail
    ).
user:wgc_ite_call_k3_set :-
    (   call(( user:wgc_set(K, L), K == k3 ))
    ->  L = [row(e, 5), row(f, 6)]
    ;   fail
    ).
user:wgc_print_wrap0 :-
    findall(X, ( user:wgc_wrap0, X = ok ), L),
    write(L), nl.
user:wgc_print_wrap0_set :-
    findall(X, ( user:wgc_wrap0_set, X = ok ), L),
    write(L), nl.
user:wgc_print_chain0 :-
    findall(X, ( user:wgc_chain0, X = ok ), L),
    write(L), nl.
% Direct retry outside findall. Each success of the arity-0 wrapper
% prints one tag. A first-solution wrapper prints once.
user:wgc_print_retry0 :-
    user:wgc_wrap0,
    write(ok), nl,
    fail.
user:wgc_print_retry0.
user:wgc_print_retry0_set :-
    user:wgc_wrap0_set,
    write(ok), nl,
    fail.
user:wgc_print_retry0_set.
% Exhaustion is the printed tags plus the final failure. Redo can
% reuse one callee invocation, so call counts are not the evidence.
user:wgc_print_exhaust_fail_bag :-
    user:wgc_bag(K, _),
    write(tag(K)), nl,
    fail.
user:wgc_print_exhaust_fail_set :-
    user:wgc_set(K, _),
    write(tag(K)), nl,
    fail.
user:wgc_print_forall_pos_bag :-
    forall(user:wgc_bag(K, _), ( write(tag(K)), nl )).
user:wgc_print_forall_pos_set :-
    forall(user:wgc_set(K, _), ( write(tag(K)), nl )).
user:wgc_print_forall_pos0 :-
    forall(user:wgc_wrap0, ( write(ok), nl )).
user:wgc_print_forall_pos0_set :-
    forall(user:wgc_wrap0_set, ( write(ok), nl )).

witness_group_preds([
    user:bgs_w/2, user:bgs_q/2, user:bgs_bag/3, user:bgs_set/3,
    user:bgs_all/2, user:bgs_ok/1,
    user:bgr_p/1, user:bgr_q/2, user:bgr_n/2, user:bgr_find/2, user:bgr_set/2,
    user:bgr_count/2, user:bgr_own/1, user:bgr_nested/2, user:bgr_hat/1,
    user:bgr_ok/1,
    user:wgc_link/2, user:wgc_mark/2, user:wgc_row/3, user:wgc_src/3,
    user:wgc_pair/3, user:wgc_free/2, user:wgc_extra/3, user:wgc_p/1,
    user:wgc_q/2, user:wgc_n/2, user:wgc_bag/2, user:wgc_set/2,
    user:wgc_pair_bag/2, user:wgc_pair_set/2, user:wgc_locals_bag/2,
    user:wgc_locals_set/2, user:wgc_hat/2, user:wgc_after_bag/3,
    user:wgc_after_set/3,     user:wgc_nest_bag/2, user:wgc_nest_set/2, user:wgc_nested_set/2,
    user:wgc_tag/1, user:wgc_nestw_bag/2, user:wgc_nestw_set/2,
    user:wgc_print_bag/0, user:wgc_print_set/0, user:wgc_print_after_bag/0,
    user:wgc_print_after_set/0, user:wgc_print_findall_bag/0,
    user:wgc_print_findall_set/0, user:wgc_print_nest_bag/0,
    user:wgc_print_nest_set/0,     user:wgc_print_nestw_bag/0,
    user:wgc_print_nestw_set/0, user:wgc_print_nested_set/0,
    user:wgc_k2_bag/0, user:wgc_k3_bag/0, user:wgc_k2_set/0, user:wgc_k3_set/0,
    user:wgc_after_bag_k2/0, user:wgc_after_set_k2/0, user:wgc_share_bag/0,
    user:wgc_share_set/0, user:wgc_locals_bag_k2/0, user:wgc_locals_set_k2/0,
    user:wgc_roll_bag/0, user:wgc_roll_set/0, user:wgc_force_bag/0,
    user:wgc_force_set/0, user:wgc_exhaust_bag/0, user:wgc_exhaust_set/0,
    user:wgc_reject_all_bag/0, user:wgc_reject_all_set/0,
    user:wgc_hat_ok/0, user:wgc_dup_bag/0, user:wgc_dup_set/0,
    user:wgc_once_bag/0, user:wgc_once_set/0, user:wgc_forall_bag/0,
    user:wgc_forall_set/0, user:wgc_forall_only_k1_bag/0,
    user:wgc_forall_only_k1_set/0, user:wgc_findall_bag/0,
    user:wgc_findall_set/0, user:wgc_agg_bag/0, user:wgc_agg_set/0,
    user:wgc_nest_bag_groups/0, user:wgc_nest_set_groups/0,
    user:wgc_nested_set_groups/0, user:wgc_nestw_bag_groups/0,
    user:wgc_nestw_set_groups/0, user:wgc_once_link/0,
    user:wgc_g0/0, user:wgc_wrap0/0, user:wgc_g0_set/0, user:wgc_wrap0_set/0,
    user:wgc_mid0/0, user:wgc_chain0/0, user:wgc_mid0_set/0, user:wgc_chain0_set/0,
    user:wgc_once_g0/0, user:wgc_once_g0_set/0, user:wgc_forall_g0/0,
    user:wgc_forall_g0_set/0, user:wgc_forall_wrap0/0, user:wgc_forall_wrap0_set/0,
    user:wgc_unrel0/0, user:wgc_unrel0_wrap/0,
    user:wgc_once_call_k3_bag/0, user:wgc_once_call_k3_set/0,
    user:wgc_forall_call_bag/0, user:wgc_forall_call_set/0,
    user:wgc_forall_call_only_k1_bag/0, user:wgc_forall_call_only_k1_set/0,
    user:wgc_ite_call_k3_bag/0, user:wgc_ite_call_k3_set/0,
    user:wgc_print_wrap0/0, user:wgc_print_wrap0_set/0, user:wgc_print_chain0/0,
    user:wgc_print_retry0/0, user:wgc_print_retry0_set/0,
    user:wgc_print_exhaust_fail_bag/0, user:wgc_print_exhaust_fail_set/0,
    user:wgc_print_forall_pos_bag/0, user:wgc_print_forall_pos_set/0,
    user:wgc_print_forall_pos0/0, user:wgc_print_forall_pos0_set/0
]).

sel_callee_preds([
    wgc_link/2, wgc_mark/2, wgc_row/3, wgc_src/3, wgc_pair/3, wgc_free/2,
    wgc_extra/3, wgc_p/1, wgc_q/2, wgc_n/2, wgc_tag/1, bgs_w/2, bgs_q/2, bgr_p/1,
    bgr_q/2, bgr_n/2
]).
sel_caller_preds([
    bgs_ok/1, bgr_ok/1,
    wgc_k2_bag/0, wgc_k3_bag/0, wgc_k2_set/0, wgc_k3_set/0,
    wgc_after_bag_k2/0, wgc_after_set_k2/0, wgc_share_bag/0, wgc_share_set/0,
    wgc_locals_bag_k2/0, wgc_locals_set_k2/0, wgc_roll_bag/0, wgc_roll_set/0,
    wgc_force_bag/0, wgc_force_set/0,     wgc_exhaust_bag/0, wgc_exhaust_set/0,
    wgc_reject_all_bag/0, wgc_reject_all_set/0,
    wgc_once_bag/0, wgc_once_set/0, wgc_forall_bag/0, wgc_forall_set/0,
    wgc_forall_only_k1_bag/0, wgc_forall_only_k1_set/0,
    wgc_findall_bag/0, wgc_findall_set/0, wgc_agg_bag/0, wgc_agg_set/0,
    wgc_once_link/0, wgc_wrap0/0, wgc_wrap0_set/0, wgc_chain0/0, wgc_chain0_set/0,
    wgc_once_g0/0, wgc_once_g0_set/0, wgc_forall_wrap0/0, wgc_forall_wrap0_set/0,
    wgc_unrel0_wrap/0, wgc_once_call_k3_bag/0, wgc_once_call_k3_set/0,
    wgc_forall_call_bag/0, wgc_forall_call_set/0,
    wgc_forall_call_only_k1_bag/0, wgc_forall_call_only_k1_set/0,
    wgc_ite_call_k3_bag/0, wgc_ite_call_k3_set/0,
    wgc_forall_only_k1_bag/0, wgc_forall_only_k1_set/0,
    wgc_print_retry0/0, wgc_print_retry0_set/0,
    wgc_print_exhaust_fail_bag/0, wgc_print_exhaust_fail_set/0,
    wgc_print_forall_pos_bag/0, wgc_print_forall_pos_set/0
]).

emit_modes([
    interpreter,
    functions,
    mixed,
    mixed(Callees),
    mixed(Callers)
]) :-
    sel_callee_preds(Callees),
    sel_caller_preds(Callers).

mode_dir(interpreter, 'output/js_wam_witness_group_interpreter').
mode_dir(functions, 'output/js_wam_witness_group_functions').
mode_dir(mixed, 'output/js_wam_witness_group_mixed').
mode_dir(mixed(Callees), 'output/js_wam_witness_group_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_witness_group_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    wgc_print_bag, wgc_print_set, wgc_print_after_bag, wgc_print_after_set,
    wgc_print_findall_bag, wgc_print_findall_set,     wgc_print_nest_bag,
    wgc_print_nest_set, wgc_print_nested_set, wgc_print_nestw_bag,
    wgc_print_nestw_set, wgc_print_wrap0, wgc_print_wrap0_set, wgc_print_chain0,
    wgc_print_retry0, wgc_print_retry0_set, wgc_print_forall_pos_bag,
    wgc_print_forall_pos_set, wgc_print_forall_pos0, wgc_print_forall_pos0_set
]).

fail_printers([
    wgc_print_exhaust_fail_bag, wgc_print_exhaust_fail_set
]).

bool_queries([
    wgc_k2_bag, wgc_k3_bag, wgc_k2_set, wgc_k3_set,
    wgc_after_bag_k2, wgc_after_set_k2, wgc_share_bag, wgc_share_set,
    wgc_locals_bag_k2, wgc_locals_set_k2, wgc_roll_bag, wgc_roll_set,
    wgc_force_bag, wgc_force_set, wgc_exhaust_bag, wgc_exhaust_set,
    wgc_hat_ok, wgc_dup_bag, wgc_dup_set, wgc_once_bag, wgc_once_set,
    wgc_forall_bag, wgc_forall_set, wgc_findall_bag, wgc_findall_set,
    wgc_agg_bag, wgc_agg_set, wgc_nest_bag_groups, wgc_nest_set_groups,
    wgc_nested_set_groups, wgc_nestw_bag_groups, wgc_nestw_set_groups,
    wgc_once_link, wgc_reject_all_bag, wgc_reject_all_set,
    wgc_wrap0, wgc_wrap0_set, wgc_chain0, wgc_chain0_set,
    wgc_once_g0, wgc_once_g0_set, wgc_forall_wrap0, wgc_forall_wrap0_set,
    wgc_forall_g0, wgc_forall_g0_set, wgc_unrel0_wrap,
    wgc_once_call_k3_bag, wgc_once_call_k3_set,
    wgc_forall_call_bag, wgc_forall_call_set,
    wgc_ite_call_k3_bag, wgc_ite_call_k3_set
]).

setup_witness_group_next :-
    (   modes_ready
    ->  true
    ;   emit_modes(Modes),
        forall(member(Mode, Modes),
               ( mode_dir(Mode, Dir),
                 compile_mode(Mode, Dir)
               )),
        assertz(modes_ready)
    ).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    witness_group_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Args, Exit, Stdout, Stderr) :-
    run_node_env(Dir, Args, [], Exit, Stdout, Stderr).

run_node_env(Dir, Args, Env, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    (   memberchk('PATH'=_ , Env)
    ->  Env1 = Env
    ;   Env1 = ['PATH'=Path|Env]
    ),
    process_create(path(node), ['generated_program.js'|Args],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(Env1)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)).

stdout_lines(Text, Lines) :-
    split_string(Text, "\n", "", Raw),
    drop_trailing_empty(Raw, Lines).

drop_trailing_empty(Lines, Lines) :-
    (   Lines == []
    ->  true
    ;   last(Lines, Last),
        Last \== ""
    ),
    !.
drop_trailing_empty(Lines0, Lines) :-
    append(Lines, [""], Lines0).

cli_stdout_records(Stdout, Records, Result) :-
    stdout_lines(Stdout, Lines),
    (   append(Body, ["true"], Lines)
    ->  strip_cli_reg_dumps(Body, Records),
        Result = true
    ;   append(Records, ["false"], Lines)
    ->  Result = false
    ;   fail
    ).

strip_cli_reg_dumps(Lines, Records) :-
    reverse(Lines, Rev),
    strip_cli_reg_dumps_rev(Rev, RestRev),
    reverse(RestRev, Records).

strip_cli_reg_dumps_rev([Line|Lines], Rest) :-
    is_cli_reg_dump(Line),
    !,
    strip_cli_reg_dumps_rev(Lines, Rest).
strip_cli_reg_dumps_rev(Lines, Lines).

is_cli_reg_dump(Line) :-
    string_concat("A", Rest, Line),
    string_codes(Rest, Codes),
    take_digits(Codes, Digits, After),
    Digits \== [],
    After = [0' , 0'=, 0'  |_].

take_digits([C|Cs], [C|Ds], Rest) :-
    C >= 0'0, C =< 0'9,
    !,
    take_digits(Cs, Ds, Rest).
take_digits(Rest, [], Rest).

swi_printer_records(Pred, Records) :-
    with_output_to(string(Stdout),
        once((   call(user:Pred)
             ->  true
             ;   true
             ))),
    stdout_lines(Stdout, Records).

reject_stderr(Stderr) :-
    assertion(Stderr == "").

must_cli_stdout_records(Stdout, Records, Result) :-
    (   cli_stdout_records(Stdout, Records, Result)
    ->  true
    ;   format(atom(Msg), 'CLI stdout did not match the known trailer: ~q', [Stdout]),
        assertion(cli_stdout_trailer(Msg))
    ).

share_pattern(Term, Pattern) :-
    term_variables(Term, Vars),
    share_pattern_(Term, Vars, Pattern).

share_pattern_(Term, Vars, Pattern) :-
    (   var(Term)
    ->  nth0(I, Vars, V),
        Term == V,
        Pattern = v(I)
    ;   Term =.. [F|Args],
        maplist(share_pattern_list(Vars), Args, Pats),
        Pattern =.. [F|Pats]
    ).

share_pattern_list(Vars, Term, Pattern) :-
    share_pattern_(Term, Vars, Pattern).

records_share_patterns(Records, Patterns) :-
    maplist(record_share_pattern, Records, Patterns).

record_share_pattern('', '') :- !.
record_share_pattern(Line, Pattern) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, [variable_names(_)]),
    share_pattern(Term, Pattern).

check_printer_mode(Mode, Pred) :-
    swi_printer_records(Pred, SwiRecords),
    records_share_patterns(SwiRecords, SwiPats),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, JsRecords, true),
    records_share_patterns(JsRecords, JsPats),
    assertion(JsPats == SwiPats),
    length(JsRecords, Count),
    length(SwiRecords, SwiCount),
    assertion(Count =:= SwiCount),
    assertion(Exit =:= 0).

check_fail_printer_mode(Mode, Pred) :-
    swi_printer_records(Pred, SwiRecords),
    records_share_patterns(SwiRecords, SwiPats),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, JsRecords, false),
    records_share_patterns(JsRecords, JsPats),
    assertion(JsPats == SwiPats),
    length(JsRecords, Count),
    length(SwiRecords, SwiCount),
    assertion(Count =:= SwiCount),
    assertion(Exit =:= 1).

check_bool_mode(Mode, Pred) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, Records, Js),
    assertion(Records == []),
    assertion(Js == Swi),
    (   Swi == true
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ).

check_orig_mode(Mode, Pred, Arg, Expect) :-
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/1', [Pred]),
    atom_string(Key, KeyStr),
    atom_string(Arg, ArgStr),
    run_node(Dir, [KeyStr, ArgStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, _Records, Js),
    assertion(Js == Expect),
    (   Expect == true
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1)
    ).

generated_program(Mode, Text) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js/generated_program.js', Path),
    read_file_to_string(Path, Text, []).

dispatch_lowered(Text, Key) :-
    format(atom(Needle), 'lowered_dispatch["~w"]', [Key]),
    sub_string(Text, _, _, _, Needle).

explain_pred(PI, Decision) :-
    compile_predicate_to_wam_text(PI, [ite_use_y_level(true), inline_bagof_setof(true)], Wam),
    wam_javascript_explain_lower(PI, Wam, Decision).

mode_lowers_link(interpreter, false).
mode_lowers_link(functions, true).
mode_lowers_link(mixed, true).
mode_lowers_link(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_link(mixed(Callers), false) :-
    sel_caller_preds(Callers).

mode_lowers_once_link(interpreter, false).
mode_lowers_once_link(functions, true).
mode_lowers_once_link(mixed, true).
mode_lowers_once_link(mixed(Callees), false) :-
    sel_callee_preds(Callees).
mode_lowers_once_link(mixed(Callers), true) :-
    sel_caller_preds(Callers).

mode_lowers_unrel(interpreter, false).
mode_lowers_unrel(functions, true).
mode_lowers_unrel(mixed, true).
mode_lowers_unrel(mixed(Callees), false) :-
    sel_callee_preds(Callees).
mode_lowers_unrel(mixed(Callers), true) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_link(Mode, ExpectLink),
    mode_lowers_once_link(Mode, ExpectOnceLink),
    (   dispatch_lowered(Text, 'wgc_link/2') -> LinkSel = lowered ; LinkSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_once_link/0') -> OnceLinkSel = lowered ; OnceLinkSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_k2_bag/0') -> K2Sel = lowered ; K2Sel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_once_bag/0') -> OnceBagSel = lowered ; OnceBagSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_findall_bag/0') -> FindSel = lowered ; FindSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_agg_bag/0') -> AggSel = lowered ; AggSel = interpreter ),
    (   dispatch_lowered(Text, 'bgs_ok/1') -> BgsSel = lowered ; BgsSel = interpreter ),
    (   dispatch_lowered(Text, 'bgr_ok/1') -> BgrSel = lowered ; BgrSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_wrap0/0') -> WrapSel = lowered ; WrapSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_chain0/0') -> ChainSel = lowered ; ChainSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_forall_only_k1_bag/0') -> ForallNegSel = lowered ; ForallNegSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_forall_only_k1_set/0') -> ForallNegSetSel = lowered ; ForallNegSetSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_unrel0_wrap/0') -> UnrelSel = lowered ; UnrelSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_once_call_k3_bag/0') -> OnceCallSel = lowered ; OnceCallSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_forall_call_only_k1_bag/0') -> ForallCallSel = lowered ; ForallCallSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_ite_call_k3_bag/0') -> IteCallSel = lowered ; IteCallSel = interpreter ),
    format('witness-group mode ~w link=~w once_link=~w k2_bag=~w once_bag=~w findall_bag=~w agg_bag=~w bgs_ok=~w bgr_ok=~w wrap0=~w chain0=~w forall_neg=~w forall_neg_set=~w unrel_wrap=~w once_call=~w forall_call=~w ite_call=~w~n',
           [Mode, LinkSel, OnceLinkSel, K2Sel, OnceBagSel, FindSel, AggSel, BgsSel, BgrSel,
            WrapSel, ChainSel, ForallNegSel, ForallNegSetSel, UnrelSel, OnceCallSel,
            ForallCallSel, IteCallSel]),
    assertion(K2Sel == interpreter),
    assertion(OnceBagSel == interpreter),
    assertion(BgsSel == interpreter),
    assertion(BgrSel == interpreter),
    assertion(WrapSel == interpreter),
    assertion(ChainSel == interpreter),
    assertion(ForallNegSel == interpreter),
    assertion(ForallNegSetSel == interpreter),
    assertion(OnceCallSel == interpreter),
    assertion(ForallCallSel == interpreter),
    assertion(IteCallSel == interpreter),
    mode_lowers_unrel(Mode, ExpectUnrel),
    (   ExpectUnrel == true
    ->  assertion(UnrelSel == lowered)
    ;   assertion(UnrelSel == interpreter)
    ),
    (   ExpectLink == true
    ->  assertion(LinkSel == lowered)
    ;   assertion(LinkSel == interpreter)
    ),
    (   ExpectOnceLink == true
    ->  assertion(OnceLinkSel == lowered)
    ;   assertion(OnceLinkSel == interpreter)
    ).

profile_json(Stderr, Prof) :-
    split_string(Stderr, "\n", "\n", Lines),
    include(is_json_object_line, Lines, JsonLines),
    JsonLines = [Json|_],
    atom_json_dict(Json, Prof, []).

is_json_object_line(Line) :-
    string_concat("{", _, Line).

% A missing profile row is not evidence of interpretation.
profile_calls(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    (   once((member(Row, Prof.predicates),
              row_pred_string(Row.pred, PredStr)))
    ->  Calls = Row.calls,
        (   Row.lowered == true
        ->  Lowered = true
        ;   Lowered = false
        )
    ;   assertion(profile_row_present(Pred))
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

profile_query(Dir, Key, Prof) :-
    run_node_env(Dir, [Key], ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    must_cli_stdout_records(Stdout, _Records, true),
    profile_json(Stderr, Prof).

:- begin_tests(js_wam_witness_group_next).

test(swi_expected_groups) :-
    assertion(once(user:wgc_k2_bag)),
    assertion(once(user:wgc_k3_bag)),
    assertion(once(user:wgc_k2_set)),
    assertion(once(user:wgc_k3_set)),
    assertion(once(user:wgc_after_bag_k2)),
    assertion(once(user:wgc_after_set_k2)),
    assertion(once(user:wgc_share_bag)),
    assertion(once(user:wgc_share_set)),
    assertion(once(user:wgc_locals_bag_k2)),
    assertion(once(user:wgc_locals_set_k2)),
    assertion(once(user:wgc_roll_bag)),
    assertion(once(user:wgc_roll_set)),
    assertion(once(user:wgc_force_bag)),
    assertion(once(user:wgc_force_set)),
    assertion(once(user:wgc_exhaust_bag)),
    assertion(once(user:wgc_exhaust_set)),
    assertion(once(user:wgc_hat_ok)),
    assertion(once(user:wgc_dup_bag)),
    assertion(once(user:wgc_dup_set)),
    assertion(once(user:wgc_once_bag)),
    assertion(once(user:wgc_once_set)),
    assertion(once(user:wgc_forall_bag)),
    assertion(once(user:wgc_forall_set)),
    assertion(once(user:wgc_findall_bag)),
    assertion(once(user:wgc_findall_set)),
    assertion(once(user:wgc_agg_bag)),
    assertion(once(user:wgc_agg_set)),
    assertion(once(user:wgc_nest_bag_groups)),
    assertion(once(user:wgc_nest_set_groups)),
    assertion(once(user:wgc_nested_set_groups)),
    assertion(once(user:wgc_nestw_bag_groups)),
    assertion(once(user:wgc_nestw_set_groups)),
    assertion(\+ user:wgc_reject_all_bag),
    assertion(\+ user:wgc_reject_all_set),
    assertion(once(user:wgc_once_link)),
    findall(ok, user:wgc_wrap0, WrapOk),
    assertion(WrapOk == [ok, ok, ok]),
    findall(ok, user:wgc_wrap0_set, WrapSetOk),
    assertion(WrapSetOk == [ok, ok, ok]),
    findall(ok, user:wgc_chain0, ChainOk),
    assertion(ChainOk == [ok, ok, ok]),
    findall(ok, user:wgc_chain0_set, ChainSetOk),
    assertion(ChainSetOk == [ok, ok, ok]),
    assertion(once(user:wgc_once_g0)),
    assertion(once(user:wgc_once_g0_set)),
    assertion(once(user:wgc_forall_wrap0)),
    assertion(once(user:wgc_forall_wrap0_set)),
    assertion(once(user:wgc_unrel0_wrap)),
    assertion(once(user:wgc_once_call_k3_bag)),
    assertion(once(user:wgc_once_call_k3_set)),
    assertion(once(user:wgc_forall_call_bag)),
    assertion(once(user:wgc_forall_call_set)),
    assertion(once(user:wgc_ite_call_k3_bag)),
    assertion(once(user:wgc_ite_call_k3_set)),
    assertion(\+ user:wgc_print_exhaust_fail_bag),
    assertion(\+ user:wgc_print_exhaust_fail_set),
    assertion(once(user:bgs_ok(bag_next))),
    assertion(once(user:bgs_ok(set_next))),
    assertion(once(user:bgr_ok(find_next))),
    assertion(once(user:bgr_ok(set_next))),
    assertion(once(user:bgr_ok(count_next))),
    assertion(once(user:bgr_ok(own_next))),
    assertion(once(user:bgr_ok(nested_next))).

test(retry_callers_need_choice_points) :-
    explain_pred(user:wgc_k2_bag/0, K2),
    explain_pred(user:wgc_once_bag/0, OnceBag),
    explain_pred(user:bgs_ok/1, Bgs),
    explain_pred(user:bgr_ok/1, Bgr),
    explain_pred(user:wgc_link/2, Link),
    explain_pred(user:wgc_once_link/0, OnceLink),
    explain_pred(user:wgc_wrap0/0, Wrap0),
    explain_pred(user:wgc_chain0/0, Chain0),
    explain_pred(user:wgc_unrel0_wrap/0, UnrelWrap),
    explain_pred(user:wgc_once_call_k3_bag/0, OnceCall),
    explain_pred(user:wgc_forall_call_only_k1_bag/0, ForallCall),
    explain_pred(user:wgc_ite_call_k3_bag/0, IteCall),
    format('witness-group explain k2=~w once_bag=~w bgs_ok=~w bgr_ok=~w link=~w once_link=~w wrap0=~w chain0=~w unrel_wrap=~w once_call=~w forall_call=~w ite_call=~w~n',
           [K2, OnceBag, Bgs, Bgr, Link, OnceLink, Wrap0, Chain0, UnrelWrap,
            OnceCall, ForallCall, IteCall]),
    assertion(K2 = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(OnceBag = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Bgs = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Bgr = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Wrap0 = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Chain0 = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(OnceCall = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(ForallCall = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(IteCall = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Link = lower(_)),
    assertion(OnceLink = lower(_)),
    assertion(UnrelWrap = lower(_)).

test(compile_all_modes, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi_groups, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    printers(Preds),
    fail_printers(FailPreds),
    forall(member(Mode, Modes),
           ( forall(member(Pred, Preds),
                    check_printer_mode(Mode, Pred)),
             forall(member(FailPred, FailPreds),
                    check_fail_printer_mode(Mode, FailPred))
           )).

test(boolean_group_probes_match_swi, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(original_next_queries_match_swi, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( check_orig_mode(Mode, bgs_ok, bag_next, true),
             check_orig_mode(Mode, bgs_ok, set_next, true),
             check_orig_mode(Mode, bgr_ok, find_next, true),
             check_orig_mode(Mode, bgr_ok, set_next, true),
             check_orig_mode(Mode, bgr_ok, count_next, true),
             check_orig_mode(Mode, bgr_ok, own_next, true),
             check_orig_mode(Mode, bgr_ok, nested_next, true)
           )).

test(profile_dispatch_live_link_and_wrappers, [setup(setup_witness_group_next)]) :-
    mode_dir(functions, FunDir),
    profile_query(FunDir, 'wgc_k2_bag/0', FunK2Prof),
    profile_query(FunDir, 'wgc_once_bag/0', FunOnceProf),
    profile_query(FunDir, 'wgc_findall_bag/0', FunFindProf),
    profile_query(FunDir, 'wgc_findall_set/0', FunFindSetProf),
    profile_query(FunDir, 'wgc_agg_bag/0', FunAggProf),
    profile_query(FunDir, 'wgc_forall_bag/0', FunForallProf),
    profile_query(FunDir, 'wgc_once_link/0', FunLinkOnceProf),
    profile_calls(FunK2Prof, 'wgc_k2_bag/0', FunK2Calls, FunK2Lowered),
    profile_calls(FunK2Prof, 'wgc_link/2', FunLinkCalls, FunLinkLowered),
    profile_calls(FunK2Prof, 'wgc_bag/2', FunBagCalls, FunBagLowered),
    profile_calls(FunOnceProf, 'wgc_once_bag/0', FunOnceCalls, FunOnceLowered),
    profile_calls(FunFindProf, 'wgc_findall_bag/0', FunFindCalls, FunFindLowered),
    profile_calls(FunFindSetProf, 'wgc_findall_set/0', FunFindSetCalls, FunFindSetLowered),
    profile_calls(FunAggProf, 'wgc_agg_bag/0', FunAggCalls, FunAggLowered),
    profile_calls(FunForallProf, 'wgc_forall_bag/0', FunForallCalls, FunForallLowered),
    profile_calls(FunLinkOnceProf, 'wgc_once_link/0', FunOnceLinkCalls, FunOnceLinkLowered),
    format('witness-group functions profile k2_calls=~w k2_lowered=~w link_calls=~w link_lowered=~w bag_calls=~w bag_lowered=~w once_bag_calls=~w once_bag_lowered=~w findall_calls=~w findall_lowered=~w findall_set_calls=~w findall_set_lowered=~w agg_calls=~w agg_lowered=~w forall_calls=~w forall_lowered=~w once_link_calls=~w once_link_lowered=~w~n',
           [FunK2Calls, FunK2Lowered, FunLinkCalls, FunLinkLowered, FunBagCalls, FunBagLowered,
            FunOnceCalls, FunOnceLowered, FunFindCalls, FunFindLowered,
            FunFindSetCalls, FunFindSetLowered, FunAggCalls, FunAggLowered,
            FunForallCalls, FunForallLowered,
            FunOnceLinkCalls, FunOnceLinkLowered]),
    assertion(FunK2Calls > 0),
    assertion(FunK2Lowered == false),
    assertion(FunLinkCalls > 0),
    assertion(FunLinkLowered == true),
    assertion(FunBagCalls > 0),
    assertion(FunBagLowered == false),
    assertion(FunOnceCalls > 0),
    assertion(FunOnceLowered == false),
    assertion(FunFindCalls > 0),
    assertion(FunFindSetCalls > 0),
    assertion(FunAggCalls > 0),
    assertion(FunForallCalls > 0),
    assertion(FunOnceLinkCalls > 0),
    assertion(FunOnceLinkLowered == true),
    mode_dir(mixed, MixedDir),
    profile_query(MixedDir, 'wgc_findall_bag/0', MixedFindProf),
    profile_query(MixedDir, 'wgc_once_bag/0', MixedOnceProf),
    profile_query(MixedDir, 'wgc_agg_bag/0', MixedAggProf),
    profile_calls(MixedFindProf, 'wgc_findall_bag/0', MixedFindCalls, MixedFindLowered),
    profile_calls(MixedOnceProf, 'wgc_once_bag/0', MixedOnceCalls, MixedOnceLowered),
    profile_calls(MixedAggProf, 'wgc_agg_bag/0', MixedAggCalls, MixedAggLowered),
    format('witness-group mixed profile findall_calls=~w findall_lowered=~w once_bag_calls=~w once_bag_lowered=~w agg_calls=~w agg_lowered=~w~n',
           [MixedFindCalls, MixedFindLowered, MixedOnceCalls, MixedOnceLowered,
            MixedAggCalls, MixedAggLowered]),
    assertion(MixedFindCalls > 0),
    assertion(MixedOnceCalls > 0),
    assertion(MixedAggCalls > 0),
    sel_callee_preds(Callees),
    mode_dir(mixed(Callees), CalleeDir),
    profile_query(CalleeDir, 'wgc_k2_bag/0', CalleeK2Prof),
    profile_query(CalleeDir, 'wgc_once_link/0', CalleeOnceProf),
    profile_calls(CalleeK2Prof, 'wgc_link/2', CalleeLinkCalls, CalleeLinkLowered),
    profile_calls(CalleeOnceProf, 'wgc_once_link/0', CalleeOnceCalls, CalleeOnceLowered),
    format('witness-group selective-callee profile link_calls=~w link_lowered=~w once_link_calls=~w once_link_lowered=~w~n',
           [CalleeLinkCalls, CalleeLinkLowered, CalleeOnceCalls, CalleeOnceLowered]),
    assertion(CalleeLinkCalls > 0),
    assertion(CalleeLinkLowered == true),
    assertion(CalleeOnceCalls > 0),
    assertion(CalleeOnceLowered == false),
    sel_caller_preds(Callers),
    mode_dir(mixed(Callers), CallerDir),
    profile_query(CallerDir, 'wgc_k2_bag/0', CallerK2Prof),
    profile_query(CallerDir, 'wgc_once_bag/0', CallerOnceProf),
    profile_query(CallerDir, 'wgc_findall_bag/0', CallerFindProf),
    profile_query(CallerDir, 'wgc_agg_bag/0', CallerAggProf),
    profile_query(CallerDir, 'wgc_once_link/0', CallerLinkOnceProf),
    profile_calls(CallerK2Prof, 'wgc_k2_bag/0', CallerK2Calls, CallerK2Lowered),
    profile_calls(CallerK2Prof, 'wgc_link/2', CallerLinkCalls, CallerLinkLowered),
    profile_calls(CallerOnceProf, 'wgc_once_bag/0', CallerOnceCalls, CallerOnceLowered),
    profile_calls(CallerFindProf, 'wgc_findall_bag/0', CallerFindCalls, CallerFindLowered),
    profile_calls(CallerAggProf, 'wgc_agg_bag/0', CallerAggCalls, CallerAggLowered),
    profile_calls(CallerLinkOnceProf, 'wgc_once_link/0', CallerOnceLinkCalls, CallerOnceLinkLowered),
    format('witness-group selective-caller profile k2_calls=~w k2_lowered=~w link_calls=~w link_lowered=~w once_bag_calls=~w once_bag_lowered=~w findall_calls=~w findall_lowered=~w agg_calls=~w agg_lowered=~w once_link_calls=~w once_link_lowered=~w~n',
           [CallerK2Calls, CallerK2Lowered, CallerLinkCalls, CallerLinkLowered,
            CallerOnceCalls, CallerOnceLowered, CallerFindCalls, CallerFindLowered,
            CallerAggCalls, CallerAggLowered, CallerOnceLinkCalls, CallerOnceLinkLowered]),
    assertion(CallerK2Calls > 0),
    assertion(CallerK2Lowered == false),
    assertion(CallerLinkLowered == false),
    assertion(CallerOnceCalls > 0),
    assertion(CallerOnceLowered == false),
    assertion(CallerFindCalls > 0),
    assertion(CallerAggCalls > 0),
    assertion(CallerOnceLinkCalls > 0),
    assertion(CallerOnceLinkLowered == true),
    !.

:- end_tests(js_wam_witness_group_next).

test_wam_javascript_witness_group_next :-
    run_tests(js_wam_witness_group_next).

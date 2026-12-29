% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Witnessed bagof/3 and setof/3 variable ownership for the JavaScript WAM.
% A free witness whose solutions are the ground atom k must still give
% each answer its own template-local variables. Sharing inside one
% solution is kept; answers stay distinct. Witness names stay linked to
% the template. Checks use ==/2, \==/2 and unification, not printed
% variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_witnessed_bagof.pl

:- module(test_wam_javascript_witnessed_bagof,
          [test_wam_javascript_witnessed_bagof/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_lowerable/3,
               wam_javascript_explain_lower/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- dynamic user:gwb_link/2.
:- dynamic user:gwb_p/3.
:- dynamic user:gwb_q/2.
:- dynamic user:gwb_r/4.
:- dynamic user:gwb_s/3.
:- dynamic user:gwb_n/4.
:- dynamic user:gwb_g/3.
:- dynamic user:gwb_dup/2.
:- dynamic user:gwb_nest/1.
:- dynamic user:gwb_nest_w/2.
:- dynamic user:gwb_print_meta_free_bag/0.
:- dynamic user:gwb_print_compiled_free_bag/0.
:- dynamic user:gwb_print_meta_bound_bag/0.
:- dynamic user:gwb_print_compiled_bound_bag/0.
:- dynamic user:gwb_print_meta_free_set/0.
:- dynamic user:gwb_print_compiled_free_set/0.
:- dynamic user:gwb_print_meta_bound_set/0.
:- dynamic user:gwb_print_compiled_bound_set/0.
:- dynamic user:gwb_print_tag_bag/0.
:- dynamic user:gwb_print_tag_set/0.
:- dynamic user:gwb_print_tag_compiled_bag/0.
:- dynamic user:gwb_print_tag_compiled_set/0.
:- dynamic user:gwb_print_two_bag/0.
:- dynamic user:gwb_print_two_set/0.
:- dynamic user:gwb_print_two_compiled_bag/0.
:- dynamic user:gwb_print_two_compiled_set/0.
:- dynamic user:gwb_print_nest_meta/0.
:- dynamic user:gwb_print_nest_compiled/0.
:- dynamic user:gwb_print_many_bag/0.
:- dynamic user:gwb_print_many_set/0.
:- dynamic user:gwb_print_dup_bag/0.
:- dynamic user:gwb_print_dup_set/0.
:- dynamic user:gwb_print_groups_bag/0.
:- dynamic user:gwb_print_groups_set/0.
:- dynamic user:gwb_print_witness_bag/0.
:- dynamic user:gwb_print_witness_set/0.
:- dynamic user:gwb_free_bag_ok/0.
:- dynamic user:gwb_free_set_ok/0.
:- dynamic user:gwb_compiled_free_bag_ok/0.
:- dynamic user:gwb_compiled_free_set_ok/0.
:- dynamic user:gwb_bound_bag_ok/0.
:- dynamic user:gwb_compiled_bound_bag_ok/0.
:- dynamic user:gwb_bound_set_ok/0.
:- dynamic user:gwb_compiled_bound_set_ok/0.
:- dynamic user:gwb_share_ok/0.
:- dynamic user:gwb_distinct_ok/0.
:- dynamic user:gwb_bind_ok/0.
:- dynamic user:gwb_unify_ok/0.
:- dynamic user:gwb_two_ok/0.
:- dynamic user:gwb_compiled_two_ok/0.
:- dynamic user:gwb_nest_ok/0.
:- dynamic user:gwb_compiled_witness_bag_ok/0.
:- dynamic user:gwb_compiled_witness_set_ok/0.
:- dynamic user:gwb_dup_bag_ok/0.
:- dynamic user:gwb_dup_set_ok/0.
:- dynamic user:gwb_witness_bag_ok/0.
:- dynamic user:gwb_witness_set_ok/0.
:- dynamic user:gwb_eq_locals/0.
:- dynamic user:gwb_vt_ba/3.
:- dynamic user:gwb_vt_ab/3.
:- dynamic user:gwb_vt12/3.
:- dynamic user:gwb_two_tag/4.
:- dynamic user:gwb_g2/3.
:- dynamic user:gwb_link2/4.
:- dynamic user:gwb_print_vt_ba_bag_meta/0.
:- dynamic user:gwb_print_vt_ba_set_meta/0.
:- dynamic user:gwb_print_vt_ba_bag_comp/0.
:- dynamic user:gwb_print_vt_ba_set_comp/0.
:- dynamic user:gwb_print_vt_ab_bag_meta/0.
:- dynamic user:gwb_print_vt_ab_set_meta/0.
:- dynamic user:gwb_print_vt_ab_bag_comp/0.
:- dynamic user:gwb_print_vt_ab_set_comp/0.
:- dynamic user:gwb_print_vt12_bag_meta/0.
:- dynamic user:gwb_print_vt12_set_meta/0.
:- dynamic user:gwb_print_vt12_bag_comp/0.
:- dynamic user:gwb_print_vt12_set_comp/0.
:- dynamic user:gwb_print_two_tag_bag_meta/0.
:- dynamic user:gwb_print_two_tag_set_meta/0.
:- dynamic user:gwb_print_two_tag_bag_comp/0.
:- dynamic user:gwb_print_two_tag_set_comp/0.
:- dynamic user:gwb_print_mix_bag_meta/0.
:- dynamic user:gwb_print_mix_set_meta/0.
:- dynamic user:gwb_print_mix_bag_comp/0.
:- dynamic user:gwb_print_mix_set_comp/0.
:- dynamic user:gwb_print_link2_bag_meta/0.
:- dynamic user:gwb_print_link2_set_meta/0.
:- dynamic user:gwb_print_link2_bag_comp/0.
:- dynamic user:gwb_print_link2_set_comp/0.
:- dynamic user:gwb_print_groups2_bag/0.
:- dynamic user:gwb_print_groups2_set/0.
:- dynamic user:gwb_vt_ba_set_order_meta/0.
:- dynamic user:gwb_vt_ba_set_order_comp/0.
:- dynamic user:gwb_vt_ab_set_order_meta/0.
:- dynamic user:gwb_vt_ab_set_order_comp/0.
:- dynamic user:gwb_vt12_set_order_comp/0.
:- dynamic user:gwb_two_tag_order_meta/0.
:- dynamic user:gwb_two_tag_order_comp/0.
:- dynamic user:gwb_mix_ok_meta/0.
:- dynamic user:gwb_mix_ok_comp/0.
:- dynamic user:gwb_link2_ok_meta/0.
:- dynamic user:gwb_link2_ok_comp/0.
:- dynamic user:gwb_link2_set_order_meta/0.
:- dynamic user:gwb_link2_set_order_comp/0.
:- dynamic user:gwb_groups2_ok/0.
:- dynamic user:gwb_mix_ba/3.
:- dynamic user:gwb_mix_ab/3.
:- dynamic user:gwb_life/2.
:- dynamic user:gwb_wrap_mix/2.
:- dynamic user:gwb_call_wrap_mix/2.
:- dynamic user:gwb_print_mixwl_set_meta/0.
:- dynamic user:gwb_print_mixwl_set_comp/0.
:- dynamic user:gwb_print_mixwl_bag_meta/0.
:- dynamic user:gwb_print_mixwl_set_rev_meta/0.
:- dynamic user:gwb_print_mixwl_set_rev_comp/0.
:- dynamic user:gwb_print_mixwl_bag_rev_meta/0.
:- dynamic user:gwb_print_life_bag/0.
:- dynamic user:gwb_print_link_goal/0.
:- dynamic user:gwb_print_call_wrap_mix/0.
:- dynamic user:gwb_life_after_bind/0.
:- dynamic user:gwb_struct_eq_meta/0.
:- dynamic user:gwb_struct_eq_comp/0.
:- dynamic user:gwb_mixwl_share_meta/0.

user:gwb_link(A, B) :- A = B.
user:gwb_p(k, X, X).
user:gwb_p(k, X, X).
user:gwb_q(X, X).
user:gwb_r(k, a, _, _).
user:gwb_r(k, b, _, _).
user:gwb_s(k, _, _).
user:gwb_s(k, _, _).
user:gwb_n(k, t11, _, _).
user:gwb_n(k, t10, _, _).
user:gwb_n(k, t09, _, _).
user:gwb_n(k, t08, _, _).
user:gwb_n(k, t07, _, _).
user:gwb_n(k, t06, _, _).
user:gwb_n(k, t05, _, _).
user:gwb_n(k, t04, _, _).
user:gwb_n(k, t03, _, _).
user:gwb_n(k, t02, _, _).
user:gwb_n(k, t01, _, _).
user:gwb_n(k, t00, _, _).
user:gwb_g(a, X, X).
user:gwb_g(b, X, X).
user:gwb_dup(k, same).
user:gwb_dup(k, same).
user:gwb_nest(f(X, g(X, Y), [X, Y])) :- user:gwb_p(_, X, Y).
user:gwb_nest_w(W, f(X, g(X, Y), [X, Y])) :- user:gwb_p(W, X, Y).
% Variable-first rows: the fresh local precedes the tag, so setof order
% is decided by that local rather than by the tag.
user:gwb_vt_ba(k, _, b).
user:gwb_vt_ba(k, _, a).
user:gwb_vt_ab(k, _, a).
user:gwb_vt_ab(k, _, b).
user:gwb_vt12(k, _, t11).
user:gwb_vt12(k, _, t10).
user:gwb_vt12(k, _, t09).
user:gwb_vt12(k, _, t08).
user:gwb_vt12(k, _, t07).
user:gwb_vt12(k, _, t06).
user:gwb_vt12(k, _, t05).
user:gwb_vt12(k, _, t04).
user:gwb_vt12(k, _, t03).
user:gwb_vt12(k, _, t02).
user:gwb_vt12(k, _, t01).
user:gwb_vt12(k, _, t00).
user:gwb_two_tag(k, a, _, _).
user:gwb_two_tag(k, b, _, _).
user:gwb_g2(a, X, X).
user:gwb_g2(a, X, X).
user:gwb_g2(b, X, X).
user:gwb_g2(b, X, X).
user:gwb_link2(X, X, k, _).
user:gwb_link2(X, X, k, _).
% First differing setof argument is a shared witness in one row and a
% fresh local in the other. The anonymous first argument leaves W free.
user:gwb_mix_ba(W, W, a).
user:gwb_mix_ba(_, _, b).
user:gwb_mix_ab(_, _, b).
user:gwb_mix_ab(W, W, a).
% Compound witness shares X with the template; L stays a fresh local.
user:gwb_life(g(a, X), f(X, L)) :- var(L).
user:gwb_life(g(b, X), f(X, L)) :- var(L).
% Clause-local aggregate wrapper. explain_lower reports lower(deterministic),
% but the emitter leaves the execute bagof/3 body interpreted.
user:gwb_wrap_mix(W, L) :-
    bagof(f(X,T), user:gwb_mix_ba(W, X, T), L).
% Caller of that interpreted wrapper. The classifier decides whether the
% caller lowers; this suite does not change the classifier.
user:gwb_call_wrap_mix(W, L) :-
    user:gwb_wrap_mix(W, L).

user:gwb_print_meta_free_bag :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    write(W-L), nl.
user:gwb_print_compiled_free_bag :-
    bagof(A-B, user:gwb_p(W, A, B), L),
    write(W-L), nl.
user:gwb_print_meta_bound_bag :-
    W = k,
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    write(L), nl.
user:gwb_print_compiled_bound_bag :-
    W = k,
    bagof(A-B, user:gwb_p(W, A, B), L),
    write(L), nl.
user:gwb_print_meta_free_set :-
    call(setof(A-B, user:gwb_p(W, A, B), L)),
    write(W-L), nl.
user:gwb_print_compiled_free_set :-
    setof(A-B, user:gwb_p(W, A, B), L),
    write(W-L), nl.
user:gwb_print_meta_bound_set :-
    W = k,
    call(setof(A-B, user:gwb_p(W, A, B), L)),
    write(L), nl.
user:gwb_print_compiled_bound_set :-
    W = k,
    setof(A-B, user:gwb_p(W, A, B), L),
    write(L), nl.
% Flat row/3 keeps the compiled template one level deep. Nested -/2
% templates such as T-A-B use _XT scratch registers that this target
% currently emits as Raw; that is a separate compiled-template defect.
user:gwb_print_tag_bag :-
    call(bagof(row(T, A, B), user:gwb_r(W, T, A, B), L)),
    write(W-L), nl.
user:gwb_print_tag_set :-
    call(setof(row(T, A, B), user:gwb_r(W, T, A, B), L)),
    write(W-L), nl.
user:gwb_print_tag_compiled_bag :-
    bagof(row(T, A, B), user:gwb_r(W, T, A, B), L),
    write(W-L), nl.
user:gwb_print_tag_compiled_set :-
    setof(row(T, A, B), user:gwb_r(W, T, A, B), L),
    write(W-L), nl.
user:gwb_print_two_bag :-
    call(bagof(A-B, user:gwb_s(W, A, B), L)),
    write(W-L), nl.
user:gwb_print_two_set :-
    call(setof(A-B, user:gwb_s(W, A, B), L)),
    write(W-L), nl.
user:gwb_print_two_compiled_bag :-
    bagof(A-B, user:gwb_s(W, A, B), L),
    write(W-L), nl.
user:gwb_print_two_compiled_set :-
    setof(A-B, user:gwb_s(W, A, B), L),
    write(W-L), nl.
user:gwb_print_nest_meta :-
    call(bagof(f(A, g(A, B), [A, B]), user:gwb_p(W, A, B), L)),
    write(W-L), nl.
user:gwb_print_nest_compiled :-
    bagof(T, user:gwb_nest_w(W, T), L),
    write(W-L), nl.
user:gwb_print_many_bag :-
    bagof(row(T, A, B), user:gwb_n(W, T, A, B), L),
    write(W-L), nl.
user:gwb_print_many_set :-
    setof(row(T, A, B), user:gwb_n(W, T, A, B), L),
    write(W-L), nl.
user:gwb_print_dup_bag :-
    bagof(X, user:gwb_dup(W, X), L),
    write(W-L), nl.
user:gwb_print_dup_set :-
    setof(X, user:gwb_dup(W, X), L),
    write(W-L), nl.
user:gwb_print_groups_bag :-
    findall(W-L, bagof(A-B, user:gwb_g(W, A, B), L), Gs),
    write(Gs), nl.
user:gwb_print_groups_set :-
    findall(W-L, setof(A-B, user:gwb_g(W, A, B), L), Gs),
    write(Gs), nl.
user:gwb_print_witness_bag :-
    user:gwb_q(X, X),
    call(bagof(X, user:gwb_q(X, Y), L)),
    write(L), nl,
    (   L = [Z], Z == Y
    ->  write(shared), nl
    ;   write(unshared), nl
    ).
user:gwb_print_witness_set :-
    user:gwb_q(X, X),
    call(setof(X, user:gwb_q(X, Y), L)),
    write(L), nl,
    (   L = [Z], Z == Y
    ->  write(shared), nl
    ;   write(unshared), nl
    ).

user:gwb_free_bag_ok :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_free_set_ok :-
    call(setof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_compiled_free_bag_ok :-
    bagof(A-B, user:gwb_p(W, A, B), L),
    W == k,
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_compiled_free_set_ok :-
    setof(A-B, user:gwb_p(W, A, B), L),
    W == k,
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_bound_bag_ok :-
    W = k,
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_compiled_bound_bag_ok :-
    W = k,
    bagof(A-B, user:gwb_p(W, A, B), L),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_bound_set_ok :-
    W = k,
    call(setof(A-B, user:gwb_p(W, A, B), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_compiled_bound_set_ok :-
    W = k,
    setof(A-B, user:gwb_p(W, A, B), L),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:gwb_share_ok :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P == Q, R == S.
user:gwb_distinct_ok :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-_, R-_],
    P \== R.
user:gwb_bind_ok :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P = bound,
    Q == bound,
    var(R), var(S),
    R \== P.
user:gwb_unify_ok :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P = left,
    R = right,
    P == left, Q == left,
    R == right, S == right,
    P \== R.
user:gwb_two_ok :-
    call(bagof(A-B, user:gwb_s(W, A, B), L)),
    W == k,
    L = [P-Q, R-S],
    P \== Q, R \== S,
    P \== R, Q \== S, P \== S, Q \== R.
user:gwb_compiled_two_ok :-
    bagof(A-B, user:gwb_s(W, A, B), L),
    W == k,
    L = [P-Q, R-S],
    P \== Q, R \== S,
    P \== R, Q \== S, P \== S, Q \== R.
user:gwb_nest_ok :-
    call(bagof(f(A, g(A, B), [A, B]), user:gwb_p(W, A, B), L)),
    W == k,
    L = [f(X, g(X2, Y), [X3, Y2]), f(P, g(P2, Q), [P3, Q2])],
    X == X2, X == X3, Y == Y2,
    P == P2, P == P3, Q == Q2,
    X \== P.
user:gwb_dup_bag_ok :-
    bagof(X, user:gwb_dup(W, X), L),
    W == k,
    L == [same, same].
user:gwb_dup_set_ok :-
    setof(X, user:gwb_dup(W, X), L),
    W == k,
    L == [same].
user:gwb_witness_bag_ok :-
    user:gwb_q(X, X),
    call(bagof(X, user:gwb_q(X, Y), L)),
    L = [Z],
    Z == Y.
user:gwb_witness_set_ok :-
    user:gwb_q(X, X),
    call(setof(X, user:gwb_q(X, Y), L)),
    L = [Z],
    Z == Y.
user:gwb_compiled_witness_bag_ok :-
    user:gwb_q(X, X),
    bagof(X, user:gwb_q(X, Y), L),
    L = [Z],
    Z == Y.
user:gwb_compiled_witness_set_ok :-
    user:gwb_q(X, X),
    setof(X, user:gwb_q(X, Y), L),
    L = [Z],
    Z == Y.
% ==/2 of the two locals must return, not overflow exact_equal.
user:gwb_eq_locals :-
    call(bagof(A-B, user:gwb_p(W, A, B), L)),
    W == k,
    L = [P-_, R-_],
    P \== R,
    \+ P == R.

user:gwb_print_vt_ba_bag_meta :-
    call(bagof(f(X,T), user:gwb_vt_ba(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt_ba_set_meta :-
    call(setof(f(X,T), user:gwb_vt_ba(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt_ba_bag_comp :-
    bagof(f(X,T), user:gwb_vt_ba(W,X,T), L),
    write(W-L), nl.
user:gwb_print_vt_ba_set_comp :-
    setof(f(X,T), user:gwb_vt_ba(W,X,T), L),
    write(W-L), nl.
user:gwb_print_vt_ab_bag_meta :-
    call(bagof(f(X,T), user:gwb_vt_ab(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt_ab_set_meta :-
    call(setof(f(X,T), user:gwb_vt_ab(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt_ab_bag_comp :-
    bagof(f(X,T), user:gwb_vt_ab(W,X,T), L),
    write(W-L), nl.
user:gwb_print_vt_ab_set_comp :-
    setof(f(X,T), user:gwb_vt_ab(W,X,T), L),
    write(W-L), nl.
user:gwb_print_vt12_bag_meta :-
    call(bagof(f(X,T), user:gwb_vt12(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt12_set_meta :-
    call(setof(f(X,T), user:gwb_vt12(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_vt12_bag_comp :-
    bagof(f(X,T), user:gwb_vt12(W,X,T), L),
    write(W-L), nl.
user:gwb_print_vt12_set_comp :-
    setof(f(X,T), user:gwb_vt12(W,X,T), L),
    write(W-L), nl.
user:gwb_print_two_tag_bag_meta :-
    call(bagof(f(A,B,T), user:gwb_two_tag(W,T,A,B), L)),
    write(W-L), nl.
user:gwb_print_two_tag_set_meta :-
    call(setof(f(A,B,T), user:gwb_two_tag(W,T,A,B), L)),
    write(W-L), nl.
user:gwb_print_two_tag_bag_comp :-
    bagof(f(A,B,T), user:gwb_two_tag(W,T,A,B), L),
    write(W-L), nl.
user:gwb_print_two_tag_set_comp :-
    setof(f(A,B,T), user:gwb_two_tag(W,T,A,B), L),
    write(W-L), nl.
user:gwb_print_mix_bag_meta :-
    user:gwb_q(S, S),
    call(bagof(f(S, Local), user:gwb_q(S, Y), L)),
    write(Y-L), nl.
user:gwb_print_mix_set_meta :-
    user:gwb_q(S, S),
    call(setof(f(S, Local), user:gwb_q(S, Y), L)),
    write(Y-L), nl.
user:gwb_print_mix_bag_comp :-
    user:gwb_q(S, S),
    bagof(f(S, Local), user:gwb_q(S, Y), L),
    write(Y-L), nl.
user:gwb_print_mix_set_comp :-
    user:gwb_q(S, S),
    setof(f(S, Local), user:gwb_q(S, Y), L),
    write(Y-L), nl.
user:gwb_print_link2_bag_meta :-
    call(bagof(f(S, Local), user:gwb_link2(S, Y, W, Local), L)),
    write(Y-W-L), nl.
user:gwb_print_link2_set_meta :-
    call(setof(f(S, Local), user:gwb_link2(S, Y, W, Local), L)),
    write(Y-W-L), nl.
user:gwb_print_link2_bag_comp :-
    bagof(f(S, Local), user:gwb_link2(S, Y, W, Local), L),
    write(Y-W-L), nl.
user:gwb_print_link2_set_comp :-
    setof(f(S, Local), user:gwb_link2(S, Y, W, Local), L),
    write(Y-W-L), nl.
user:gwb_print_groups2_bag :-
    findall(W-L, bagof(A-B, user:gwb_g2(W, A, B), L), Gs),
    write(Gs), nl.
user:gwb_print_groups2_set :-
    findall(W-L, setof(A-B, user:gwb_g2(W, A, B), L), Gs),
    write(Gs), nl.

user:gwb_vt_ba_set_order_meta :-
    call(setof(f(X,T), user:gwb_vt_ba(W,X,T), L)),
    W == k,
    L = [f(X1, a), f(X2, b)],
    X1 \== X2.
user:gwb_vt_ba_set_order_comp :-
    setof(f(X,T), user:gwb_vt_ba(W,X,T), L),
    W == k,
    L = [f(X1, a), f(X2, b)],
    X1 \== X2.
user:gwb_vt_ab_set_order_meta :-
    call(setof(f(X,T), user:gwb_vt_ab(W,X,T), L)),
    W == k,
    L = [f(X1, b), f(X2, a)],
    X1 \== X2.
user:gwb_vt_ab_set_order_comp :-
    setof(f(X,T), user:gwb_vt_ab(W,X,T), L),
    W == k,
    L = [f(X1, b), f(X2, a)],
    X1 \== X2.
user:gwb_vt12_set_order_comp :-
    setof(f(X,T), user:gwb_vt12(W,X,T), L),
    W == k,
    L = [f(X0,t00), f(X1,t01), f(X2,t02), f(X3,t03),
         f(X4,t04), f(X5,t05), f(X6,t06), f(X7,t07),
         f(X8,t08), f(X9,t09), f(X10,t10), f(X11,t11)],
    X0 \== X1, X8 \== X9, X9 \== X10, X0 \== X11.
user:gwb_two_tag_order_meta :-
    call(bagof(f(A,B,T), user:gwb_two_tag(W,T,A,B), LB)),
    W == k,
    LB = [f(A1,B1,a), f(A2,B2,b)],
    A1 \== B1, A2 \== B2, A1 \== A2, B1 \== B2,
    compare(C1, A1, B1),
    C1 == (<),
    call(setof(f(As,Bs,Ts), user:gwb_two_tag(Ws,Ts,As,Bs), LS)),
    Ws == k,
    LS = [f(A3,B3,b), f(A4,B4,a)],
    A3 \== B3, A3 \== A4,
    compare(C2, A3, B3),
    C2 == (<).
user:gwb_two_tag_order_comp :-
    bagof(f(A,B,T), user:gwb_two_tag(W,T,A,B), LB),
    W == k,
    LB = [f(A1,B1,a), f(A2,B2,b)],
    A1 \== B1, A2 \== B2, A1 \== A2,
    compare(C1, A1, B1),
    C1 == (<),
    setof(f(As,Bs,Ts), user:gwb_two_tag(Ws,Ts,As,Bs), LS),
    Ws == k,
    LS = [f(_,_,b), f(_,_,a)].
user:gwb_mix_ok_meta :-
    user:gwb_q(S, S),
    call(bagof(f(S, Local), user:gwb_q(S, Y), L)),
    L = [f(S1, Loc1)],
    S1 == Y,
    var(Loc1), Loc1 \== Y,
    Loc1 = bound,
    S1 \== bound, Y \== bound.
user:gwb_mix_ok_comp :-
    user:gwb_q(S, S),
    bagof(f(S, Local), user:gwb_q(S, Y), L),
    L = [f(S1, Loc1)],
    S1 == Y,
    var(Loc1), Loc1 \== Y,
    Loc1 = bound,
    S1 \== bound, Y \== bound.
user:gwb_link2_ok_meta :-
    call(bagof(f(S, Local), user:gwb_link2(S, Y, W, Local), L)),
    W == k,
    L = [f(S1, L1), f(S2, L2)],
    S1 == Y, S2 == Y, S1 == S2,
    var(L1), var(L2), L1 \== L2, L1 \== Y, L2 \== Y,
    L1 = bound,
    L2 \== bound,
    Y \== bound.
user:gwb_link2_ok_comp :-
    bagof(f(S, Local), user:gwb_link2(S, Y, W, Local), L),
    W == k,
    L = [f(S1, L1), f(S2, L2)],
    S1 == Y, S2 == Y,
    var(L1), var(L2), L1 \== L2, L1 \== Y,
    L1 = bound,
    L2 \== bound,
    Y \== bound.
user:gwb_link2_set_order_meta :-
    call(setof(f(S, Local), user:gwb_link2(S, Y, W, Local), L)),
    W == k,
    L = [f(S1, L1), f(S2, L2)],
    S1 == Y, S2 == Y, L1 \== L2,
    compare(C, L1, L2),
    C == (<).
user:gwb_link2_set_order_comp :-
    setof(f(S, Local), user:gwb_link2(S, Y, W, Local), L),
    W == k,
    L = [f(S1, L1), f(S2, L2)],
    S1 == Y, S2 == Y, L1 \== L2,
    compare(C, L1, L2),
    C == (<).
user:gwb_groups2_ok :-
    findall(W-L, bagof(A-B, user:gwb_g2(W, A, B), L), Gs),
    Gs = [a-La, b-Lb],
    La = [P-Q, R-S],
    Lb = [P2-Q2, R2-S2],
    P == Q, R == S, P2 == Q2, R2 == S2,
    P \== R, P2 \== R2,
    P \== P2, P \== R2, R \== P2,
    P = bound,
    Q == bound,
    var(R), var(S), var(P2), var(R2),
    R \== P.

user:gwb_print_mixwl_set_meta :-
    findall(W-L, call(setof(f(X,T), user:gwb_mix_ba(W,X,T), L)), Gs),
    write(Gs), nl.
user:gwb_print_mixwl_set_comp :-
    findall(W-L, setof(f(X,T), user:gwb_mix_ba(W,X,T), L), Gs),
    write(Gs), nl.
user:gwb_print_mixwl_bag_meta :-
    findall(W-L, call(bagof(f(X,T), user:gwb_mix_ba(W,X,T), L)), Gs),
    write(Gs), nl.
user:gwb_print_mixwl_set_rev_meta :-
    findall(W-L, call(setof(f(X,T), user:gwb_mix_ab(W,X,T), L)), Gs),
    write(Gs), nl.
user:gwb_print_mixwl_set_rev_comp :-
    findall(W-L, setof(f(X,T), user:gwb_mix_ab(W,X,T), L), Gs),
    write(Gs), nl.
user:gwb_print_mixwl_bag_rev_meta :-
    findall(W-L, call(bagof(f(X,T), user:gwb_mix_ab(W,X,T), L)), Gs),
    write(Gs), nl.
user:gwb_print_life_bag :-
    findall(W-L, bagof(Tmpl, user:gwb_life(W, Tmpl), L), Gs),
    write(Gs), nl.
% Inlined witnessed goal that calls the deterministic helper gwb_link/2.
% A clause-local bagof of the same conjunction returns no answers on this
% runtime, so the supported call is the inlined goal.
user:gwb_print_link_goal :-
    findall(W-L, bagof(X, (user:gwb_link(W, k), user:gwb_mix_ba(W, X, T)), L), Gs),
    write(Gs), nl.
user:gwb_print_call_wrap_mix :-
    findall(W-L, user:gwb_call_wrap_mix(W, L), Gs),
    write(Gs), nl.

% After the aggregate, allocate and bind a fresh variable. The compound
% witnesses and the template variables that share with them stay independent.
user:gwb_life_after_bind :-
    findall(W-L, bagof(Tmpl, user:gwb_life(W, Tmpl), L), Gs),
    Gs = [g(a, XA)-[f(TA, LA)], g(b, XB)-[f(TB, LB)]],
    XA == TA,
    XB == TB,
    var(LA), var(LB),
    LA \== LB,
    XA \== XB,
    LA \== XA,
    LB \== XB,
    copy_term(slot(_), slot(Fresh)),
    var(Fresh),
    Fresh = unrelated,
    Fresh == unrelated,
    XA \== Fresh,
    XB \== Fresh,
    LA \== Fresh,
    LB \== Fresh,
    var(XA), var(LA), var(XB), var(LB),
    LA = bound,
    XA \== bound,
    var(XA),
    var(LB), var(XB),
    LB \== bound,
    XB \== bound.

user:gwb_struct_eq_meta :-
    findall(L, call(bagof(A-A, user:gwb_mix_ba(_W, A, _), L)), Groups),
    Groups = [L1, L2],
    L1 = [P],
    L2 = [R],
    P == P,
    R == R,
    P \== R,
    \+ P == R.
user:gwb_struct_eq_comp :-
    findall(L, bagof(A-A, user:gwb_mix_ba(_W, A, _), L), Groups),
    Groups = [L1, L2],
    L1 = [P],
    L2 = [R],
    P == P,
    R == R,
    P \== R,
    \+ P == R.
user:gwb_mixwl_share_meta :-
    call(setof(f(X,T), user:gwb_mix_ba(W,X,T), L)),
    L = [f(X1, a), f(X2, b)],
    X1 == W,
    X2 \== W,
    X1 \== X2.

witnessed_bagof_preds([
    user:gwb_link/2, user:gwb_p/3, user:gwb_q/2, user:gwb_r/4,
    user:gwb_s/3, user:gwb_n/4, user:gwb_g/3, user:gwb_dup/2, user:gwb_nest/1,
    user:gwb_nest_w/2,
    user:gwb_print_meta_free_bag/0, user:gwb_print_compiled_free_bag/0,
    user:gwb_print_meta_bound_bag/0, user:gwb_print_compiled_bound_bag/0,
    user:gwb_print_meta_free_set/0, user:gwb_print_compiled_free_set/0,
    user:gwb_print_meta_bound_set/0, user:gwb_print_compiled_bound_set/0,
    user:gwb_print_tag_bag/0, user:gwb_print_tag_set/0,
    user:gwb_print_tag_compiled_bag/0, user:gwb_print_tag_compiled_set/0,
    user:gwb_print_two_bag/0, user:gwb_print_two_set/0,
    user:gwb_print_two_compiled_bag/0, user:gwb_print_two_compiled_set/0,
    user:gwb_print_nest_meta/0, user:gwb_print_nest_compiled/0,
    user:gwb_print_many_bag/0, user:gwb_print_many_set/0,
    user:gwb_print_dup_bag/0, user:gwb_print_dup_set/0,
    user:gwb_print_groups_bag/0, user:gwb_print_groups_set/0,
    user:gwb_print_witness_bag/0, user:gwb_print_witness_set/0,
    user:gwb_free_bag_ok/0, user:gwb_free_set_ok/0,
    user:gwb_compiled_free_bag_ok/0, user:gwb_compiled_free_set_ok/0,
    user:gwb_bound_bag_ok/0, user:gwb_compiled_bound_bag_ok/0,
    user:gwb_bound_set_ok/0, user:gwb_compiled_bound_set_ok/0,
    user:gwb_share_ok/0, user:gwb_distinct_ok/0, user:gwb_bind_ok/0,
    user:gwb_unify_ok/0, user:gwb_two_ok/0, user:gwb_compiled_two_ok/0,
    user:gwb_nest_ok/0,
    user:gwb_dup_bag_ok/0, user:gwb_dup_set_ok/0,
    user:gwb_witness_bag_ok/0, user:gwb_witness_set_ok/0,
    user:gwb_compiled_witness_bag_ok/0, user:gwb_compiled_witness_set_ok/0,
    user:gwb_eq_locals/0,
    user:gwb_vt_ba/3, user:gwb_vt_ab/3, user:gwb_vt12/3,
    user:gwb_two_tag/4, user:gwb_g2/3, user:gwb_link2/4,
    user:gwb_print_vt_ba_bag_meta/0, user:gwb_print_vt_ba_set_meta/0,
    user:gwb_print_vt_ba_bag_comp/0, user:gwb_print_vt_ba_set_comp/0,
    user:gwb_print_vt_ab_bag_meta/0, user:gwb_print_vt_ab_set_meta/0,
    user:gwb_print_vt_ab_bag_comp/0, user:gwb_print_vt_ab_set_comp/0,
    user:gwb_print_vt12_bag_meta/0, user:gwb_print_vt12_set_meta/0,
    user:gwb_print_vt12_bag_comp/0, user:gwb_print_vt12_set_comp/0,
    user:gwb_print_two_tag_bag_meta/0, user:gwb_print_two_tag_set_meta/0,
    user:gwb_print_two_tag_bag_comp/0, user:gwb_print_two_tag_set_comp/0,
    user:gwb_print_mix_bag_meta/0, user:gwb_print_mix_set_meta/0,
    user:gwb_print_mix_bag_comp/0, user:gwb_print_mix_set_comp/0,
    user:gwb_print_link2_bag_meta/0, user:gwb_print_link2_set_meta/0,
    user:gwb_print_link2_bag_comp/0, user:gwb_print_link2_set_comp/0,
    user:gwb_print_groups2_bag/0, user:gwb_print_groups2_set/0,
    user:gwb_vt_ba_set_order_meta/0, user:gwb_vt_ba_set_order_comp/0,
    user:gwb_vt_ab_set_order_meta/0, user:gwb_vt_ab_set_order_comp/0,
    user:gwb_vt12_set_order_comp/0,
    user:gwb_two_tag_order_meta/0, user:gwb_two_tag_order_comp/0,
    user:gwb_mix_ok_meta/0, user:gwb_mix_ok_comp/0,
    user:gwb_link2_ok_meta/0, user:gwb_link2_ok_comp/0,
    user:gwb_link2_set_order_meta/0, user:gwb_link2_set_order_comp/0,
    user:gwb_groups2_ok/0,
    user:gwb_mix_ba/3, user:gwb_mix_ab/3, user:gwb_life/2,
    user:gwb_wrap_mix/2, user:gwb_call_wrap_mix/2,
    user:gwb_print_mixwl_set_meta/0, user:gwb_print_mixwl_set_comp/0,
    user:gwb_print_mixwl_bag_meta/0,
    user:gwb_print_mixwl_set_rev_meta/0, user:gwb_print_mixwl_set_rev_comp/0,
    user:gwb_print_mixwl_bag_rev_meta/0,
    user:gwb_print_life_bag/0, user:gwb_print_link_goal/0, user:gwb_print_call_wrap_mix/0,
    user:gwb_life_after_bind/0,
    user:gwb_struct_eq_meta/0, user:gwb_struct_eq_comp/0,
    user:gwb_mixwl_share_meta/0
]).

sel_callee_preds([gwb_link/2, gwb_p/3, gwb_q/2, gwb_r/4, gwb_s/3, gwb_n/4, gwb_g/3, gwb_dup/2, gwb_nest/1, gwb_nest_w/2, gwb_vt_ba/3, gwb_vt_ab/3, gwb_vt12/3, gwb_two_tag/4, gwb_g2/3, gwb_link2/4, gwb_mix_ba/3, gwb_mix_ab/3, gwb_life/2]).

sel_caller_preds([
    gwb_print_meta_free_bag/0, gwb_print_compiled_free_bag/0,
    gwb_print_meta_bound_bag/0, gwb_print_compiled_bound_bag/0,
    gwb_print_meta_free_set/0, gwb_print_compiled_free_set/0,
    gwb_print_meta_bound_set/0, gwb_print_compiled_bound_set/0,
    gwb_print_tag_bag/0, gwb_print_tag_set/0,
    gwb_print_tag_compiled_bag/0, gwb_print_tag_compiled_set/0,
    gwb_print_two_bag/0, gwb_print_two_set/0,
    gwb_print_two_compiled_bag/0, gwb_print_two_compiled_set/0,
    gwb_print_nest_meta/0, gwb_print_nest_compiled/0,
    gwb_print_many_bag/0, gwb_print_many_set/0,
    gwb_print_dup_bag/0, gwb_print_dup_set/0,
    gwb_print_groups_bag/0, gwb_print_groups_set/0,
    gwb_print_witness_bag/0, gwb_print_witness_set/0,
    gwb_free_bag_ok/0, gwb_free_set_ok/0,
    gwb_compiled_free_bag_ok/0, gwb_compiled_free_set_ok/0,
    gwb_bound_bag_ok/0, gwb_compiled_bound_bag_ok/0,
    gwb_bound_set_ok/0, gwb_compiled_bound_set_ok/0,
    gwb_share_ok/0, gwb_distinct_ok/0, gwb_bind_ok/0,
    gwb_unify_ok/0, gwb_two_ok/0, gwb_compiled_two_ok/0, gwb_nest_ok/0,
    gwb_dup_bag_ok/0, gwb_dup_set_ok/0,
    gwb_witness_bag_ok/0, gwb_witness_set_ok/0,
    gwb_compiled_witness_bag_ok/0, gwb_compiled_witness_set_ok/0,
    gwb_eq_locals/0,
    gwb_print_vt_ba_bag_meta/0, gwb_print_vt_ba_set_meta/0,
    gwb_print_vt_ba_bag_comp/0, gwb_print_vt_ba_set_comp/0,
    gwb_print_vt_ab_bag_meta/0, gwb_print_vt_ab_set_meta/0,
    gwb_print_vt_ab_bag_comp/0, gwb_print_vt_ab_set_comp/0,
    gwb_print_vt12_bag_meta/0, gwb_print_vt12_set_meta/0,
    gwb_print_vt12_bag_comp/0, gwb_print_vt12_set_comp/0,
    gwb_print_two_tag_bag_meta/0, gwb_print_two_tag_set_meta/0,
    gwb_print_two_tag_bag_comp/0, gwb_print_two_tag_set_comp/0,
    gwb_print_mix_bag_meta/0, gwb_print_mix_set_meta/0,
    gwb_print_mix_bag_comp/0, gwb_print_mix_set_comp/0,
    gwb_print_link2_bag_meta/0, gwb_print_link2_set_meta/0,
    gwb_print_link2_bag_comp/0, gwb_print_link2_set_comp/0,
    gwb_print_groups2_bag/0, gwb_print_groups2_set/0,
    gwb_vt_ba_set_order_meta/0, gwb_vt_ba_set_order_comp/0,
    gwb_vt_ab_set_order_meta/0, gwb_vt_ab_set_order_comp/0,
    gwb_vt12_set_order_comp/0,
    gwb_two_tag_order_meta/0, gwb_two_tag_order_comp/0,
    gwb_mix_ok_meta/0, gwb_mix_ok_comp/0,
    gwb_link2_ok_meta/0, gwb_link2_ok_comp/0,
    gwb_link2_set_order_meta/0, gwb_link2_set_order_comp/0,
    gwb_groups2_ok/0,
    gwb_wrap_mix/2, gwb_call_wrap_mix/2,
    gwb_print_mixwl_set_meta/0, gwb_print_mixwl_set_comp/0,
    gwb_print_mixwl_bag_meta/0,
    gwb_print_mixwl_set_rev_meta/0, gwb_print_mixwl_set_rev_comp/0,
    gwb_print_mixwl_bag_rev_meta/0,
    gwb_print_life_bag/0, gwb_print_link_goal/0, gwb_print_call_wrap_mix/0,
    gwb_life_after_bind/0,
    gwb_struct_eq_meta/0, gwb_struct_eq_comp/0,
    gwb_mixwl_share_meta/0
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

mode_dir(interpreter, 'output/js_wam_witnessed_bagof_interpreter').
mode_dir(functions, 'output/js_wam_witnessed_bagof_functions').
mode_dir(mixed, 'output/js_wam_witnessed_bagof_mixed').
mode_dir(mixed(Callees), 'output/js_wam_witnessed_bagof_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_witnessed_bagof_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    gwb_print_meta_free_bag, gwb_print_compiled_free_bag,
    gwb_print_meta_bound_bag, gwb_print_compiled_bound_bag,
    gwb_print_meta_free_set, gwb_print_compiled_free_set,
    gwb_print_meta_bound_set, gwb_print_compiled_bound_set,
    gwb_print_tag_bag, gwb_print_tag_set,
    gwb_print_tag_compiled_bag, gwb_print_tag_compiled_set,
    gwb_print_two_bag, gwb_print_two_set,
    gwb_print_two_compiled_bag, gwb_print_two_compiled_set,
    gwb_print_nest_meta, gwb_print_nest_compiled,
    gwb_print_many_bag, gwb_print_many_set,
    gwb_print_dup_bag, gwb_print_dup_set,
    gwb_print_groups_bag, gwb_print_groups_set,
    gwb_print_witness_bag, gwb_print_witness_set,
    gwb_print_vt_ba_bag_meta, gwb_print_vt_ba_set_meta,
    gwb_print_vt_ba_bag_comp, gwb_print_vt_ba_set_comp,
    gwb_print_vt_ab_bag_meta, gwb_print_vt_ab_set_meta,
    gwb_print_vt_ab_bag_comp, gwb_print_vt_ab_set_comp,
    gwb_print_vt12_bag_meta, gwb_print_vt12_set_meta,
    gwb_print_vt12_bag_comp, gwb_print_vt12_set_comp,
    gwb_print_two_tag_bag_meta, gwb_print_two_tag_set_meta,
    gwb_print_two_tag_bag_comp, gwb_print_two_tag_set_comp,
    gwb_print_mix_bag_meta, gwb_print_mix_set_meta,
    gwb_print_mix_bag_comp, gwb_print_mix_set_comp,
    gwb_print_link2_bag_meta, gwb_print_link2_set_meta,
    gwb_print_link2_bag_comp, gwb_print_link2_set_comp,
    gwb_print_groups2_bag, gwb_print_groups2_set,
    gwb_print_mixwl_set_meta, gwb_print_mixwl_set_comp,
    gwb_print_mixwl_bag_meta,
    gwb_print_mixwl_set_rev_meta, gwb_print_mixwl_set_rev_comp,
    gwb_print_mixwl_bag_rev_meta,
    gwb_print_life_bag, gwb_print_link_goal, gwb_print_call_wrap_mix
]).

bool_queries([
    gwb_free_bag_ok, gwb_free_set_ok,
    gwb_compiled_free_bag_ok, gwb_compiled_free_set_ok,
    gwb_bound_bag_ok, gwb_compiled_bound_bag_ok,
    gwb_bound_set_ok, gwb_compiled_bound_set_ok,
    gwb_share_ok, gwb_distinct_ok, gwb_bind_ok, gwb_unify_ok,
    gwb_two_ok, gwb_compiled_two_ok, gwb_nest_ok, gwb_dup_bag_ok, gwb_dup_set_ok,
    gwb_witness_bag_ok, gwb_witness_set_ok,
    gwb_compiled_witness_bag_ok, gwb_compiled_witness_set_ok, gwb_eq_locals,
    gwb_vt_ba_set_order_meta, gwb_vt_ba_set_order_comp,
    gwb_vt_ab_set_order_meta, gwb_vt_ab_set_order_comp,
    gwb_vt12_set_order_comp,
    gwb_two_tag_order_meta, gwb_two_tag_order_comp,
    gwb_mix_ok_meta, gwb_mix_ok_comp,
    gwb_link2_ok_meta, gwb_link2_ok_comp,
    gwb_link2_set_order_meta, gwb_link2_set_order_comp,
    gwb_groups2_ok,
    gwb_life_after_bind,
    gwb_struct_eq_meta, gwb_struct_eq_comp,
    gwb_mixwl_share_meta
]).

setup_witnessed_bagof :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    witnessed_bagof_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Args, Exit, Stdout, Stderr) :-
    run_node_env(Dir, Args, [], Exit, Stdout, Stderr).

run_node_env(Dir, Args, Env, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js'|Args],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(Env)]),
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

generated_program(Mode, Text) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js/generated_program.js', Path),
    read_file_to_string(Path, Text, []).

dispatch_lowered(Text, Key) :-
    format(atom(Needle), 'lowered_dispatch["~w"]', [Key]),
    sub_string(Text, _, _, _, Needle).

mode_lowers_link(interpreter, false).
mode_lowers_link(functions, true).
mode_lowers_link(mixed, true).
mode_lowers_link(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_link(mixed(Callers), false) :-
    sel_caller_preds(Callers).

explain_pred(PI, Decision) :-
    compile_predicate_to_wam_text(PI, [], Wam),
    wam_javascript_explain_lower(PI, Wam, Decision).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_link(Mode, ExpectLink),
    (   dispatch_lowered(Text, 'gwb_link/2') -> LinkSel = lowered ; LinkSel = interpreter ),
    (   dispatch_lowered(Text, 'gwb_p/3') -> PSel = lowered ; PSel = interpreter ),
    (   dispatch_lowered(Text, 'gwb_print_meta_free_bag/0') -> MetaSel = lowered ; MetaSel = interpreter ),
    (   dispatch_lowered(Text, 'gwb_print_compiled_free_bag/0') -> CompSel = lowered ; CompSel = interpreter ),
    printers(Preds),
    findall(Pred-Count,
            ( member(Pred, Preds),
              swi_printer_records(Pred, Recs),
              length(Recs, Count)
            ),
            Counts),
    format('witnessed-bagof mode ~w lowering gwb_link=~w gwb_p=~w meta=~w compiled=~w answers ~w~n',
           [Mode, LinkSel, PSel, MetaSel, CompSel, Counts]),
    assertion(PSel == interpreter),
    assertion(MetaSel == interpreter),
    assertion(CompSel == interpreter),
    (   ExpectLink == true
    ->  assertion(LinkSel == lowered)
    ;   assertion(LinkSel == interpreter)
    ).

test_wam_javascript_witnessed_bagof :-
    run_tests(js_wam_witnessed_bagof).

:- begin_tests(js_wam_witnessed_bagof).

test(gwb_p_is_not_first_solution_lowered) :-
    compile_predicate_to_wam_text(user:gwb_p/3, [], Wam),
    assertion(\+ wam_javascript_lowerable(user:gwb_p/3, Wam, _)),
    explain_pred(user:gwb_p/3, PDec),
    assertion(PDec = fallback(_)),
    explain_pred(user:gwb_link/2, LinkDec),
    assertion(LinkDec = lower(_)).

test(compile_all_modes, [setup(setup_witnessed_bagof)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection_and_answer_counts, [setup(setup_witnessed_bagof)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi_sharing, [setup(setup_witnessed_bagof)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_identity_probes_match_swi, [setup(setup_witnessed_bagof)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(selective_dispatch_call_counts, [setup(setup_witnessed_bagof)]) :-
    sel_callee_preds(Callees),
    sel_caller_preds(Callers),
    check_selective_dispatch(mixed(Callees), callee),
    check_selective_dispatch(mixed(Callers), caller).

check_selective_dispatch(Mode, Direction) :-
    mode_dir(Mode, Dir),
    generated_program(Mode, Text),
    profile_query(Dir, 'gwb_print_link_goal/0', GoalRows, GoalProf),
    profile_query(Dir, 'gwb_print_call_wrap_mix/0', CallerRows, CallerProf),
    swi_printer_records(gwb_print_link_goal, SwiGoal),
    swi_printer_records(gwb_print_call_wrap_mix, SwiCaller),
    records_share_patterns(GoalRows, GoalPats),
    records_share_patterns(CallerRows, CallerPats),
    records_share_patterns(SwiGoal, SwiGoalPats),
    records_share_patterns(SwiCaller, SwiCallerPats),
    assertion(GoalPats == SwiGoalPats),
    assertion(CallerPats == SwiCallerPats),
    profile_calls(GoalProf, 'gwb_link/2', LinkCalls, LinkLowered),
    profile_calls(GoalProf, 'gwb_mix_ba/3', MixCalls, MixLowered),
    profile_calls(CallerProf, 'gwb_call_wrap_mix/2', CallerCalls, CallerLowered),
    profile_calls(CallerProf, 'gwb_mix_ba/3', CallerMixCalls, CallerMixLowered),
    (   dispatch_lowered(Text, 'gwb_wrap_mix/2')
    ->  WrapEmitted = true
    ;   WrapEmitted = false
    ),
    format('witnessed-bagof selective ~w link_calls=~w link_lowered=~w mix_calls=~w mix_lowered=~w caller_calls=~w caller_lowered=~w caller_mix_calls=~w caller_mix_lowered=~w wrap_emitted=~w~n',
           [Direction, LinkCalls, LinkLowered, MixCalls, MixLowered,
            CallerCalls, CallerLowered, CallerMixCalls, CallerMixLowered, WrapEmitted]),
    assertion(MixLowered == false),
    assertion(CallerMixLowered == false),
    assertion(\+ dispatch_lowered(Text, 'gwb_wrap_mix/2')),
    (   Direction == callee
    ->  assertion(dispatch_lowered(Text, 'gwb_link/2')),
        assertion(LinkCalls > 0),
        assertion(LinkLowered == true),
        assertion(\+ dispatch_lowered(Text, 'gwb_call_wrap_mix/2')),
        assertion(CallerLowered == false)
    ;   Direction == caller
    ->  assertion(\+ dispatch_lowered(Text, 'gwb_link/2')),
        assertion(LinkLowered == false),
        assertion(dispatch_lowered(Text, 'gwb_call_wrap_mix/2')),
        assertion(CallerCalls > 0),
        assertion(CallerLowered == true),
        assertion(CallerMixCalls > 0)
    ).

profile_query(Dir, Key, Records, Prof) :-
    run_node_env(Dir, [Key], ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    must_cli_stdout_records(Stdout, Records, true),
    profile_json(Stderr, Prof).

profile_json(Stderr, Prof) :-
    split_string(Stderr, "\n", "\n", Lines),
    include_json_line(Lines, JsonLines),
    JsonLines = [Json|_],
    atom_json_dict(Json, Prof, []).

include_json_line(Lines, JsonLines) :-
    include(is_json_object_line, Lines, JsonLines).

is_json_object_line(Line) :-
    string_concat("{", _, Line).

profile_calls(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    (   once((member(Row, Prof.predicates),
             row_pred_string(Row.pred, PredStr)))
    ->  Calls = Row.calls,
        (   Row.lowered == true
        ->  Lowered = true
        ;   Lowered = false
        )
    ;   Calls = 0,
        Lowered = false
    ).

row_pred_string(Pred, Pred) :-
    string(Pred),
    !.
row_pred_string(Pred, Str) :-
    atom_string(Pred, Str).

test(swi_expected_identity) :-
    assertion(once(user:gwb_free_bag_ok)),
    assertion(once(user:gwb_free_set_ok)),
    assertion(once(user:gwb_compiled_free_bag_ok)),
    assertion(once(user:gwb_compiled_free_set_ok)),
    assertion(once(user:gwb_bound_bag_ok)),
    assertion(once(user:gwb_compiled_bound_bag_ok)),
    assertion(once(user:gwb_bound_set_ok)),
    assertion(once(user:gwb_compiled_bound_set_ok)),
    assertion(once(user:gwb_share_ok)),
    assertion(once(user:gwb_distinct_ok)),
    assertion(once(user:gwb_bind_ok)),
    assertion(once(user:gwb_unify_ok)),
    assertion(once(user:gwb_two_ok)),
    assertion(once(user:gwb_compiled_two_ok)),
    assertion(once(user:gwb_nest_ok)),
    assertion(once(user:gwb_dup_bag_ok)),
    assertion(once(user:gwb_dup_set_ok)),
    assertion(once(user:gwb_witness_bag_ok)),
    assertion(once(user:gwb_witness_set_ok)),
    assertion(once(user:gwb_compiled_witness_bag_ok)),
    assertion(once(user:gwb_compiled_witness_set_ok)),
    assertion(once(user:gwb_eq_locals)),
    assertion(once(user:gwb_vt_ba_set_order_meta)),
    assertion(once(user:gwb_vt_ba_set_order_comp)),
    assertion(once(user:gwb_vt_ab_set_order_meta)),
    assertion(once(user:gwb_vt_ab_set_order_comp)),
    assertion(once(user:gwb_vt12_set_order_comp)),
    assertion(once(user:gwb_two_tag_order_meta)),
    assertion(once(user:gwb_two_tag_order_comp)),
    assertion(once(user:gwb_mix_ok_meta)),
    assertion(once(user:gwb_mix_ok_comp)),
    assertion(once(user:gwb_link2_ok_meta)),
    assertion(once(user:gwb_link2_ok_comp)),
    assertion(once(user:gwb_link2_set_order_meta)),
    assertion(once(user:gwb_link2_set_order_comp)),
    assertion(once(user:gwb_groups2_ok)),
    assertion(once(user:gwb_life_after_bind)),
    assertion(once(user:gwb_struct_eq_meta)),
    assertion(once(user:gwb_struct_eq_comp)),
    assertion(once(user:gwb_mixwl_share_meta)).

:- end_tests(js_wam_witnessed_bagof).

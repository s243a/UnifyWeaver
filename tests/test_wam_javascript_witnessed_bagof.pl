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
:- dynamic user:gwb_anon/2.
:- dynamic user:gwb_slot/1.
:- dynamic user:gwb_helper/3.
:- dynamic user:gwb_wrap_helper/2.
:- dynamic user:gwb_call_wrap_helper/2.
:- dynamic user:gwb_print_mixwl_bag_comp/0.
:- dynamic user:gwb_print_mixwl_bag_rev_comp/0.
:- dynamic user:gwb_print_helper_bag/0.
:- dynamic user:gwb_print_call_wrap_helper/0.
:- dynamic user:gwb_life_after_bind_meta/0.
:- dynamic user:gwb_life_after_bind_comp/0.
:- dynamic user:gwb_life_groups_meta/0.
:- dynamic user:gwb_life_groups_comp/0.
:- dynamic user:gwb_life_roll_meta/0.
:- dynamic user:gwb_life_roll_comp/0.
:- dynamic user:gwb_life_force_meta/0.
:- dynamic user:gwb_life_force_comp/0.
:- dynamic user:gwb_mixwl_share_comp/0.
:- dynamic user:gwb_mixwl_share_rev_meta/0.
:- dynamic user:gwb_mixwl_share_rev_comp/0.
:- dynamic user:gwb_mixwl_bag_share_meta/0.
:- dynamic user:gwb_mixwl_bag_share_comp/0.
:- dynamic user:gwb_helper_share_meta/0.
:- dynamic user:gwb_helper_share_comp/0.
:- dynamic user:gwb_mix_share_ok/2.
:- dynamic user:gwb_helper_share_ok/2.
:- dynamic user:gwb_gen_fa/3.
:- dynamic user:gwb_gen_v/3.
:- dynamic user:gwb_gen_fa_then_v/2.
:- dynamic user:gwb_gen_v_then_fa/2.
:- dynamic user:gwb_gen_swap_fa_first/2.
:- dynamic user:gwb_gen_swap_v_first/2.
:- dynamic user:gwb_mixorig_share/2.
:- dynamic user:gwb_fa_witness/1.
:- dynamic user:gwb_fa_share_ok/4.
:- dynamic user:gwb_mix_bb/3.
:- dynamic user:gwb_mix_aa/3.
:- dynamic user:gwb_alloc_bind8/2.
:- dynamic user:gwb_life_group_meta/2.
:- dynamic user:gwb_life_group_comp/2.
:- dynamic user:gwb_mixorig_fa_meta/0.
:- dynamic user:gwb_mixorig_fa_comp/0.
:- dynamic user:gwb_mixorig_named_meta/0.
:- dynamic user:gwb_mixorig_named_comp/0.
:- dynamic user:gwb_print_mixorig_fa_bag_meta/0.
:- dynamic user:gwb_print_mixorig_fa_bag_comp/0.
:- dynamic user:gwb_print_mixorig_named_bag_meta/0.
:- dynamic user:gwb_print_mixorig_named_bag_comp/0.
:- dynamic user:gwb_mixorig_swap_meta/0.
:- dynamic user:gwb_mixorig_swap_comp/0.
:- dynamic user:gwb_mixorig_set_fa_meta/0.
:- dynamic user:gwb_mixorig_set_fa_comp/0.
:- dynamic user:gwb_fa_set_ba_meta/0.
:- dynamic user:gwb_fa_set_ba_comp/0.
:- dynamic user:gwb_fa_set_ab_meta/0.
:- dynamic user:gwb_fa_set_ab_comp/0.
:- dynamic user:gwb_fa_set_bb_meta/0.
:- dynamic user:gwb_fa_set_bb_comp/0.
:- dynamic user:gwb_fa_set_aa_meta/0.
:- dynamic user:gwb_fa_set_aa_comp/0.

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
% Same two rows with the tags swapped: shared row b, local row a.
user:gwb_mix_bb(W, W, b).
user:gwb_mix_bb(_, _, a).
user:gwb_mix_aa(_, _, a).
user:gwb_mix_aa(W, W, b).
% Compound witness shares X with the template; L stays a fresh local.
user:gwb_life(g(a, X), f(X, L)) :- var(L).
user:gwb_life(g(b, X), f(X, L)) :- var(L).
% Build the compound inside the goal. W is the only goal witness.
% arg/3 keeps the findall FA name. functor/3 supplies a named V.
% Unifying a findall result with an existing unbound keeps the outer
% name and is not an FA witness.
user:gwb_gen_fa(Tag, W, f(X, t)) :-
    findall(keep(Z), true, [Keep]),
    arg(1, Keep, X),
    W = g(X, Tag).
user:gwb_gen_v(Tag, W, f(X, t)) :-
    functor(Cell, vcell, 1),
    arg(1, Cell, X),
    W = g(X, Tag).
user:gwb_gen_fa_then_v(W, T) :- user:gwb_gen_fa(a, W, T).
user:gwb_gen_fa_then_v(W, T) :- user:gwb_gen_v(b, W, T).
user:gwb_gen_v_then_fa(W, T) :- user:gwb_gen_v(b, W, T).
user:gwb_gen_v_then_fa(W, T) :- user:gwb_gen_fa(a, W, T).
user:gwb_gen_swap_fa_first(W, T) :- user:gwb_gen_fa(b, W, T).
user:gwb_gen_swap_fa_first(W, T) :- user:gwb_gen_v(a, W, T).
user:gwb_gen_swap_v_first(W, T) :- user:gwb_gen_v(a, W, T).
user:gwb_gen_swap_v_first(W, T) :- user:gwb_gen_fa(b, W, T).
% Match the answer in the head. L = [Row] on a meta answer can make the
% row cyclic, and ==/2 then overflows.
user:gwb_mixorig_share(W, [f(ZT, t)]) :-
    arg(1, W, ZW),
    arg(2, W, Tag),
    atom(Tag),
    ZW == ZT,
    var(ZW).
% A findall-produced variable used as the setof witness.
user:gwb_fa_witness(W) :-
    findall(keep(Z), true, [Keep]),
    arg(1, Keep, W).
user:gwb_fa_share_ok(W, [f(X1, A), f(X2, B)], A, B) :-
    X1 == W, X2 \== W, X1 \== X2.
% Clause-local aggregate wrapper. explain_lower reports lower(deterministic),
% but the emitter leaves the execute bagof/3 body interpreted.
user:gwb_wrap_mix(W, L) :-
    bagof(f(X,T), user:gwb_mix_ba(W, X, T), L).
% Caller of that interpreted wrapper. The classifier decides whether the
% caller lowers; this suite does not change the classifier.
user:gwb_call_wrap_mix(W, L) :-
    user:gwb_wrap_mix(W, L).
% Two solutions in one witness group. The anonymous argument leaves the
% template variable free, and A-A records that variable twice in each row.
user:gwb_anon(k, _).
user:gwb_anon(k, _).
user:gwb_slot(_).
% Direct helper: gwb_link/2 runs, W stays a free witness, and Local is a
% template variable that does not occur in the witness.
user:gwb_helper(W, X, Local) :-
    user:gwb_link(W, _K),
    user:gwb_mix_ba(W, X, _T),
    user:gwb_slot(Local).
user:gwb_wrap_helper(W, L) :-
    bagof(f(X, Local), user:gwb_helper(W, X, Local), L).
user:gwb_call_wrap_helper(W, L) :-
    user:gwb_wrap_helper(W, L).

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

% Direct printers. An outer findall/3 copies every answer fresh and hides
% the mixed witness/local order.
user:gwb_print_mixwl_set_meta :-
    call(setof(f(X,T), user:gwb_mix_ba(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_mixwl_set_comp :-
    setof(f(X,T), user:gwb_mix_ba(W,X,T), L),
    write(W-L), nl.
user:gwb_print_mixwl_bag_meta :-
    call(bagof(f(X,T), user:gwb_mix_ba(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_mixwl_bag_comp :-
    bagof(f(X,T), user:gwb_mix_ba(W,X,T), L),
    write(W-L), nl.
user:gwb_print_mixwl_set_rev_meta :-
    call(setof(f(X,T), user:gwb_mix_ab(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_mixwl_set_rev_comp :-
    setof(f(X,T), user:gwb_mix_ab(W,X,T), L),
    write(W-L), nl.
user:gwb_print_mixwl_bag_rev_meta :-
    call(bagof(f(X,T), user:gwb_mix_ab(W,X,T), L)),
    write(W-L), nl.
user:gwb_print_mixwl_bag_rev_comp :-
    bagof(f(X,T), user:gwb_mix_ab(W,X,T), L),
    write(W-L), nl.
user:gwb_print_life_bag :-
    findall(W-L, bagof(Tmpl, user:gwb_life(W, Tmpl), L), Gs),
    write(Gs), nl.
% Direct wrapper. W stays free, gwb_link/2 runs, and Local is independent
% of the witness. findall/3 is not used.
user:gwb_print_link_goal :-
    user:gwb_wrap_helper(W, L),
    write(W-L), nl.
user:gwb_print_helper_bag :-
    user:gwb_wrap_helper(W, L),
    write(W-L), nl.
user:gwb_print_call_wrap_mix :-
    findall(W-L, user:gwb_call_wrap_mix(W, L), Gs),
    write(Gs), nl.
user:gwb_print_call_wrap_helper :-
    user:gwb_call_wrap_helper(W, L),
    write(W-L), nl.

% functor/3 with an unbound first argument allocates each argument.
% arg/3 reads those cells, and binding them must leave the kept witness
% and the independent template local unchanged.
user:gwb_alloc_bind8(XA, LA) :-
    functor(F, slot, 8),
    arg(1, F, A1), arg(2, F, A2), arg(3, F, A3), arg(4, F, A4),
    arg(5, F, A5), arg(6, F, A6), arg(7, F, A7), arg(8, F, A8),
    var(A1), var(A2), var(A3), var(A4),
    var(A5), var(A6), var(A7), var(A8),
    A1 \== A2, A1 \== A3, A1 \== A4, A1 \== A5,
    A1 \== A6, A1 \== A7, A1 \== A8,
    A2 \== A8, A7 \== A8,
    XA \== A1, LA \== A1, XA \== A8, LA \== A8,
    A1 = c1, A2 = c2, A3 = c3, A4 = c4,
    A5 = c5, A6 = c6, A7 = c7, A8 = c8,
    var(XA), var(LA),
    LA = bound,
    XA \== bound,
    var(XA).

user:gwb_life_group_meta(W, L) :-
    arg(2, W, XA),
    L = [Row],
    arg(1, Row, TA),
    arg(2, Row, LA),
    XA == TA,
    var(XA), var(LA),
    user:gwb_alloc_bind8(XA, LA).
user:gwb_life_group_comp(W, L) :-
    W = g(_, XA),
    L = [f(TA, LA)],
    XA == TA,
    var(XA), var(LA),
    user:gwb_alloc_bind8(XA, LA).

% Direct bagof, then functor(F, slot, 8) allocates eight cells and those
% cells are bound. Meta answers are read with arg/3: unifying the meta
% witness with g(_, XA) binds that witness to the tag on base and on
% this head.
user:gwb_life_after_bind_meta :-
    call(bagof(Tmpl, user:gwb_life(W, Tmpl), L)),
    user:gwb_life_group_meta(W, L).
user:gwb_life_after_bind_comp :-
    bagof(Tmpl, user:gwb_life(W, Tmpl), L),
    user:gwb_life_group_comp(W, L).
user:gwb_life_after_bind :-
    user:gwb_life_after_bind_comp.

% Exactly two groups, in tag order a then b. The live check runs on the
% same bagof answer that contributes the collected tag. The collected
% value is only the ground tag. functor/3 on the shared row binds that
% shared variable to the functor name on base and head. L = [Row] on the
% meta answer then overflows printing on base and head. Neither is used
% before the live check.
% arg(1) on this meta witness binds the shared variable to the tag, so
% the tag is read only after the live check. The live check reads the
% shared variable with arg(2) and requires the row f/2.
user:gwb_life_groups_meta :-
    findall(Tag,
            ( call(bagof(Tmpl, user:gwb_life(W, Tmpl), L)),
              user:gwb_life_group_meta(W, L),
              arg(1, W, Tag)
            ),
            [a, b]).
user:gwb_life_groups_comp :-
    findall(Tag,
            ( bagof(Tmpl, user:gwb_life(W, Tmpl), L),
              user:gwb_life_group_comp(W, L),
              W = g(Tag, _)
            ),
            [a, b]).

% functor/3 inside the goal allocates cells that are rolled back before
% the checks.
user:gwb_life_roll_meta :-
    call(bagof(Tmpl, (user:gwb_life(W, Tmpl), functor(_, slot, 8)), L)),
    user:gwb_life_group_meta(W, L).
user:gwb_life_roll_comp :-
    bagof(Tmpl, (user:gwb_life(W, Tmpl), functor(_, slot, 8)), L),
    user:gwb_life_group_comp(W, L).

% Force the goal to fail after allocating, then allocate again and check
% that the later bagof answer is still independent of those bindings.
user:gwb_life_force_meta :-
    \+ ( call(bagof(_, (user:gwb_life(W, _), functor(_, slot, 8)), _)),
         W = never
       ),
    functor(F, slot, 8),
    arg(1, F, C),
    C = rolled,
    call(bagof(Tmpl, user:gwb_life(W2, Tmpl), L2)),
    arg(2, W2, XA),
    L2 = [Row],
    arg(2, Row, LA),
    var(XA), var(LA),
    XA \== C, LA \== C,
    user:gwb_alloc_bind8(XA, LA).
user:gwb_life_force_comp :-
    \+ ( bagof(_, (user:gwb_life(W, _), functor(_, slot, 8)), _),
         W = never
       ),
    functor(F, slot, 8),
    arg(1, F, C),
    C = rolled,
    bagof(Tmpl, user:gwb_life(W2, Tmpl), L2),
    W2 = g(_, XA),
    L2 = [f(TA, LA)],
    XA == TA, var(XA), var(LA),
    XA \== C, LA \== C,
    user:gwb_alloc_bind8(XA, LA).

% Mixed-origin groups. The goal builds each compound, so W is the only
% witness. FA has tag a and the named variable has tag b. SWI, base,
% and this head return a then b, in both encounter orders.
user:gwb_mixorig_fa_meta :-
    findall(Tag-L,
            ( call(bagof(T, user:gwb_gen_fa_then_v(W, T), L)),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).
user:gwb_mixorig_fa_comp :-
    findall(Tag-L,
            ( bagof(T, user:gwb_gen_fa_then_v(W, T), L),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).
user:gwb_mixorig_named_meta :-
    findall(Tag-L,
            ( call(bagof(T, user:gwb_gen_v_then_fa(W, T), L)),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).
user:gwb_mixorig_named_comp :-
    findall(Tag-L,
            ( bagof(T, user:gwb_gen_v_then_fa(W, T), L),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).

% Swap: FA has tag b and the named variable has tag a. SWI returns a
% then b. Base and this head return the FA group first. The pin checks
% both complete shared answers and does not require the SWI order.
user:gwb_mixorig_swap_meta :-
    findall(Tag,
            ( call(bagof(T, user:gwb_gen_swap_fa_first(W, T), L)),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            Tags),
    msort(Tags, [a, b]),
    findall(Tag2,
            ( call(bagof(T2, user:gwb_gen_swap_v_first(W2, T2), L2)),
              user:gwb_mixorig_share(W2, L2),
              arg(2, W2, Tag2)
            ),
            Tags2),
    msort(Tags2, [a, b]).
user:gwb_mixorig_swap_comp :-
    findall(Tag,
            ( bagof(T, user:gwb_gen_swap_fa_first(W, T), L),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            Tags),
    msort(Tags, [a, b]),
    findall(Tag2,
            ( bagof(T2, user:gwb_gen_swap_v_first(W2, T2), L2),
              user:gwb_mixorig_share(W2, L2),
              arg(2, W2, Tag2)
            ),
            Tags2),
    msort(Tags2, [a, b]).

user:gwb_mixorig_set_fa_meta :-
    findall(Tag-L,
            ( call(setof(T, user:gwb_gen_fa_then_v(W, T), L)),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).
user:gwb_mixorig_set_fa_comp :-
    findall(Tag-L,
            ( setof(T, user:gwb_gen_fa_then_v(W, T), L),
              user:gwb_mixorig_share(W, L),
              arg(2, W, Tag)
            ),
            [a-[f(_, t)], b-[f(_, t)]]).

% Genuine FA witness. The shared row sorts before the fresh local for
% both clause orders and both tag assignments.
user:gwb_fa_set_ba_meta :-
    user:gwb_fa_witness(W),
    call(setof(f(X,T), user:gwb_mix_ba(W, X, T), L)),
    user:gwb_fa_share_ok(W, L, a, b).
user:gwb_fa_set_ba_comp :-
    user:gwb_fa_witness(W),
    setof(f(X,T), user:gwb_mix_ba(W, X, T), L),
    user:gwb_fa_share_ok(W, L, a, b).
user:gwb_fa_set_ab_meta :-
    user:gwb_fa_witness(W),
    call(setof(f(X,T), user:gwb_mix_ab(W, X, T), L)),
    user:gwb_fa_share_ok(W, L, a, b).
user:gwb_fa_set_ab_comp :-
    user:gwb_fa_witness(W),
    setof(f(X,T), user:gwb_mix_ab(W, X, T), L),
    user:gwb_fa_share_ok(W, L, a, b).
user:gwb_fa_set_bb_meta :-
    user:gwb_fa_witness(W),
    call(setof(f(X,T), user:gwb_mix_bb(W, X, T), L)),
    user:gwb_fa_share_ok(W, L, b, a).
user:gwb_fa_set_bb_comp :-
    user:gwb_fa_witness(W),
    setof(f(X,T), user:gwb_mix_bb(W, X, T), L),
    user:gwb_fa_share_ok(W, L, b, a).
user:gwb_fa_set_aa_meta :-
    user:gwb_fa_witness(W),
    call(setof(f(X,T), user:gwb_mix_aa(W, X, T), L)),
    user:gwb_fa_share_ok(W, L, b, a).
user:gwb_fa_set_aa_comp :-
    user:gwb_fa_witness(W),
    setof(f(X,T), user:gwb_mix_aa(W, X, T), L),
    user:gwb_fa_share_ok(W, L, b, a).

user:gwb_print_mixorig_fa_bag_meta :-
    findall(W-L, call(bagof(T, user:gwb_gen_fa_then_v(W, T), L)), Gs),
    write(Gs), nl.
user:gwb_print_mixorig_fa_bag_comp :-
    findall(W-L, bagof(T, user:gwb_gen_fa_then_v(W, T), L), Gs),
    write(Gs), nl.
user:gwb_print_mixorig_named_bag_meta :-
    findall(W-L, call(bagof(T, user:gwb_gen_v_then_fa(W, T), L)), Gs),
    write(Gs), nl.
user:gwb_print_mixorig_named_bag_comp :-
    findall(W-L, bagof(T, user:gwb_gen_v_then_fa(W, T), L), Gs),
    write(Gs), nl.

% One group, two rows, template A-A. Each row shares its pair; the two
% rows are not the same variable.
user:gwb_struct_eq_meta :-
    call(bagof(A-A, user:gwb_anon(W, A), L)),
    W == k,
    L = [P, R],
    P = PA-PB, R = RA-RB,
    PA == PB, RA == RB,
    P \== R,
    \+ P == R.
user:gwb_struct_eq_comp :-
    bagof(A-A, user:gwb_anon(W, A), L),
    W == k,
    L = [P, R],
    P = PA-PB, R = RA-RB,
    PA == PB, RA == RB,
    P \== R,
    \+ P == R.

user:gwb_mixwl_share_meta :-
    call(setof(f(X,T), user:gwb_mix_ba(W,X,T), L)),
    L = [f(X1, a), f(X2, b)],
    X1 == W, X2 \== W, X1 \== X2.
% The compiled list-pattern match leaves a cyclic answer in this clause.
% The same order and sharing checks succeed when the answer is passed on.
user:gwb_mixwl_share_comp :-
    setof(f(X,T), user:gwb_mix_ba(W,X,T), L),
    user:gwb_mix_share_ok(W, L).
user:gwb_mixwl_share_rev_comp :-
    setof(f(X,T), user:gwb_mix_ab(W,X,T), L),
    user:gwb_mix_share_ok(W, L).
user:gwb_mixwl_bag_share_comp :-
    bagof(f(X,T), user:gwb_mix_ba(W,X,T), L),
    user:gwb_mix_share_ok(W, L).
% Match the answer in the head. Building the same list in the body and
% unifying it with =/2 leaves a cyclic answer on the compiled setof path.
user:gwb_mix_share_ok(W, [f(X1, a), f(X2, b)]) :-
    X1 == W, X2 \== W, X1 \== X2.
user:gwb_mixwl_share_rev_meta :-
    call(setof(f(X,T), user:gwb_mix_ab(W,X,T), L)),
    L = [f(X1, a), f(X2, b)],
    X1 == W, X2 \== W, X1 \== X2.
user:gwb_mixwl_bag_share_meta :-
    call(bagof(f(X,T), user:gwb_mix_ba(W,X,T), L)),
    L = [f(X1, a), f(X2, b)],
    X1 == W, X2 \== W, X1 \== X2.
user:gwb_helper_share_meta :-
    call(bagof(f(X, Local), user:gwb_helper(W, X, Local), L)),
    user:gwb_helper_share_ok(W, L).
user:gwb_helper_share_ok(W, [f(X1, L1), f(X2, L2)]) :-
    X1 == W, X2 \== W, X1 \== X2,
    var(L1), var(L2), L1 \== L2, L1 \== W, L2 \== W.
user:gwb_helper_share_comp :-
    bagof(f(X, Local), user:gwb_helper(W, X, Local), L),
    L = [f(X1, L1), f(X2, L2)],
    X1 == W, X2 \== W, X1 \== X2,
    var(L1), var(L2), L1 \== L2, L1 \== W, L2 \== W.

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
    user:gwb_anon/2, user:gwb_slot/1, user:gwb_helper/3,
    user:gwb_wrap_mix/2, user:gwb_call_wrap_mix/2,
    user:gwb_wrap_helper/2, user:gwb_call_wrap_helper/2,
    user:gwb_print_mixwl_set_meta/0, user:gwb_print_mixwl_set_comp/0,
    user:gwb_print_mixwl_bag_meta/0, user:gwb_print_mixwl_bag_comp/0,
    user:gwb_print_mixwl_set_rev_meta/0, user:gwb_print_mixwl_set_rev_comp/0,
    user:gwb_print_mixwl_bag_rev_meta/0, user:gwb_print_mixwl_bag_rev_comp/0,
    user:gwb_print_life_bag/0, user:gwb_print_link_goal/0,
    user:gwb_print_call_wrap_mix/0, user:gwb_print_call_wrap_helper/0,
    user:gwb_life_after_bind/0,
    user:gwb_life_after_bind_meta/0, user:gwb_life_after_bind_comp/0,
    user:gwb_life_groups_meta/0, user:gwb_life_groups_comp/0,
    user:gwb_life_roll_meta/0, user:gwb_life_roll_comp/0,
    user:gwb_life_force_meta/0, user:gwb_life_force_comp/0,
    user:gwb_struct_eq_meta/0, user:gwb_struct_eq_comp/0,
    user:gwb_mixwl_share_meta/0, user:gwb_mixwl_share_comp/0,
    user:gwb_mixwl_share_rev_meta/0, user:gwb_mixwl_share_rev_comp/0,
    user:gwb_mixwl_bag_share_meta/0, user:gwb_mixwl_bag_share_comp/0,
    user:gwb_helper_share_meta/0, user:gwb_helper_share_comp/0,
    user:gwb_mix_share_ok/2, user:gwb_helper_share_ok/2,
    user:gwb_gen_fa/3, user:gwb_gen_v/3,
    user:gwb_gen_fa_then_v/2, user:gwb_gen_v_then_fa/2,
    user:gwb_gen_swap_fa_first/2, user:gwb_gen_swap_v_first/2,
    user:gwb_mixorig_share/2, user:gwb_fa_witness/1, user:gwb_fa_share_ok/4,
    user:gwb_mix_bb/3, user:gwb_mix_aa/3,
    user:gwb_alloc_bind8/2, user:gwb_life_group_meta/2, user:gwb_life_group_comp/2,
    user:gwb_mixorig_fa_meta/0, user:gwb_mixorig_fa_comp/0,
    user:gwb_mixorig_named_meta/0, user:gwb_mixorig_named_comp/0,
    user:gwb_mixorig_swap_meta/0, user:gwb_mixorig_swap_comp/0,
    user:gwb_mixorig_set_fa_meta/0, user:gwb_mixorig_set_fa_comp/0,
    user:gwb_fa_set_ba_meta/0, user:gwb_fa_set_ba_comp/0,
    user:gwb_fa_set_ab_meta/0, user:gwb_fa_set_ab_comp/0,
    user:gwb_fa_set_bb_meta/0, user:gwb_fa_set_bb_comp/0,
    user:gwb_fa_set_aa_meta/0, user:gwb_fa_set_aa_comp/0,
    user:gwb_print_mixorig_fa_bag_meta/0, user:gwb_print_mixorig_fa_bag_comp/0,
    user:gwb_print_mixorig_named_bag_meta/0, user:gwb_print_mixorig_named_bag_comp/0
]).

sel_callee_preds([gwb_link/2, gwb_p/3, gwb_q/2, gwb_r/4, gwb_s/3, gwb_n/4, gwb_g/3, gwb_dup/2, gwb_nest/1, gwb_nest_w/2, gwb_vt_ba/3, gwb_vt_ab/3, gwb_vt12/3, gwb_two_tag/4, gwb_g2/3, gwb_link2/4, gwb_mix_ba/3, gwb_mix_ab/3, gwb_life/2, gwb_anon/2, gwb_slot/1, gwb_helper/3]).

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
    gwb_wrap_helper/2, gwb_call_wrap_helper/2,
    gwb_print_mixwl_set_meta/0, gwb_print_mixwl_set_comp/0,
    gwb_print_mixwl_bag_meta/0, gwb_print_mixwl_bag_comp/0,
    gwb_print_mixwl_set_rev_meta/0, gwb_print_mixwl_set_rev_comp/0,
    gwb_print_mixwl_bag_rev_meta/0, gwb_print_mixwl_bag_rev_comp/0,
    gwb_print_life_bag/0, gwb_print_link_goal/0,
    gwb_print_call_wrap_mix/0, gwb_print_call_wrap_helper/0,
    gwb_life_after_bind/0,
    gwb_life_after_bind_meta/0, gwb_life_after_bind_comp/0,
    gwb_life_groups_meta/0, gwb_life_groups_comp/0,
    gwb_life_roll_meta/0, gwb_life_roll_comp/0,
    gwb_life_force_meta/0, gwb_life_force_comp/0,
    gwb_struct_eq_meta/0, gwb_struct_eq_comp/0,
    gwb_mixwl_share_meta/0, gwb_mixwl_share_comp/0,
    gwb_mixwl_share_rev_meta/0, gwb_mixwl_share_rev_comp/0,
    gwb_mixwl_bag_share_meta/0, gwb_mixwl_bag_share_comp/0,
    gwb_helper_share_meta/0, gwb_helper_share_comp/0,
    gwb_mix_share_ok/2, gwb_helper_share_ok/2,
    gwb_gen_fa/3, gwb_gen_v/3,
    gwb_gen_fa_then_v/2, gwb_gen_v_then_fa/2,
    gwb_gen_swap_fa_first/2, gwb_gen_swap_v_first/2,
    gwb_mixorig_share/2, gwb_fa_witness/1, gwb_fa_share_ok/4,
    gwb_mix_bb/3, gwb_mix_aa/3,
    gwb_alloc_bind8/2, gwb_life_group_meta/2, gwb_life_group_comp/2,
    gwb_mixorig_fa_meta/0, gwb_mixorig_fa_comp/0,
    gwb_mixorig_named_meta/0, gwb_mixorig_named_comp/0,
    gwb_mixorig_swap_meta/0, gwb_mixorig_swap_comp/0,
    gwb_mixorig_set_fa_meta/0, gwb_mixorig_set_fa_comp/0,
    gwb_fa_set_ba_meta/0, gwb_fa_set_ba_comp/0,
    gwb_fa_set_ab_meta/0, gwb_fa_set_ab_comp/0,
    gwb_fa_set_bb_meta/0, gwb_fa_set_bb_comp/0,
    gwb_fa_set_aa_meta/0, gwb_fa_set_aa_comp/0,
    gwb_print_mixorig_fa_bag_meta/0, gwb_print_mixorig_fa_bag_comp/0,
    gwb_print_mixorig_named_bag_meta/0, gwb_print_mixorig_named_bag_comp/0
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
    gwb_print_mixwl_bag_meta, gwb_print_mixwl_bag_comp,
    gwb_print_mixwl_set_rev_meta, gwb_print_mixwl_set_rev_comp,
    gwb_print_mixwl_bag_rev_meta, gwb_print_mixwl_bag_rev_comp,
    gwb_print_life_bag, gwb_print_link_goal, gwb_print_call_wrap_helper,
    gwb_print_mixorig_fa_bag_meta, gwb_print_mixorig_fa_bag_comp,
    gwb_print_mixorig_named_bag_meta, gwb_print_mixorig_named_bag_comp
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
    gwb_life_after_bind_meta, gwb_life_after_bind_comp,
    gwb_life_groups_meta, gwb_life_groups_comp,
    gwb_life_roll_meta, gwb_life_roll_comp,
    gwb_life_force_meta, gwb_life_force_comp,
    gwb_struct_eq_meta, gwb_struct_eq_comp,
    gwb_mixwl_share_meta, gwb_mixwl_share_comp,
    gwb_mixwl_share_rev_meta, gwb_mixwl_share_rev_comp,
    gwb_mixwl_bag_share_meta, gwb_mixwl_bag_share_comp,
    gwb_helper_share_meta, gwb_helper_share_comp,
    gwb_mixorig_fa_meta, gwb_mixorig_fa_comp,
    gwb_mixorig_named_meta, gwb_mixorig_named_comp,
    gwb_mixorig_swap_meta, gwb_mixorig_swap_comp,
    gwb_mixorig_set_fa_meta, gwb_mixorig_set_fa_comp,
    gwb_fa_set_ba_meta, gwb_fa_set_ba_comp,
    gwb_fa_set_ab_meta, gwb_fa_set_ab_comp,
    gwb_fa_set_bb_meta, gwb_fa_set_bb_comp,
    gwb_fa_set_aa_meta, gwb_fa_set_aa_comp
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
    % process_create/3 environment(Env) replaces the child environment.
    % Keep PATH so node and its own lookups still resolve.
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

test(functor_slot8_is_builtin_allocation) :-
    compile_predicate_to_wam_text(user:gwb_alloc_bind8/2, [], Wam),
    assertion(sub_string(Wam, _, _, _, "builtin_call functor/3")),
    assertion(sub_string(Wam, _, _, _, "arg")).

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
    profile_query(Dir, 'gwb_print_call_wrap_helper/0', CallerRows, CallerProf),
    swi_printer_records(gwb_print_link_goal, SwiGoal),
    swi_printer_records(gwb_print_call_wrap_helper, SwiCaller),
    records_share_patterns(GoalRows, GoalPats),
    records_share_patterns(CallerRows, CallerPats),
    records_share_patterns(SwiGoal, SwiGoalPats),
    records_share_patterns(SwiCaller, SwiCallerPats),
    assertion(GoalPats == SwiGoalPats),
    assertion(CallerPats == SwiCallerPats),
    profile_calls(GoalProf, 'gwb_link/2', LinkCalls, LinkLowered),
    profile_calls(GoalProf, 'gwb_helper/3', HelperCalls, HelperLowered),
    profile_calls(GoalProf, 'gwb_mix_ba/3', MixCalls, MixLowered),
    profile_calls(CallerProf, 'gwb_call_wrap_helper/2', CallerCalls, CallerLowered),
    profile_calls(CallerProf, 'gwb_link/2', CallerLinkCalls, CallerLinkLowered),
    profile_calls(CallerProf, 'gwb_mix_ba/3', CallerMixCalls, CallerMixLowered),
    (   dispatch_lowered(Text, 'gwb_wrap_helper/2')
    ->  WrapEmitted = true
    ;   WrapEmitted = false
    ),
    format('witnessed-bagof selective ~w link_calls=~w link_lowered=~w helper_calls=~w helper_lowered=~w mix_calls=~w mix_lowered=~w caller_calls=~w caller_lowered=~w caller_link_calls=~w caller_mix_calls=~w caller_mix_lowered=~w wrap_emitted=~w~n',
           [Direction, LinkCalls, LinkLowered, HelperCalls, HelperLowered,
            MixCalls, MixLowered, CallerCalls, CallerLowered, CallerLinkCalls,
            CallerMixCalls, CallerMixLowered, WrapEmitted]),
    assertion(MixLowered == false),
    assertion(CallerMixLowered == false),
    assertion(HelperCalls > 0),
    assertion(LinkCalls > 0),
    assertion(CallerLinkCalls > 0),
    assertion(\+ dispatch_lowered(Text, 'gwb_wrap_helper/2')),
    (   Direction == callee
    ->  assertion(dispatch_lowered(Text, 'gwb_link/2')),
        assertion(LinkLowered == true),
        assertion(\+ dispatch_lowered(Text, 'gwb_call_wrap_helper/2')),
        assertion(CallerLowered == false)
    ;   Direction == caller
    ->  assertion(\+ dispatch_lowered(Text, 'gwb_link/2')),
        assertion(LinkLowered == false),
        % gwb_call_wrap_helper/2 calls gwb_wrap_helper/2, whose bagof/3
        % can yield another witness group. That callee now taints this
        % caller, so selective-caller keeps it on the interpreter.
        assertion(\+ dispatch_lowered(Text, 'gwb_call_wrap_helper/2')),
        assertion(CallerCalls > 0),
        assertion(CallerLowered == false),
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
    assertion(once(user:gwb_life_after_bind_meta)),
    assertion(once(user:gwb_life_after_bind_comp)),
    assertion(once(user:gwb_life_groups_meta)),
    assertion(once(user:gwb_life_groups_comp)),
    assertion(once(user:gwb_life_roll_meta)),
    assertion(once(user:gwb_life_roll_comp)),
    assertion(once(user:gwb_life_force_meta)),
    assertion(once(user:gwb_life_force_comp)),
    assertion(once(user:gwb_struct_eq_meta)),
    assertion(once(user:gwb_struct_eq_comp)),
    assertion(once(user:gwb_mixwl_share_meta)),
    assertion(once(user:gwb_mixwl_share_comp)),
    assertion(once(user:gwb_mixwl_share_rev_meta)),
    assertion(once(user:gwb_mixwl_share_rev_comp)),
    assertion(once(user:gwb_mixwl_bag_share_meta)),
    assertion(once(user:gwb_mixwl_bag_share_comp)),
    assertion(once(user:gwb_helper_share_meta)),
    assertion(once(user:gwb_helper_share_comp)),
    assertion(once(user:gwb_mixorig_fa_meta)),
    assertion(once(user:gwb_mixorig_fa_comp)),
    assertion(once(user:gwb_mixorig_named_meta)),
    assertion(once(user:gwb_mixorig_named_comp)),
    assertion(once(user:gwb_mixorig_swap_meta)),
    assertion(once(user:gwb_mixorig_swap_comp)),
    assertion(once(user:gwb_mixorig_set_fa_meta)),
    assertion(once(user:gwb_mixorig_set_fa_comp)),
    assertion(once(user:gwb_fa_set_ba_meta)),
    assertion(once(user:gwb_fa_set_ba_comp)),
    assertion(once(user:gwb_fa_set_ab_meta)),
    assertion(once(user:gwb_fa_set_ab_comp)),
    assertion(once(user:gwb_fa_set_bb_meta)),
    assertion(once(user:gwb_fa_set_bb_comp)),
    assertion(once(user:gwb_fa_set_aa_meta)),
    assertion(once(user:gwb_fa_set_aa_comp)).

:- end_tests(js_wam_witnessed_bagof).

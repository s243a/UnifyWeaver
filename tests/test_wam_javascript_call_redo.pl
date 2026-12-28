% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% JavaScript WAM call/1 redo: complete ordered answer lists compared
% with SWI-Prolog. Meta-called bagof/3 and setof/3 must yield every
% witness group, in Prolog standard order, with bagof encounter order
% and duplicates preserved. Ordinary nondeterministic call/1, nested
% findall/3, local cuts, and caller choice points after retry are
% covered in interpreter, functions, and mixed emit modes.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_call_redo.pl

:- module(test_wam_javascript_call_redo, [test_wam_javascript_call_redo/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic user:cr_w/2.
:- dynamic user:cr_p/3.
:- dynamic user:cr_nf/2.
:- dynamic user:cr_rep/2.
:- dynamic user:cr_u/2.
:- dynamic user:cr_m/2.
:- dynamic user:cr_c/2.
:- dynamic user:cr_item/1.
:- dynamic user:cr_q/2.
:- dynamic user:cr_nd/1.
:- dynamic user:cr_d/1.
:- dynamic user:cr_type_tag/2.
:- dynamic user:cr_write_typed/1.
:- dynamic user:cr_print_direct_bag/0.
:- dynamic user:cr_print_call_bag/0.
:- dynamic user:cr_print_call_set/0.
:- dynamic user:cr_print_call_multi/0.
:- dynamic user:cr_print_call_rep/0.
:- dynamic user:cr_print_call_nf/0.
:- dynamic user:cr_print_call_caret/0.
:- dynamic user:cr_print_call_unbound/0.
:- dynamic user:cr_print_call_mixu/0.
:- dynamic user:cr_print_call_comp/0.
:- dynamic user:cr_print_call_bag_dup/0.
:- dynamic user:cr_print_call_set_dup/0.
:- dynamic user:cr_print_call_member/0.
:- dynamic user:cr_print_call_member_ground/0.
:- dynamic user:cr_print_call_nd/0.
:- dynamic user:cr_print_call_mod/0.
:- dynamic user:cr_print_call_disj/0.
:- dynamic user:cr_print_var_goal/0.
:- dynamic user:cr_print_call_findall/0.
:- dynamic user:cr_print_findall_call_nd/0.
:- dynamic user:cr_print_findall_call_member/0.
:- dynamic user:cr_print_nest_findall/0.
:- dynamic user:cr_print_call_nest_bag/0.
:- dynamic user:cr_print_call_nest_set/0.
:- dynamic user:cr_print_called_nest_bag/0.
:- dynamic user:cr_print_call_nest_findall/0.
:- dynamic user:cr_print_findall_call_bag/0.
:- dynamic user:cr_print_cut_local/0.
:- dynamic user:cr_print_cut_conj/0.
:- dynamic user:cr_print_caller_cp/0.
:- dynamic user:cr_print_retry_bind/0.
:- dynamic user:cr_print_outer_retry/0.
:- dynamic user:cr_print_disj_fail/0.
:- dynamic user:cr_print_ite_then_fail/0.
:- dynamic user:cr_print_ite_cond_fail/0.
:- dynamic user:cr_print_naf_disj/0.
:- dynamic user:cr_print_cut_discards_disj/0.
:- dynamic user:cr_print_nested_call_cut/0.
:- dynamic user:cr_print_nested_call_cut_fail/0.
:- dynamic user:cr_print_once_ground/0.
:- dynamic user:cr_print_ite_ground_member/0.
:- dynamic user:cr_print_naf_ground_member/0.
:- dynamic user:cr_print_soft_cut/0.
:- dynamic user:cr_print_soft_cut_no_else/0.
:- dynamic user:cr_print_findall_effect_fail/0.
:- dynamic user:cr_print_ite_pending_cond/0.
:- dynamic user:cr_print_disj_pending_fail/0.
:- dynamic user:cr_print_nested_deferred/0.
:- dynamic user:cr_print_nested_deferred_bind/0.
:- dynamic user:cr_print_once_deferred/0.
:- dynamic user:cr_print_naf_deferred/0.
:- dynamic user:cr_print_nested_deferred_caller/0.
:- dynamic user:cr_print_nested_deferred_later/0.
:- dynamic user:cr_print_cond_cut_opaque/0.
:- dynamic user:cr_print_cond_cut_fail_opaque/0.
:- dynamic user:cr_print_soft_cond_cut_fail/0.
:- dynamic user:cr_print_then_cut_transparent/0.
:- dynamic user:cr_print_else_cut_transparent/0.
:- dynamic user:cr_print_nested_call_cut_stack/0.
:- dynamic user:cr_print_once_cut_stack/0.
:- dynamic user:cr_print_soft_retry_cut_stack/0.
:- dynamic user:cr_print_failed_call_cut_stack/0.
:- dynamic user:cr_print_failed_once_cut_stack/0.
:- dynamic user:cr_print_soft_retry_then_cut/0.

call_redo_preds([
    user:cr_w/2, user:cr_p/3, user:cr_nf/2, user:cr_rep/2, user:cr_u/2,
    user:cr_m/2, user:cr_c/2, user:cr_item/1, user:cr_q/2, user:cr_nd/1,
    user:cr_d/1, user:cr_type_tag/2, user:cr_write_typed/1,
    user:cr_print_direct_bag/0, user:cr_print_call_bag/0, user:cr_print_call_set/0,
    user:cr_print_call_multi/0, user:cr_print_call_rep/0, user:cr_print_call_nf/0,
    user:cr_print_call_caret/0, user:cr_print_call_unbound/0,
    user:cr_print_call_mixu/0, user:cr_print_call_comp/0,
    user:cr_print_call_bag_dup/0, user:cr_print_call_set_dup/0,
    user:cr_print_call_member/0, user:cr_print_call_member_ground/0,
    user:cr_print_call_nd/0, user:cr_print_call_mod/0,
    user:cr_print_call_disj/0, user:cr_print_var_goal/0,
    user:cr_print_call_findall/0, user:cr_print_findall_call_nd/0,
    user:cr_print_findall_call_member/0, user:cr_print_nest_findall/0,
    user:cr_print_call_nest_bag/0, user:cr_print_call_nest_set/0,
    user:cr_print_called_nest_bag/0, user:cr_print_call_nest_findall/0,
    user:cr_print_findall_call_bag/0, user:cr_print_cut_local/0,
    user:cr_print_cut_conj/0, user:cr_print_caller_cp/0,
    user:cr_print_retry_bind/0, user:cr_print_outer_retry/0,
    user:cr_print_disj_fail/0, user:cr_print_ite_then_fail/0,
    user:cr_print_ite_cond_fail/0, user:cr_print_naf_disj/0,
    user:cr_print_cut_discards_disj/0, user:cr_print_nested_call_cut/0,
    user:cr_print_nested_call_cut_fail/0, user:cr_print_once_ground/0,
    user:cr_print_ite_ground_member/0, user:cr_print_naf_ground_member/0,
    user:cr_print_soft_cut/0, user:cr_print_soft_cut_no_else/0,
    user:cr_print_findall_effect_fail/0, user:cr_print_ite_pending_cond/0,
    user:cr_print_disj_pending_fail/0,
    user:cr_print_nested_deferred/0, user:cr_print_nested_deferred_bind/0,
    user:cr_print_once_deferred/0, user:cr_print_naf_deferred/0,
    user:cr_print_nested_deferred_caller/0, user:cr_print_nested_deferred_later/0,
    user:cr_print_cond_cut_opaque/0, user:cr_print_cond_cut_fail_opaque/0,
    user:cr_print_soft_cond_cut_fail/0, user:cr_print_then_cut_transparent/0,
    user:cr_print_else_cut_transparent/0,
    user:cr_print_nested_call_cut_stack/0, user:cr_print_once_cut_stack/0,
    user:cr_print_soft_retry_cut_stack/0, user:cr_print_failed_call_cut_stack/0,
    user:cr_print_failed_once_cut_stack/0, user:cr_print_soft_retry_then_cut/0
]).

install_call_redo_program :-
    maplist(retractall,
            [ user:cr_w(_, _), user:cr_p(_, _, _), user:cr_nf(_, _),
              user:cr_rep(_, _), user:cr_u(_, _), user:cr_m(_, _),
              user:cr_c(_, _), user:cr_item(_), user:cr_q(_, _),
              user:cr_nd(_), user:cr_d(_), user:cr_type_tag(_, _),
              user:cr_write_typed(_),
              user:cr_print_direct_bag, user:cr_print_call_bag,
              user:cr_print_call_set, user:cr_print_call_multi,
              user:cr_print_call_rep, user:cr_print_call_nf,
              user:cr_print_call_caret, user:cr_print_call_unbound,
              user:cr_print_call_mixu, user:cr_print_call_comp,
              user:cr_print_call_bag_dup, user:cr_print_call_set_dup,
              user:cr_print_call_member, user:cr_print_call_member_ground,
              user:cr_print_call_nd,
              user:cr_print_call_mod, user:cr_print_call_disj,
              user:cr_print_var_goal, user:cr_print_call_findall,
              user:cr_print_findall_call_nd, user:cr_print_findall_call_member,
              user:cr_print_nest_findall, user:cr_print_call_nest_bag,
              user:cr_print_call_nest_set, user:cr_print_called_nest_bag,
              user:cr_print_call_nest_findall, user:cr_print_findall_call_bag,
              user:cr_print_cut_local, user:cr_print_cut_conj,
              user:cr_print_caller_cp, user:cr_print_retry_bind,
              user:cr_print_outer_retry,
              user:cr_print_disj_fail, user:cr_print_ite_then_fail,
              user:cr_print_ite_cond_fail, user:cr_print_naf_disj,
              user:cr_print_cut_discards_disj, user:cr_print_nested_call_cut,
              user:cr_print_nested_call_cut_fail, user:cr_print_once_ground,
              user:cr_print_ite_ground_member, user:cr_print_naf_ground_member,
              user:cr_print_soft_cut, user:cr_print_soft_cut_no_else,
              user:cr_print_findall_effect_fail, user:cr_print_ite_pending_cond,
              user:cr_print_disj_pending_fail,
              user:cr_print_nested_deferred, user:cr_print_nested_deferred_bind,
              user:cr_print_once_deferred, user:cr_print_naf_deferred,
              user:cr_print_nested_deferred_caller, user:cr_print_nested_deferred_later,
              user:cr_print_cond_cut_opaque, user:cr_print_cond_cut_fail_opaque,
              user:cr_print_soft_cond_cut_fail, user:cr_print_then_cut_transparent,
              user:cr_print_else_cut_transparent,
              user:cr_print_nested_call_cut_stack, user:cr_print_once_cut_stack,
              user:cr_print_soft_retry_cut_stack, user:cr_print_failed_call_cut_stack,
              user:cr_print_failed_once_cut_stack, user:cr_print_soft_retry_then_cut
            ]),
    assertz(user:cr_w(k2, b)),
    assertz(user:cr_w(k1, c)),
    assertz(user:cr_w(k1, a)),
    assertz(user:cr_p(b, 2, x)),
    assertz(user:cr_p(a, 1, y)),
    assertz(user:cr_p(a, 2, z)),
    assertz(user:cr_p(b, 1, w)),
    assertz(user:cr_nf(2, a)),
    assertz(user:cr_nf(2.0, b)),
    assertz(user:cr_rep(k, 3)),
    assertz(user:cr_rep(j, 2)),
    assertz(user:cr_rep(k, 1)),
    assertz(user:cr_rep(k, 3)),
    assertz(user:cr_u(1, _)),
    assertz(user:cr_u(2, _)),
    assertz(user:cr_u(3, _)),
    assertz(user:cr_m(a, 1)),
    assertz(user:cr_m(_, 2)),
    assertz(user:cr_m(b, 3)),
    assertz(user:cr_c(h, 5)),
    assertz(user:cr_c(f(b), 1)),
    assertz(user:cr_c(g(a), 2)),
    assertz(user:cr_c(f(a), 3)),
    assertz(user:cr_item(a)),
    assertz(user:cr_item(b)),
    assertz(user:cr_item(c)),
    assertz(user:cr_q(a, 2)),
    assertz(user:cr_q(b, 1)),
    assertz(user:cr_q(c, 2)),
    assertz(user:cr_nd(1)),
    assertz(user:cr_nd(2)),
    assertz(user:cr_nd(3)),
    assertz(user:cr_d(a)),
    assertz(user:cr_d(b)),
    assertz((user:cr_type_tag(K, int) :- integer(K))),
    assertz((user:cr_type_tag(K, float) :- float(K))),
    assertz((user:cr_write_typed(L) :-
        findall(Tag, ( member(X, L), user:cr_type_tag(X, Tag) ), Tags),
        write(Tags))),
    assertz((user:cr_print_direct_bag :-
        bagof(X, user:cr_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:cr_print_direct_bag),
    assertz((user:cr_print_call_bag :-
        call(bagof(X, user:cr_w(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_bag),
    assertz((user:cr_print_call_set :-
        call(setof(X, user:cr_w(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_set),
    assertz((user:cr_print_call_multi :-
        call(bagof(X, user:cr_p(A, B, X), L)), write(A-B-L), nl, fail)),
    assertz(user:cr_print_call_multi),
    assertz((user:cr_print_call_rep :-
        call(bagof(V, user:cr_rep(K, V), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_rep),
    assertz((user:cr_print_call_nf :-
        call(bagof(X, user:cr_nf(K, X), L)),
        user:cr_type_tag(K, Tag), write(Tag-L), nl, fail)),
    assertz(user:cr_print_call_nf),
    assertz((user:cr_print_call_caret :-
        call(bagof(X, A^(user:cr_p(A, B, X)), L)), write(B-L), nl, fail)),
    assertz(user:cr_print_call_caret),
    assertz((user:cr_print_call_unbound :-
        call(bagof(N, user:cr_u(N, W), L)),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:cr_print_call_unbound),
    assertz((user:cr_print_call_mixu :-
        call(bagof(X, user:cr_m(W, X), L)),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:cr_print_call_mixu),
    assertz((user:cr_print_call_comp :-
        call(bagof(X, user:cr_c(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_comp),
    assertz((user:cr_print_call_bag_dup :-
        call(bagof(X, member(X, [2, 2.0, 2]), L)),
        user:cr_write_typed(L), nl)),
    assertz((user:cr_print_call_set_dup :-
        call(setof(X, member(X, [2, 2.0, 2]), L)),
        user:cr_write_typed(L), nl)),
    assertz((user:cr_print_call_member :-
        call(member(X, [1, 2, 3])), write(X), nl, fail)),
    assertz(user:cr_print_call_member),
    % Ground member/2 fails the first candidate and must retry.
    assertz((user:cr_print_call_member_ground :-
        call(member(2, [1, 2, 3])), write(ok), nl)),
    assertz((user:cr_print_call_nd :-
        call(user:cr_nd(X)), write(X), nl, fail)),
    assertz(user:cr_print_call_nd),
    assertz((user:cr_print_call_mod :-
        call(user:cr_nd(X)), write(X), nl, fail)),
    assertz(user:cr_print_call_mod),
    assertz((user:cr_print_call_disj :-
        call((user:cr_d(X) ; X = c)), write(X), nl, fail)),
    assertz(user:cr_print_call_disj),
    assertz((user:cr_print_var_goal :-
        G = member(X, [p, q]), call(G), write(X), nl, fail)),
    assertz(user:cr_print_var_goal),
    assertz((user:cr_print_call_findall :-
        call(findall(X, user:cr_nd(X), L)), write(L), nl)),
    assertz((user:cr_print_findall_call_nd :-
        findall(X, call(user:cr_nd(X)), L), write(L), nl)),
    assertz((user:cr_print_findall_call_member :-
        findall(X, call(member(X, [1, 2, 3])), L), write(L), nl)),
    assertz((user:cr_print_nest_findall :-
        findall(X-L, ( user:cr_item(X), call(findall(Y, user:cr_q(X, Y), L)) ), All),
        write(All), nl)),
    assertz((user:cr_print_call_nest_bag :-
        call(bagof(X, ( user:cr_item(X), bagof(Y, user:cr_q(X, Y), _) ), L)),
        write(L), nl, fail)),
    assertz(user:cr_print_call_nest_bag),
    assertz((user:cr_print_call_nest_set :-
        call(setof(X, ( user:cr_item(X), setof(Y, user:cr_q(X, Y), _) ), L)),
        write(L), nl, fail)),
    assertz(user:cr_print_call_nest_set),
    assertz((user:cr_print_called_nest_bag :-
        bagof(X, ( user:cr_item(X), bagof(Y, user:cr_q(X, Y), _) ), L),
        write(L), nl, fail)),
    assertz(user:cr_print_called_nest_bag),
    assertz((user:cr_print_call_nest_findall :-
        call(bagof(X, ( user:cr_item(X), findall(Y, user:cr_q(X, Y), L) ), Bag)),
        write(L-Bag), nl, fail)),
    assertz(user:cr_print_call_nest_findall),
    assertz((user:cr_print_findall_call_bag :-
        findall(K-L, call(bagof(X, user:cr_w(K, X), L)), All), write(All), nl)),
    assertz((user:cr_print_cut_local :-
        user:cr_nd(X), call(!), write(X), nl, fail)),
    assertz(user:cr_print_cut_local),
    assertz((user:cr_print_cut_conj :-
        call((user:cr_nd(X), !)), write(X), nl, fail)),
    assertz(user:cr_print_cut_conj),
    assertz((user:cr_print_caller_cp :-
        user:cr_d(A), call(member(B, [1, 2])), write(A-B), nl, fail)),
    assertz(user:cr_print_caller_cp),
    assertz((user:cr_print_retry_bind :-
        call(member(X, [a, b])), Y = X, write(Y), nl, fail)),
    assertz(user:cr_print_retry_bind),
    assertz((user:cr_print_outer_retry :-
        user:cr_d(A), call(user:cr_nd(B)), write(A-B), nl, fail)),
    assertz(user:cr_print_outer_retry),
    % A failed left arm must restore bindings and the continuation
    % before the right arm runs.
    assertz((user:cr_print_disj_fail :-
        call(((fail, X=a); X=b)), write(X), nl, fail)),
    assertz(user:cr_print_disj_fail),
    % SWI treats (;)/2 with a left (->)/2 as if-then-else. A succeeding
    % condition whose then-branch fails does not take the else arm.
    assertz((user:cr_print_ite_then_fail :-
        call(((X=a -> fail); X=b)), write(X), nl, fail)),
    assertz(user:cr_print_ite_then_fail),
    assertz((user:cr_print_ite_cond_fail :-
        call(((fail -> X=a); X=b)), write(X), nl, fail)),
    assertz(user:cr_print_ite_cond_fail),
    assertz((user:cr_print_naf_disj :-
        call((\+ member(X, [a, b]); X=c)), write(X), nl, fail)),
    assertz(user:cr_print_naf_disj),
    assertz((user:cr_print_cut_discards_disj :-
        call((member(X, [1, 2]), !, fail ; X=9)), write(X), nl, fail)),
    assertz(user:cr_print_cut_discards_disj),
    assertz((user:cr_print_nested_call_cut :-
        call((member(X, [1, 2]), call(!))), write(X), nl, fail)),
    assertz(user:cr_print_nested_call_cut),
    assertz((user:cr_print_nested_call_cut_fail :-
        call((member(X, [1, 2]), call((!, fail)); X=z)), write(X), nl, fail)),
    assertz(user:cr_print_nested_call_cut_fail),
    assertz((user:cr_print_once_ground :-
        call(once(member(2, [1, 2, 3]))), write(ok), nl)),
    assertz((user:cr_print_ite_ground_member :-
        call((member(2, [1, 2, 3]) -> X=yes ; X=no)), write(X), nl)),
    assertz((user:cr_print_naf_ground_member :-
        call((\+ member(2, [1, 2, 3]), X=yes)), write(X), nl, fail)),
    assertz(user:cr_print_naf_ground_member),
    assertz((user:cr_print_soft_cut :-
        call((member(X, [1, 2]) *-> Y=then ; Y=else)), write(X-Y), nl, fail)),
    assertz(user:cr_print_soft_cut),
    assertz((user:cr_print_soft_cut_no_else :-
        call((true *-> fail ; X=else)), write(X), nl, fail)),
    assertz(user:cr_print_soft_cut_no_else),
    assertz((user:cr_print_findall_effect_fail :-
        call(findall(X, call((write(mark), fail)), L)), write(L), nl)),
    assertz((user:cr_print_ite_pending_cond :-
        call(((true, fail) -> X=then ; X=else)), write(X), nl)),
    assertz((user:cr_print_disj_pending_fail :-
        call(((true, fail); X=b)), write(X), nl, fail)),
    assertz(user:cr_print_disj_pending_fail),
    assertz((user:cr_print_nested_deferred :-
        call((call((true, member(X, [1, 2]))), Y=ok)), write(X-Y), nl, fail)),
    assertz(user:cr_print_nested_deferred),
    assertz((user:cr_print_nested_deferred_bind :-
        call((call((X=a, member(Y, [1, 2]))), Z=ok)), write(X-Y-Z), nl, fail)),
    assertz(user:cr_print_nested_deferred_bind),
    assertz((user:cr_print_once_deferred :-
        call((once((true, member(X, [1, 2]))), Y=ok)), write(X-Y), nl, fail)),
    assertz(user:cr_print_once_deferred),
    assertz((user:cr_print_naf_deferred :-
        call((\+ (true, member(9, [1, 2])), X=ok)), write(X), nl)),
    assertz((user:cr_print_nested_deferred_caller :-
        member(A, [p, q]),
        call((call((true, member(X, [1, 2]))), Y=ok)),
        write(A-X-Y), nl, fail)),
    assertz(user:cr_print_nested_deferred_caller),
    assertz((user:cr_print_nested_deferred_later :-
        call((true, call((true, member(X, [1, 2]))), Y=ok)), write(X-Y), nl, fail)),
    assertz(user:cr_print_nested_deferred_later),
    assertz((user:cr_print_cond_cut_opaque :-
        call((member(X, [1, 2]), (! -> Y=yes ; Y=no))), write(X-Y), nl, fail)),
    assertz(user:cr_print_cond_cut_opaque),
    assertz((user:cr_print_cond_cut_fail_opaque :-
        call((member(X, [1, 2]), ((! , fail) -> Y=yes ; Y=no))), write(X-Y), nl, fail)),
    assertz(user:cr_print_cond_cut_fail_opaque),
    assertz((user:cr_print_soft_cond_cut_fail :-
        call((member(X, [1, 2]), ((! , fail) *-> Y=yes ; Y=no))), write(X-Y), nl, fail)),
    assertz(user:cr_print_soft_cond_cut_fail),
    assertz((user:cr_print_then_cut_transparent :-
        call((member(X, [1, 2]), (true -> ! ; true))), write(X), nl, fail)),
    assertz(user:cr_print_then_cut_transparent),
    assertz((user:cr_print_else_cut_transparent :-
        call((member(X, [1, 2]), (fail -> true ; !))), write(X), nl, fail)),
    assertz(user:cr_print_else_cut_transparent),
    assertz((user:cr_print_nested_call_cut_stack :-
        call((member(X, [1, 2]), call(true), !)), write(X), nl, fail)),
    assertz(user:cr_print_nested_call_cut_stack),
    assertz((user:cr_print_once_cut_stack :-
        call((member(X, [1, 2]), once(true), !)), write(X), nl, fail)),
    assertz(user:cr_print_once_cut_stack),
    assertz((user:cr_print_soft_retry_cut_stack :-
        call((member(X, [1, 2]), (member(Y, [a, b]) *-> true ; fail), Y=b, !)),
        write(X-Y), nl, fail)),
    assertz(user:cr_print_soft_retry_cut_stack),
    assertz((user:cr_print_failed_call_cut_stack :-
        call((member(X, [1, 2]), (call(fail) ; true), !)), write(X), nl, fail)),
    assertz(user:cr_print_failed_call_cut_stack),
    assertz((user:cr_print_failed_once_cut_stack :-
        call((member(X, [1, 2]), (once(fail) ; true), !)), write(X), nl, fail)),
    assertz(user:cr_print_failed_once_cut_stack),
    assertz((user:cr_print_soft_retry_then_cut :-
        call((member(X, [1, 2]), (member(Y, [a, b]) *-> true ; fail), !)),
        write(X-Y), nl, fail)),
    assertz(user:cr_print_soft_retry_then_cut).

setup_call_redo :-
    install_call_redo_program,
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( format(atom(Dir), 'output/js_wam_call_redo_~w', [Mode]),
             compile_mode(Mode, Dir)
           )).

emit_modes([interpreter, functions, mixed]).

run_node(Dir, Key, Exit, Out) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js', Key],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    atomics_to_string([Stdout, Stderr], Out).

answer_lines(Text, Lines) :-
    split_string(Text, "\n", " \t\r", Lines0),
    exclude([L]>>(L == "" ; L == "true" ; L == "false"), Lines0, Lines1),
    exclude(is_reg_dump, Lines1, Lines).

is_reg_dump(Line) :-
    split_string(Line, " ", "", [Reg|_]),
    string_concat("A", _, Reg),
    sub_string(Line, _, _, _, " = ").

swi_printer_stdout(Pred, Stdout) :-
    with_output_to(string(Stdout),
        (   call(user:Pred)
        ->  true
        ;   true
        )).

parse_answer_terms([], []).
parse_answer_terms([Line|Lines], [Term|Terms]) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, []),
    parse_answer_terms(Lines, Terms).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    call_redo_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

check_printer_mode(Mode, Pred) :-
    swi_printer_stdout(Pred, SwiOut),
    answer_lines(SwiOut, SwiLines),
    parse_answer_terms(SwiLines, SwiTerms),
    format(atom(Dir), 'output/js_wam_call_redo_~w', [Mode]),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, KeyStr, Exit, JsOut),
    answer_lines(JsOut, JsLines),
    parse_answer_terms(JsLines, JsTerms),
    assertion(JsTerms == SwiTerms),
    assertion(Exit =:= 0).

check_printer(Pred) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), check_printer_mode(Mode, Pred)).

swi_lines(Pred, Lines) :-
    swi_printer_stdout(Pred, Out),
    answer_lines(Out, Lines).

test_wam_javascript_call_redo :-
    run_tests(js_wam_call_redo).

:- begin_tests(js_wam_call_redo).

test(compile_all_modes, [setup(setup_call_redo)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( format(atom(Dir), 'output/js_wam_call_redo_~w/js/generated_program.js', [Mode]),
             assertion(exists_file(Dir))
           )).

test(direct_and_meta_bagof_setof_groups, [setup(setup_call_redo)]) :-
    check_printer(cr_print_direct_bag),
    check_printer(cr_print_call_bag),
    check_printer(cr_print_call_set),
    swi_lines(cr_print_call_bag, BagLines),
    assertion(BagLines == ["k1-[c,a]", "k2-[b]"]),
    swi_lines(cr_print_call_set, SetLines),
    assertion(SetLines == ["k1-[a,c]", "k2-[b]"]).

test(meta_multi_repeated_caret_compound, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_multi),
    check_printer(cr_print_call_rep),
    check_printer(cr_print_call_caret),
    check_printer(cr_print_call_comp),
    swi_lines(cr_print_call_multi, Multi),
    assertion(Multi == ["a-1-[y]", "a-2-[z]", "b-1-[w]", "b-2-[x]"]),
    swi_lines(cr_print_call_rep, Rep),
    assertion(Rep == ["j-[2]", "k-[3,1,3]"]),
    swi_lines(cr_print_call_caret, Care),
    assertion(Care == ["1-[y,w]", "2-[x,z]"]),
    swi_lines(cr_print_call_comp, Comp),
    assertion(Comp == ["h-[5]", "f(a)-[3]", "f(b)-[1]", "g(a)-[2]"]).

test(meta_unbound_and_int_float, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_unbound),
    check_printer(cr_print_call_mixu),
    check_printer(cr_print_call_nf),
    check_printer(cr_print_call_bag_dup),
    check_printer(cr_print_call_set_dup),
    swi_lines(cr_print_call_unbound, Unb),
    assertion(Unb == ["var-[1,2,3]"]),
    swi_lines(cr_print_call_mixu, Mix),
    assertion(Mix == ["var-[2]", "a-[1]", "b-[3]"]),
    swi_lines(cr_print_call_nf, Nf),
    assertion(Nf == ["float-[b]", "int-[a]"]),
    swi_lines(cr_print_call_bag_dup, BagDup),
    assertion(BagDup == ["[int,float,int]"]),
    swi_lines(cr_print_call_set_dup, SetDup),
    assertion(SetDup == ["[float,int]"]).

test(ordinary_nondet_call, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_member),
    check_printer(cr_print_call_member_ground),
    check_printer(cr_print_call_nd),
    check_printer(cr_print_call_mod),
    check_printer(cr_print_call_disj),
    check_printer(cr_print_var_goal),
    swi_lines(cr_print_call_member, Mem),
    assertion(Mem == ["1", "2", "3"]),
    swi_lines(cr_print_call_member_ground, Ground),
    assertion(Ground == ["ok"]),
    swi_lines(cr_print_call_nd, Nd),
    assertion(Nd == ["1", "2", "3"]),
    swi_lines(cr_print_call_disj, Disj),
    assertion(Disj == ["a", "b", "c"]),
    swi_lines(cr_print_var_goal, VarG),
    assertion(VarG == ["p", "q"]).

test(nested_findall_and_aggregates, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_findall),
    check_printer(cr_print_findall_call_nd),
    check_printer(cr_print_findall_call_member),
    check_printer(cr_print_nest_findall),
    check_printer(cr_print_call_nest_bag),
    check_printer(cr_print_call_nest_set),
    check_printer(cr_print_called_nest_bag),
    check_printer(cr_print_call_nest_findall),
    check_printer(cr_print_findall_call_bag),
    swi_lines(cr_print_call_findall, Find),
    assertion(Find == ["[1,2,3]"]),
    swi_lines(cr_print_findall_call_nd, FindNd),
    assertion(FindNd == ["[1,2,3]"]),
    swi_lines(cr_print_nest_findall, NestF),
    assertion(NestF == ["[a-[2],b-[1],c-[2]]"]),
    swi_lines(cr_print_call_nest_bag, NestBag),
    assertion(NestBag == ["[b]", "[a,c]"]),
    swi_lines(cr_print_call_nest_findall, NestFind),
    assertion(NestFind == ["[1]-[b]", "[2]-[a,c]"]),
    swi_lines(cr_print_findall_call_bag, AllBag),
    assertion(AllBag == ["[k1-[c,a],k2-[b]]"]).

test(local_cuts_and_caller_retry, [setup(setup_call_redo)]) :-
    check_printer(cr_print_cut_local),
    check_printer(cr_print_cut_conj),
    check_printer(cr_print_caller_cp),
    check_printer(cr_print_retry_bind),
    check_printer(cr_print_outer_retry),
    swi_lines(cr_print_cut_local, CutLocal),
    assertion(CutLocal == ["1", "2", "3"]),
    swi_lines(cr_print_cut_conj, CutConj),
    assertion(CutConj == ["1"]),
    swi_lines(cr_print_caller_cp, Caller),
    assertion(Caller == ["a-1", "a-2", "b-1", "b-2"]),
    swi_lines(cr_print_retry_bind, Bind),
    assertion(Bind == ["a", "b"]),
    swi_lines(cr_print_outer_retry, Outer),
    assertion(Outer == ["a-1", "a-2", "a-3", "b-1", "b-2", "b-3"]).

test(failed_branch_restore_and_first_solution, [setup(setup_call_redo)]) :-
    check_printer(cr_print_disj_fail),
    check_printer(cr_print_ite_then_fail),
    check_printer(cr_print_ite_cond_fail),
    check_printer(cr_print_naf_disj),
    check_printer(cr_print_cut_discards_disj),
    check_printer(cr_print_nested_call_cut),
    check_printer(cr_print_nested_call_cut_fail),
    check_printer(cr_print_once_ground),
    check_printer(cr_print_ite_ground_member),
    check_printer(cr_print_naf_ground_member),
    check_printer(cr_print_soft_cut),
    check_printer(cr_print_soft_cut_no_else),
    check_printer(cr_print_ite_pending_cond),
    check_printer(cr_print_disj_pending_fail),
    swi_lines(cr_print_disj_fail, DisjFail),
    assertion(DisjFail == ["b"]),
    swi_lines(cr_print_ite_then_fail, IteThenFail),
    assertion(IteThenFail == []),
    swi_lines(cr_print_ite_cond_fail, IteCondFail),
    assertion(IteCondFail == ["b"]),
    swi_lines(cr_print_naf_disj, NafDisj),
    assertion(NafDisj == ["c"]),
    swi_lines(cr_print_cut_discards_disj, CutDisj),
    assertion(CutDisj == []),
    swi_lines(cr_print_nested_call_cut, NestedCut),
    assertion(NestedCut == ["1", "2"]),
    swi_lines(cr_print_nested_call_cut_fail, NestedCutFail),
    assertion(NestedCutFail == ["z"]),
    swi_lines(cr_print_once_ground, OnceGround),
    assertion(OnceGround == ["ok"]),
    swi_lines(cr_print_ite_ground_member, IteGround),
    assertion(IteGround == ["yes"]),
    swi_lines(cr_print_naf_ground_member, NafGround),
    assertion(NafGround == []),
    swi_lines(cr_print_soft_cut, Soft),
    assertion(Soft == ["1-then", "2-then"]),
    swi_lines(cr_print_soft_cut_no_else, SoftElse),
    assertion(SoftElse == []),
    swi_lines(cr_print_ite_pending_cond, PendingIte),
    assertion(PendingIte == ["else"]),
    swi_lines(cr_print_disj_pending_fail, PendingDisj),
    assertion(PendingDisj == ["b"]).

test(findall_effect_runs_once, [setup(setup_call_redo)]) :-
    swi_printer_stdout(cr_print_findall_effect_fail, SwiOut),
    assertion(sub_string(SwiOut, _, _, _, "mark[]")),
    assertion(\+ sub_string(SwiOut, _, _, _, "markmark")),
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( format(atom(Dir), 'output/js_wam_call_redo_~w', [Mode]),
             run_node(Dir, 'cr_print_findall_effect_fail/0', Exit, JsOut),
             assertion(Exit =:= 0),
             assertion(sub_string(JsOut, _, _, _, "mark[]")),
             assertion(\+ sub_string(JsOut, _, _, _, "markmark")),
             answer_lines(JsOut, JsLines),
             assertion(JsLines == ["mark[]"])
           )).

test(nested_completion_and_condition_cut_scope, [setup(setup_call_redo)]) :-
    check_printer(cr_print_nested_deferred),
    check_printer(cr_print_nested_deferred_bind),
    check_printer(cr_print_once_deferred),
    check_printer(cr_print_naf_deferred),
    check_printer(cr_print_nested_deferred_caller),
    check_printer(cr_print_nested_deferred_later),
    check_printer(cr_print_cond_cut_opaque),
    check_printer(cr_print_cond_cut_fail_opaque),
    check_printer(cr_print_soft_cond_cut_fail),
    check_printer(cr_print_then_cut_transparent),
    check_printer(cr_print_else_cut_transparent),
    swi_lines(cr_print_nested_deferred, Nested),
    assertion(Nested == ["1-ok", "2-ok"]),
    swi_lines(cr_print_nested_deferred_bind, NestedBind),
    assertion(NestedBind == ["a-1-ok", "a-2-ok"]),
    swi_lines(cr_print_once_deferred, OnceDef),
    assertion(OnceDef == ["1-ok"]),
    swi_lines(cr_print_naf_deferred, NafDef),
    assertion(NafDef == ["ok"]),
    swi_lines(cr_print_nested_deferred_caller, CallerNest),
    assertion(CallerNest == ["p-1-ok", "p-2-ok", "q-1-ok", "q-2-ok"]),
    swi_lines(cr_print_nested_deferred_later, LaterNest),
    assertion(LaterNest == ["1-ok", "2-ok"]),
    swi_lines(cr_print_cond_cut_opaque, CondCut),
    assertion(CondCut == ["1-yes", "2-yes"]),
    swi_lines(cr_print_cond_cut_fail_opaque, CondCutFail),
    assertion(CondCutFail == ["1-no", "2-no"]),
    swi_lines(cr_print_soft_cond_cut_fail, SoftCondFail),
    assertion(SoftCondFail == ["1-no", "2-no"]),
    swi_lines(cr_print_then_cut_transparent, ThenCut),
    assertion(ThenCut == ["1"]),
    swi_lines(cr_print_else_cut_transparent, ElseCut),
    assertion(ElseCut == ["1"]).

test(cut_stack_restored_after_nested_scope, [setup(setup_call_redo)]) :-
    check_printer(cr_print_nested_call_cut_stack),
    check_printer(cr_print_once_cut_stack),
    check_printer(cr_print_soft_retry_cut_stack),
    check_printer(cr_print_failed_call_cut_stack),
    check_printer(cr_print_failed_once_cut_stack),
    check_printer(cr_print_soft_retry_then_cut),
    swi_lines(cr_print_nested_call_cut_stack, NestedCut),
    assertion(NestedCut == ["1"]),
    swi_lines(cr_print_once_cut_stack, OnceCut),
    assertion(OnceCut == ["1"]),
    swi_lines(cr_print_soft_retry_cut_stack, SoftRetry),
    assertion(SoftRetry == ["1-b"]),
    swi_lines(cr_print_failed_call_cut_stack, FailedCall),
    assertion(FailedCall == ["1"]),
    swi_lines(cr_print_failed_once_cut_stack, FailedOnce),
    assertion(FailedOnce == ["1"]),
    swi_lines(cr_print_soft_retry_then_cut, SoftThenCut),
    assertion(SoftThenCut == ["1-a"]).

:- end_tests(js_wam_call_redo).

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% JavaScript WAM catch/3 and throw/1. throw/1 copies the ball before
% unwind. catch/3 restores the machine, unifies the catcher with that
% copy, and runs the recovery. Later answers of the goal and of the
% recovery stay reachable, and the handler is live only while that
% goal or recovery is running. Checks use ==/2, \==/2, var/1 and
% unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_catch_throw.pl

:- module(test_wam_javascript_catch_throw,
          [test_wam_javascript_catch_throw/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic modes_ready/0.
:- dynamic user:cx_help/1.
:- dynamic user:cx_throw_atom/0.
:- dynamic user:cx_throw_struct/1.
:- dynamic user:cx_hda_thr/1.
:- dynamic user:cx_atom/0.
:- dynamic user:cx_struct/0.
:- dynamic user:cx_nested/0.
:- dynamic user:cx_list/0.
:- dynamic user:cx_bind/0.
:- dynamic user:cx_roll/0.
:- dynamic user:cx_pre/0.
:- dynamic user:cx_share/0.
:- dynamic user:cx_distinct/0.
:- dynamic user:cx_alias/0.
:- dynamic user:cx_alias_bound/0.
:- dynamic user:cx_mismatch/0.
:- dynamic user:cx_rethrow/0.
:- dynamic user:cx_rethrow_inner/0.
:- dynamic user:cx_recfail/0.
:- dynamic user:cx_recfail_bind/0.
:- dynamic user:cx_meta/0.
:- dynamic user:cx_goal_ok/0.
:- dynamic user:cx_goal_fail/0.
:- dynamic user:cx_naf/0.
:- dynamic user:cx_wrap_low/0.
:- dynamic user:cx_cross/0.
:- dynamic user:cx_inh/0.
:- dynamic user:cx_after_fail/1.
:- dynamic user:cx_miss/0.
:- dynamic user:cx_wrong_id/0.
:- dynamic user:cx_redo_first/0.
:- dynamic user:cx_redo_all/0.
:- dynamic user:cx_help_throw/0.
:- dynamic user:cx_throw_via/0.
:- dynamic user:cx_rec_low/1.
:- dynamic user:cx_choice/1.
:- dynamic user:cx_later/1.
:- dynamic user:cx_two/1.
:- dynamic user:cx_w/2.
:- dynamic user:cx_later_w/2.
:- dynamic user:cx_pred_throw/1.
:- dynamic user:cx_cmp_throw/3.
:- dynamic user:cx_ite/0.
:- dynamic user:cx_once/0.
:- dynamic user:cx_call_ite/0.
:- dynamic user:cx_call_once/0.
:- dynamic user:cx_recfail_pick/1.
:- dynamic user:cx_call_disj/0.
:- dynamic user:cx_call_ite_goal/0.
:- dynamic user:cx_naf_throw/0.
:- dynamic user:cx_ignore_throw/0.
:- dynamic user:cx_include_throw/0.
:- dynamic user:cx_exclude_throw/0.
:- dynamic user:cx_maplist_throw/0.
:- dynamic user:cx_predsort_throw/0.
:- dynamic user:cx_cmp_after/3.
:- dynamic user:cx_predsort_after/0.
:- dynamic user:cx_ite_throw/0.
:- dynamic user:cx_once_throw/0.
:- dynamic user:cx_findall_throw/0.
:- dynamic user:cx_findall_later/0.
:- dynamic user:cx_bagof_throw/0.
:- dynamic user:cx_bagof_later/0.
:- dynamic user:cx_find_comp_throw/0.
:- dynamic user:cx_find_comp_later/0.
:- dynamic user:cx_bag_comp_throw/1.
:- dynamic user:cx_bag_comp_later/1.
:- dynamic user:cx_findall_comp_throw/0.
:- dynamic user:cx_findall_comp_later/0.
:- dynamic user:cx_bagof_comp_throw/0.
:- dynamic user:cx_bagof_comp_later/0.
:- dynamic user:cx_forall_ok/0.
:- dynamic user:cx_forall_gen/0.
:- dynamic user:cx_forall_act/0.
:- dynamic user:cx_forall_gen_src/1.
:- dynamic user:cx_forall_act_src/1.
:- dynamic user:cx_forall_gen_throw/0.
:- dynamic user:cx_forall_act_throw/0.
:- dynamic user:cx_later_clause/0.
:- dynamic user:cx_partial/0.
:- dynamic user:cx_meta_cont/0.
:- dynamic user:cx_meta_alt/0.
:- dynamic user:cx_meta_after/0.
:- dynamic user:cx_meta_cut/0.
:- dynamic user:cx_alts_ok/0.
:- dynamic user:cx_alts_throw/0.
:- dynamic user:cx_run/0.
:- dynamic user:cx_inc_roll/0.
:- dynamic user:cx_exc_roll/0.
:- dynamic user:cx_inc_keep/0.
:- dynamic user:cx_exc_keep/0.
:- dynamic user:cx_bind_then_throw/2.
:- dynamic user:cx_inc_later_bind/0.
:- dynamic user:cx_exc_later_bind/0.
:- dynamic user:cx_inc_backtrack/0.
:- dynamic user:cx_exc_backtrack/0.
:- dynamic user:cx_naf_nobind/0.
:- dynamic user:cx_throw_var/0.
:- dynamic user:cx_throw_var_inner/0.
:- dynamic user:cx_throw_ctx_fresh/0.
:- dynamic user:cx_keep/1.
:- dynamic user:cx_throw_ctx_keep/0.
:- dynamic user:cx_setof_later/0.
:- dynamic user:cx_redo_goal/0.
:- dynamic user:cx_redo_rec/0.
:- dynamic user:cx_redo_rec_all/0.
:- dynamic user:cx_later_throw/0.
:- dynamic user:cx_later_returned/0.
:- dynamic user:cx_redo_mismatch/0.
:- dynamic user:cx_life_outer/0.
:- dynamic user:cx_life_under/0.
:- dynamic user:cx_life_same/0.
:- dynamic user:cx_cut_redo/0.
:- dynamic user:cx_once_redo/0.
:- dynamic user:cx_bagof_redo/0.
:- dynamic user:cx_setof_redo/0.
:- dynamic user:cx_call_redo_goal/0.
:- dynamic user:cx_mixed_redo/0.
:- dynamic user:cx_redo_help/1.
:- dynamic user:cx_help_tag/1.
:- dynamic user:cx_call_member_redo/0.
:- dynamic user:cx_nested_catch_redo/0.
:- dynamic user:cx_rec_call_redo/0.
:- dynamic user:cx_once_guard_redo/0.
:- dynamic user:cx_cut_goal_redo/0.
:- dynamic user:cx_cut_rec_redo/0.
:- dynamic user:cx_naf_catch_fail/0.
:- dynamic user:cx_naf_catch_ok/0.
:- dynamic user:cx_tail_q/1.
:- dynamic user:cx_tail_guard/1.
:- dynamic user:cx_tail_all/0.
:- dynamic user:cx_tail_guard_all/0.
:- dynamic user:cx_tail_rec/1.
:- dynamic user:cx_tail_rec_all/0.
:- dynamic user:cx_tail_rec_throw/1.
:- dynamic user:cx_tail_outer_throw/0.
:- dynamic user:cx_tail_help/1.
:- dynamic user:cx_tail_dispatch/0.
:- dynamic user:cx_meta_qt/1.
:- dynamic user:cx_meta_guard/1.
:- dynamic user:cx_meta_rec/1.
:- dynamic user:cx_meta_later/1.
:- dynamic user:cx_meta_rec_later/1.
:- dynamic user:cx_meta_fa/0.
:- dynamic user:cx_meta_outer/0.
:- dynamic user:cx_meta_goal/0.
:- dynamic user:cx_meta_recovery/0.
:- dynamic user:cx_meta_bag/0.
:- dynamic user:cx_meta_set/0.
:- dynamic user:cx_meta_later_ok/0.
:- dynamic user:cx_meta_rec_later_ok/0.
:- dynamic user:cx_meta_dispatch/0.
:- dynamic user:cx_call_n/1.
:- dynamic user:cx_call_loop/0.
:- dynamic user:cx_drive_nested/0.
:- dynamic user:cx_drive_cut/0.
:- dynamic user:cx_drive_fail/0.
:- dynamic user:cx_drive_throw/0.
:- dynamic user:cx_drive_guard/0.

user:cx_help(ok).
user:cx_throw_atom :- throw(ball).
user:cx_throw_struct(e(X)) :- X = 1, throw(e(X)).
user:cx_hda_thr(e(X)) :- X = 1, throw(e(X)).

user:cx_atom :- catch(throw(ball), ball, true).
user:cx_struct :- catch(user:cx_throw_struct(_), E, true), E == e(1).
user:cx_nested :- catch(throw(f(g(1), [a, b])), f(g(1), [a, b]), true).
user:cx_list :-
    catch(throw([A, A, _]), [P, Q, R],
          ( P == Q, P \== R, var(P), var(R) )).
user:cx_bind :-
    catch(user:cx_throw_struct(_), E, true),
    E == e(1),
    E \== e(_).
user:cx_roll :-
    catch((Y = made, throw(e(Y))), e(V), true),
    V == made,
    var(Y).
user:cx_pre :-
    Y = kept,
    catch(throw(ball), ball, true),
    Y == kept.
user:cx_share :- catch(throw(e(A, A)), e(P, Q), P == Q).
user:cx_distinct :-
    catch(throw(e(_, _)), e(P, Q), ( P \== Q, var(P), var(Q) )).
user:cx_alias :-
    catch(throw(e(V)), E, true),
    E = e(Inside),
    var(V), var(Inside), V \== Inside,
    V = bound,
    var(Inside),
    Inside = other,
    V == bound.
user:cx_alias_bound :-
    catch(throw(e(bound)), e(Inside), true),
    Inside == bound.
user:cx_mismatch :- catch(catch(throw(outer), inner, fail), outer, true).
user:cx_rethrow :- catch(catch(throw(a), a, throw(b)), b, true).
user:cx_rethrow_inner :-
    catch(( catch(throw(a), C, throw(b)), C == a ), b, var(C)).
% First clause recovers by failing, so the second clause must run.
% A recovery that merely fails would also pass if catch/3 did nothing.
% The successful catch first is what makes a no-op catch/3 fail the test.
user:cx_recfail_pick(C) :- catch(throw(a), a, fail), C = first.
user:cx_recfail_pick(second).
user:cx_recfail :-
    catch(throw(ready), ready, true),
    user:cx_recfail_pick(C),
    C == second.
% Catcher binding is checked after the failing catch returns, not inside
% \+, which would undo that binding even if catch/3 left it.
user:cx_recfail_bind :-
    ( catch(throw(a), C, fail) -> true ; true ),
    var(C).
user:cx_choice(1).
user:cx_choice(2).
user:cx_meta :-
    catch(call((throw(from_call), throw(cont_ran))), E, true),
    E == from_call,
    catch(call((user:cx_choice(X), ( X =:= 1 -> throw(hit) ; true ))), Hit, true),
    Hit == hit,
    findall(Y, call(user:cx_choice(Y)), L),
    L == [1, 2],
    findall(Z, call((user:cx_choice(Z), !)), Cut),
    Cut == [1].
user:cx_goal_ok :- catch(Y = kept, _, fail), Y == kept.
user:cx_after_fail(Y) :- catch((Y = made, fail), _, true).
user:cx_goal_fail :-
    \+ user:cx_after_fail(_),
    \+ user:cx_after_fail(made).
user:cx_naf :-
    catch(throw(ball), ball, true),
    catch((\+ catch(throw(ball), other, true)), ball, true).
user:cx_wrap_low :-
    catch(user:cx_throw_atom, ball, user:cx_help(X)),
    X == ok.
user:cx_cross :-
    catch(user:cx_throw_struct(_), E, user:cx_help(X)),
    E == e(1),
    X == ok.
user:cx_inh :- catch(user:cx_hda_thr(_), E, true), E == e(1).
user:cx_miss :- catch(throw(ball), other, true).
user:cx_wrong_id :- catch(throw(e(1)), E, true), E == e(2).
user:cx_redo_first :-
    findall(X, catch(member(X, [1, 2]), _, true), L),
    L == [1].
user:cx_redo_all :-
    findall(X, catch(member(X, [1, 2]), _, true), L),
    L == [1, 2].
user:cx_redo_goal :-
    catch(member(X, [1, 2, 3]), _, true),
    X == 3.
user:cx_redo_rec :-
    catch(throw(b), b, member(X, [1, 2, 3])),
    X == 3.
user:cx_redo_rec_all :-
    findall(X, catch(throw(b), b, member(X, [1, 2, 3])), L),
    L == [1, 2, 3].
% First answer fails, redo throws, and the handler rolls the later
% binding back before the recovery runs.
user:cx_later_throw :-
    catch(( member(Y, [1, 2]),
            ( Y =:= 1 -> fail ; throw(late(Y)) )
          ),
          late(Z),
          true),
    Z == 2,
    var(Y).
% The first two answers are returned. The throw on the third answer is
% caught, and that binding is rolled back, so the collected third item
% stays unbound.
user:cx_later_returned :-
    findall(X, catch(( member(X, [1, 2, 3]),
                       ( X =:= 3 -> throw(late(X)) ; true )
                     ),
                     late(_),
                     true),
            L),
    L = [1, 2, U],
    var(U).
% The first answer is returned. Redo then throws, the inner catcher
% does not match, and the outer handler takes that ball.
user:cx_redo_mismatch :-
    catch(( findall(X,
                    catch(( member(X, [1, 2]),
                            ( X =:= 2 -> throw(inner_ball) ; true )
                          ),
                          other,
                          true),
                    _),
            throw(not_reached)
          ),
          E,
          true),
    E == inner_ball.
% The inner goal still has an alternative after the second answer.
% The throw is in the caller, so the outer catcher handles it.
user:cx_life_outer :-
    catch(( catch(member(X, [1, 2, 3]), inner, true),
            X >= 2,
            throw(outer_ball)
          ),
          E,
          true),
    E == outer_ball.
user:cx_life_under :-
    catch(( catch(member(X, [1, 2, 3]), _, true),
            X >= 2,
            throw(outer_ball)
          ),
          E,
          true),
    E == outer_ball.
user:cx_life_same :-
    catch(( catch(member(X, [1, 2, 3]), same, true),
            X >= 2,
            throw(same)
          ),
          E,
          true),
    E == same.
user:cx_cut_redo :-
    findall(X, ( catch(member(X, [1, 2, 3]), _, true), ! ), L),
    L == [1].
user:cx_once_redo :-
    once(catch(member(X, [1, 2, 3]), _, true)),
    X == 1.
user:cx_bagof_redo :-
    bagof(X, catch(member(X, [1, 2, 3]), _, true), L),
    L == [1, 2, 3].
user:cx_setof_redo :-
    setof(X, catch(member(X, [1, 2, 3]), _, true), L),
    L == [1, 2, 3].
user:cx_call_redo_goal :-
    findall(X, call(catch(member(X, [1, 2, 3]), _, true)), L),
    L == [1, 2, 3].
% The helper can lower while the catch wrapper stays interpreted, or
% the reverse, depending on the emit mode.
user:cx_redo_help(X) :-
    member(X, [1, 2, 3]),
    user:cx_help_tag(X).
user:cx_help_tag(_).
user:cx_mixed_redo :-
    findall(X, catch(user:cx_redo_help(X), _, true), L),
    L == [1, 2, 3].
user:cx_call_member_redo :-
    findall(X, catch((call(member(X, [1, 2, 3])), X > 1), _, true), L),
    L == [2, 3].
user:cx_nested_catch_redo :-
    findall(X, catch((catch(member(X, [1, 2, 3]), _, true), X < 3), _, true), L),
    L == [1, 2].
user:cx_rec_call_redo :-
    findall(X, catch(throw(a), a, (call(member(X, [1, 2, 3])), X < 3)), L),
    L == [1, 2].
user:cx_once_guard_redo :-
    findall(X, catch((member(X, [1, 2, 3]), once(X < 3)), _, true), L),
    L == [1, 2].
user:cx_cut_goal_redo :-
    findall(X, catch((member(X, [1, 2, 3]), !), _, true), L),
    L == [1].
user:cx_cut_rec_redo :-
    findall(X, catch(throw(a), a, (member(X, [1, 2, 3]), !)), L),
    L == [1].
% The inner catch fails, so the outer negation succeeds.
user:cx_naf_catch_fail :-
    \+ catch(fail, _, fail).
user:cx_naf_catch_ok :-
    \+ catch(true, _, fail).
% Tail catch: the clause ends in Execute catch/3.
user:cx_tail_q(X) :-
    catch(member(X, [1, 2, 3]), _, true).
user:cx_tail_guard(X) :-
    user:cx_tail_q(X),
    X < 3.
user:cx_tail_all :-
    findall(X, user:cx_tail_q(X), L),
    L == [1, 2, 3].
user:cx_tail_guard_all :-
    findall(X, user:cx_tail_guard(X), L),
    L == [1, 2].
user:cx_tail_rec(X) :-
    catch(throw(a), a, member(X, [1, 2, 3])).
user:cx_tail_rec_all :-
    findall(X, user:cx_tail_rec(X), L),
    L == [1, 2, 3].
user:cx_tail_rec_throw(X) :-
    catch(throw(a), a, ( member(X, [1, 2, 3]),
                         ( X =:= 3 -> throw(late) ; true )
                       )).
user:cx_tail_outer_throw :-
    findall(X, catch(user:cx_tail_rec_throw(X), late, fail), L),
    L == [1, 2].
user:cx_tail_help(ok).
user:cx_tail_dispatch :-
    findall(X, user:cx_tail_q(X), L),
    L == [1, 2, 3],
    user:cx_tail_help(ok).

% Metacalled findall/bagof/setof whose goal is catch/3. The goal and the
% recovery call user labels, including a later throw.
user:cx_meta_qt(X) :-
    catch(member(X, [1, 2, 3]), _, true).
user:cx_meta_guard(X) :-
    catch(member(X, [1, 2, 3]), _, true),
    X < 3.
user:cx_meta_rec(X) :-
    catch(throw(a), a, member(X, [1, 2, 3])).
user:cx_meta_later(X) :-
    catch(member(X, [1, 2, 3]), _, true),
    ( X =:= 3 -> throw(late) ; true ).
user:cx_meta_rec_later(X) :-
    catch(throw(a), a, ( member(X, [1, 2, 3]),
                         ( X =:= 3 -> throw(late) ; true )
                       )).
user:cx_meta_fa :-
    call(findall(X, catch(user:cx_meta_qt(X), _, true), L)),
    L == [1, 2, 3].
user:cx_meta_outer :-
    catch(findall(X, catch(user:cx_meta_qt(X), _, true), L), _, true),
    L == [1, 2, 3].
user:cx_meta_goal :-
    call(findall(X, user:cx_meta_guard(X), L)),
    L == [1, 2].
user:cx_meta_recovery :-
    call(findall(X, user:cx_meta_rec(X), L)),
    L == [1, 2, 3].
user:cx_meta_bag :-
    call(bagof(X, catch(user:cx_meta_qt(X), _, true), L)),
    L == [1, 2, 3].
user:cx_meta_set :-
    call(setof(X, catch(user:cx_meta_qt(X), _, true), L)),
    L == [1, 2, 3].
user:cx_meta_later_ok :-
    catch(call(findall(X, user:cx_meta_later(X), L)), late, L = [caught]),
    L == [caught].
user:cx_meta_rec_later_ok :-
    catch(call(findall(X, user:cx_meta_rec_later(X), L)), late, L = [caught]),
    L == [caught].
user:cx_meta_dispatch :-
    user:cx_meta_fa,
    user:cx_tail_help(ok).

user:cx_call_n(0).
user:cx_call_n(N) :-
    N > 0,
    call(true),
    N1 is N - 1,
    user:cx_call_n(N1).
user:cx_call_loop :-
    user:cx_call_n(500).
user:cx_drive_nested :-
    findall(X, catch(throw(a), a, catch(member(X, [1, 2, 3]), _, true)), L),
    L == [1, 2, 3].
user:cx_drive_cut :-
    findall(X, catch((member(X, [1, 2, 3]), !), _, true), L),
    L == [1].
user:cx_drive_fail :-
    \+ catch(fail, _, fail).
user:cx_drive_throw :-
    catch(catch(throw(inner), other, fail), inner, true).
user:cx_drive_guard :-
    findall(X, catch(call(member(X, [1, 2, 3])), _, true), L),
    L == [1, 2, 3].

user:cx_help_throw :- throw(from_help).
user:cx_throw_via :- user:cx_help_throw.
user:cx_rec_low(X) :- user:cx_help(X).
user:cx_later(1).
user:cx_later(_) :- throw(later).
user:cx_two(_) :- throw(first).
user:cx_two(second).
user:cx_w(k, 1).
user:cx_w(k, 2).
user:cx_later_w(k, 1).
user:cx_later_w(_, _) :- throw(later_bag).
user:cx_pred_throw(1) :- throw(inc_ball).
user:cx_pred_throw(2) :- throw(later_ran).
user:cx_cmp_throw(_, _, _) :- throw(sort_ball).
user:cx_ite :- (throw(cond_ball) -> true ; throw(else_ran)).
user:cx_once :- once(throw(cond_ball)).
% catch/3 enters its goal by jumping to the predicate label, so the
% goal body runs interpreted. The Call from this wrapper is what
% reaches a lowered if-then-else or once/1 body.
user:cx_call_ite :- user:cx_ite.
user:cx_call_once :- user:cx_once.

user:cx_call_disj :-
    catch((call(throw(a)) ; catch(throw(b), b, true)), E, true),
    E == a.
user:cx_call_ite_goal :-
    catch((call(throw(a)) -> true ; catch(throw(b), b, true)), E, true),
    E == a.
user:cx_naf_throw :-
    catch((\+ throw(a), catch(throw(b), b, true)), E, true),
    E == a.
user:cx_ignore_throw :-
    catch((ignore(throw(a)), catch(throw(b), b, true)), E, true),
    E == a.
% A one-element catch already saw inc_ball on the reviewed head.
% The later element throws later_ran, and the continuation catches b,
% so a builtin that treats the throw as failure cannot pass.
user:cx_include_throw :-
    catch((include(cx_pred_throw, [1, 2], L), catch(throw(b), b, true)), E, true),
    E == inc_ball,
    var(L).
user:cx_exclude_throw :-
    catch((exclude(cx_pred_throw, [1, 2], L), catch(throw(b), b, true)), E, true),
    E == inc_ball,
    var(L).
user:cx_maplist_throw :-
    catch((maplist(cx_pred_throw, [1, 2]), catch(throw(b), b, true)), E, true),
    E == inc_ball.
user:cx_predsort_throw :-
    catch((predsort(cx_cmp_throw, [2, 1], L), catch(throw(b), b, true)), E, true),
    E == sort_ball,
    var(L).
% Throw only when comparing 2 and 3. On [3,1,2] both SWI and this
% runtime compare another pair first, so the throw is not the first
% comparison. Sorting stops and the ball reaches the handler.
user:cx_cmp_after(Order, X, Y) :-
    (   (X =:= 2, Y =:= 3 ; X =:= 3, Y =:= 2)
    ->  throw(sort_later)
    ;   compare(Order, X, Y)
    ).
user:cx_predsort_after :-
    catch((predsort(cx_cmp_after, [3, 1, 2], L), catch(throw(b), b, true)), E, true),
    E == sort_later,
    var(L).
user:cx_ite_throw :-
    catch(user:cx_call_ite, E, true),
    E == cond_ball.
user:cx_once_throw :-
    catch(user:cx_call_once, E, true),
    E == cond_ball.
user:cx_findall_throw :-
    catch(findall(X, (member(X, [1, 2]), throw(fa)), _), E, true),
    E == fa.
user:cx_findall_later :-
    catch(findall(X, user:cx_later(X), _), E, true),
    E == later.
% W is a witness, not an existential. The outer handler checks it stayed
% unbound after the catch restored the machine.
user:cx_bagof_throw :-
    catch(bagof(X, (user:cx_w(W, X), throw(bag)), _), E, true),
    E == bag,
    var(W).
user:cx_bagof_later :-
    catch(bagof(X, user:cx_later_w(W, X), _), E, true),
    E == later_bag,
    var(W).
% catch/3 enters its goal by jumping to the label, so a findall or bagof
% written inside that goal runs as a builtin call. These bodies are
% compiled in line: findall and witnessed bagof become BeginAggregate
% and EndAggregate. The later-solution cases throw after one answer.
user:cx_find_comp_throw :-
    findall(X, (member(X, [1, 2]), throw(fa)), _).
user:cx_find_comp_later :-
    findall(X, user:cx_later(X), _).
user:cx_bag_comp_throw(W) :-
    bagof(X, (user:cx_w(W, X), throw(bag)), _).
user:cx_bag_comp_later(W) :-
    bagof(X, user:cx_later_w(W, X), _).
user:cx_findall_comp_throw :-
    catch(user:cx_find_comp_throw, E, true),
    E == fa.
user:cx_findall_comp_later :-
    catch(user:cx_find_comp_later, E, true),
    E == later.
user:cx_bagof_comp_throw :-
    catch(user:cx_bag_comp_throw(W), E, true),
    E == bag,
    var(W).
user:cx_bagof_comp_later :-
    catch(user:cx_bag_comp_later(W), E, true),
    E == later_bag,
    var(W).
% Compiled forall/2 in a clause body. A forall/2 goal that is only known
% at run time, as the goal of catch/3 or call/1, is a different form.
user:cx_forall_ok :-
    forall(user:cx_choice(_), true).
user:cx_forall_gen_src(1).
user:cx_forall_gen_src(_) :- throw(forall_gen).
user:cx_forall_act_src(1).
user:cx_forall_act_src(_) :- throw(forall_act).
user:cx_forall_gen :-
    forall(user:cx_forall_gen_src(_), true).
user:cx_forall_act :-
    forall(user:cx_choice(X), user:cx_forall_act_src(X)).
user:cx_forall_gen_throw :-
    catch(user:cx_forall_gen, E, true),
    E == forall_gen.
user:cx_forall_act_throw :-
    catch(user:cx_forall_act, E, true),
    E == forall_act.
% include/3 and exclude/3 keep a successful callback's bindings. Catch
% rollback and ordinary backtracking must undo those bindings.
user:cx_inc_roll :-
    catch((include(=(X), [1], L), throw(e(X))), E, true),
    E == e(1),
    var(X),
    var(L).
user:cx_exc_roll :-
    catch((exclude(=(X), [1], L), throw(e(X))), E, true),
    E == e(1),
    var(X),
    var(L).
user:cx_inc_keep :-
    Y = kept,
    catch((include(=(X), [1], _), throw(ball)), ball, true),
    Y == kept,
    var(X).
user:cx_exc_keep :-
    Y = kept,
    catch((exclude(=(X), [1], _), throw(ball)), ball, true),
    Y == kept,
    var(X).
user:cx_bind_then_throw(V, 1) :- V = bound.
user:cx_bind_then_throw(_, 2) :- throw(later_bind).
user:cx_inc_later_bind :-
    catch(include(cx_bind_then_throw(V), [1, 2], L), E, true),
    E == later_bind,
    var(V),
    var(L).
user:cx_exc_later_bind :-
    catch(exclude(cx_bind_then_throw(V), [1, 2], L), E, true),
    E == later_bind,
    var(V),
    var(L).
user:cx_inc_backtrack :-
    include(=(X), [1], L),
    X == 1,
    L == [1],
    ( include(=(Y), [1], _), fail ; var(Y) ).
user:cx_exc_backtrack :-
    exclude(=(X), [2], L),
    X == 2,
    L == [],
    ( exclude(=(Y), [2], _), fail ; var(Y) ).
user:cx_naf_nobind :-
    \+ (X = 1, fail),
    var(X).
% A wholly unbound throw/1 ball is instantiation_error, not a fresh variable.
user:cx_throw_var :-
    catch(throw(_), E, true),
    nonvar(E),
    E = error(instantiation_error, _).
user:cx_throw_var_inner :-
    catch(catch(throw(_), arbitrary_atom, true), E, true),
    nonvar(E),
    E = error(instantiation_error, _).
% The instantiation_error context must not share a name with a variable
% allocated after catch restores var_counter.
user:cx_throw_ctx_fresh :-
    catch(throw(_), E, true),
    E = error(instantiation_error, C),
    functor(T, f, 1),
    arg(1, T, A),
    C \== A.
% cx_keep/1 allocates T and A before the catch. The context must still
% differ from A after functor/3 and arg/3.
user:cx_keep(_).
user:cx_throw_ctx_keep :-
    cx_keep(T),
    cx_keep(A),
    catch(throw(_), error(instantiation_error, C), true),
    functor(T, f, 1),
    arg(1, T, A),
    C \== A.
user:cx_setof_later :-
    catch(setof(X, user:cx_later_w(W, X), _), E, true),
    E == later_bag,
    var(W).
user:cx_later_clause :-
    catch(user:cx_two(X), E, true),
    E == first,
    var(X).
user:cx_partial :-
    catch(catch(throw(e(1, 2)), e(A, 3), true), Outer, true),
    Outer == e(1, 2),
    var(A).
user:cx_meta_cont :-
    catch(call((throw(from_call), throw(cont_ran))), E, true),
    E == from_call.
user:cx_meta_alt :-
    catch(call((user:cx_choice(X), ( X =:= 1 -> throw(hit) ; true ))), E, true),
    E == hit.
user:cx_meta_after :-
    catch(call(throw(ball)), ball, true),
    findall(X, call(user:cx_choice(X)), L),
    L == [1, 2].
user:cx_meta_cut :-
    catch(call(throw(ball)), ball, true),
    findall(X, call((user:cx_choice(X), !)), L),
    L == [1].
user:cx_alts_ok :-
    findall(X, (user:cx_choice(X), catch(true, _, true)), L),
    L == [1, 2].
user:cx_alts_throw :-
    findall(X, (user:cx_choice(X), catch(throw(ball), ball, true)), L),
    L == [1, 2].
user:cx_run :-
    catch(user:cx_throw_via, from_help, user:cx_rec_low(X)),
    X == ok.

catch_preds([
    user:cx_help/1, user:cx_throw_atom/0, user:cx_throw_struct/1, user:cx_hda_thr/1,
    user:cx_atom/0, user:cx_struct/0, user:cx_nested/0, user:cx_list/0,
    user:cx_bind/0, user:cx_roll/0, user:cx_pre/0, user:cx_share/0,
    user:cx_distinct/0, user:cx_alias/0, user:cx_alias_bound/0,
    user:cx_mismatch/0, user:cx_rethrow/0, user:cx_rethrow_inner/0,
    user:cx_recfail/0, user:cx_recfail_bind/0, user:cx_meta/0,
    user:cx_goal_ok/0, user:cx_goal_fail/0, user:cx_naf/0,
    user:cx_wrap_low/0, user:cx_cross/0, user:cx_inh/0,
    user:cx_after_fail/1, user:cx_miss/0, user:cx_wrong_id/0,
    user:cx_redo_first/0, user:cx_redo_all/0,
    user:cx_redo_goal/0, user:cx_redo_rec/0, user:cx_redo_rec_all/0,
    user:cx_later_throw/0, user:cx_later_returned/0, user:cx_redo_mismatch/0,
    user:cx_life_outer/0, user:cx_life_under/0, user:cx_life_same/0,
    user:cx_cut_redo/0, user:cx_once_redo/0, user:cx_bagof_redo/0,
    user:cx_setof_redo/0, user:cx_call_redo_goal/0,
    user:cx_redo_help/1, user:cx_help_tag/1, user:cx_mixed_redo/0,
    user:cx_call_member_redo/0, user:cx_nested_catch_redo/0,
    user:cx_rec_call_redo/0, user:cx_once_guard_redo/0,
    user:cx_cut_goal_redo/0, user:cx_cut_rec_redo/0,
    user:cx_naf_catch_fail/0, user:cx_naf_catch_ok/0,
    user:cx_tail_q/1, user:cx_tail_guard/1, user:cx_tail_all/0,
    user:cx_tail_guard_all/0, user:cx_tail_rec/1, user:cx_tail_rec_all/0,
    user:cx_tail_rec_throw/1, user:cx_tail_outer_throw/0,
    user:cx_tail_help/1, user:cx_tail_dispatch/0,
    user:cx_meta_qt/1, user:cx_meta_guard/1, user:cx_meta_rec/1,
    user:cx_meta_later/1, user:cx_meta_rec_later/1,
    user:cx_meta_fa/0, user:cx_meta_outer/0, user:cx_meta_goal/0,
    user:cx_meta_recovery/0, user:cx_meta_bag/0, user:cx_meta_set/0,
    user:cx_meta_later_ok/0, user:cx_meta_rec_later_ok/0,
    user:cx_meta_dispatch/0, user:cx_call_n/1, user:cx_call_loop/0,
    user:cx_drive_nested/0, user:cx_drive_cut/0, user:cx_drive_fail/0,
    user:cx_drive_throw/0, user:cx_drive_guard/0,
    user:cx_help_throw/0, user:cx_throw_via/0, user:cx_rec_low/1,
    user:cx_choice/1, user:cx_later/1, user:cx_two/1, user:cx_w/2,
    user:cx_later_w/2, user:cx_pred_throw/1, user:cx_cmp_throw/3,
    user:cx_ite/0, user:cx_once/0, user:cx_call_ite/0, user:cx_call_once/0,
    user:cx_recfail_pick/1,
    user:cx_call_disj/0, user:cx_call_ite_goal/0, user:cx_naf_throw/0,
    user:cx_ignore_throw/0, user:cx_include_throw/0, user:cx_exclude_throw/0,
    user:cx_maplist_throw/0, user:cx_predsort_throw/0,
    user:cx_cmp_after/3, user:cx_predsort_after/0,
    user:cx_ite_throw/0, user:cx_once_throw/0,
    user:cx_findall_throw/0, user:cx_findall_later/0,
    user:cx_bagof_throw/0, user:cx_bagof_later/0,
    user:cx_find_comp_throw/0, user:cx_find_comp_later/0,
    user:cx_bag_comp_throw/1, user:cx_bag_comp_later/1,
    user:cx_findall_comp_throw/0, user:cx_findall_comp_later/0,
    user:cx_bagof_comp_throw/0, user:cx_bagof_comp_later/0,
    user:cx_forall_ok/0, user:cx_forall_gen/0, user:cx_forall_act/0,
    user:cx_forall_gen_src/1, user:cx_forall_act_src/1,
    user:cx_forall_gen_throw/0, user:cx_forall_act_throw/0,
    user:cx_later_clause/0, user:cx_partial/0,
    user:cx_meta_cont/0, user:cx_meta_alt/0, user:cx_meta_after/0,
    user:cx_meta_cut/0, user:cx_alts_ok/0, user:cx_alts_throw/0,
    user:cx_run/0,
    user:cx_inc_roll/0, user:cx_exc_roll/0, user:cx_inc_keep/0, user:cx_exc_keep/0,
    user:cx_bind_then_throw/2, user:cx_inc_later_bind/0, user:cx_exc_later_bind/0,
    user:cx_inc_backtrack/0, user:cx_exc_backtrack/0, user:cx_naf_nobind/0,
    user:cx_throw_var/0, user:cx_throw_var_inner/0, user:cx_throw_ctx_fresh/0,
    user:cx_keep/1, user:cx_throw_ctx_keep/0,
    user:cx_setof_later/0
]).

sel_callee_preds([
    cx_throw_atom/0, cx_throw_struct/1, cx_hda_thr/1, cx_help/1,
    cx_help_throw/0, cx_throw_via/0, cx_rec_low/1, cx_pred_throw/1,
    cx_cmp_throw/3, cx_cmp_after/3, cx_ite/0, cx_once/0, cx_bind_then_throw/2,
    cx_keep/1, cx_redo_help/1, cx_help_tag/1, cx_tail_help/1
]).
% Every catch wrapper is listed so selective-caller can lower the ones
% the emitter accepts. Helpers stay off this list and therefore stay
% interpreted in that direction.
sel_caller_preds([
    cx_atom/0, cx_struct/0, cx_nested/0, cx_list/0, cx_bind/0, cx_roll/0,
    cx_pre/0, cx_share/0, cx_distinct/0, cx_alias/0, cx_alias_bound/0,
    cx_mismatch/0, cx_rethrow/0, cx_rethrow_inner/0, cx_recfail/0,
    cx_recfail_bind/0, cx_meta/0, cx_goal_ok/0, cx_goal_fail/0, cx_naf/0,
    cx_wrap_low/0, cx_cross/0, cx_inh/0, cx_wrong_id/0,
    cx_call_disj/0, cx_call_ite_goal/0, cx_naf_throw/0, cx_ignore_throw/0,
    cx_include_throw/0, cx_exclude_throw/0, cx_maplist_throw/0,
    cx_predsort_throw/0, cx_predsort_after/0, cx_ite_throw/0, cx_once_throw/0,
    cx_call_ite/0, cx_call_once/0,
    cx_findall_throw/0, cx_findall_later/0, cx_bagof_throw/0, cx_bagof_later/0,
    cx_findall_comp_throw/0, cx_findall_comp_later/0,
    cx_bagof_comp_throw/0, cx_bagof_comp_later/0,
    cx_forall_ok/0, cx_forall_gen_throw/0, cx_forall_act_throw/0,
    cx_later_clause/0, cx_partial/0, cx_meta_cont/0, cx_meta_alt/0,
    cx_meta_after/0, cx_meta_cut/0, cx_alts_ok/0, cx_alts_throw/0,
    cx_run/0, cx_redo_first/0,
    cx_inc_roll/0, cx_exc_roll/0, cx_inc_keep/0, cx_exc_keep/0,
    cx_inc_later_bind/0, cx_exc_later_bind/0,
    cx_inc_backtrack/0, cx_exc_backtrack/0, cx_naf_nobind/0,
    cx_throw_var/0, cx_throw_var_inner/0, cx_throw_ctx_fresh/0,
    cx_throw_ctx_keep/0, cx_setof_later/0,
    cx_redo_all/0, cx_redo_goal/0, cx_redo_rec/0, cx_redo_rec_all/0,
    cx_later_throw/0, cx_later_returned/0, cx_redo_mismatch/0,
    cx_life_outer/0, cx_life_under/0, cx_life_same/0,
    cx_cut_redo/0, cx_once_redo/0, cx_bagof_redo/0, cx_setof_redo/0,
    cx_call_redo_goal/0, cx_mixed_redo/0,
    cx_call_member_redo/0, cx_nested_catch_redo/0, cx_rec_call_redo/0,
    cx_once_guard_redo/0, cx_cut_goal_redo/0, cx_cut_rec_redo/0,
    cx_naf_catch_fail/0, cx_naf_catch_ok/0, cx_tail_all/0,
    cx_tail_guard_all/0, cx_tail_rec_all/0, cx_tail_outer_throw/0,
    cx_tail_dispatch/0,
    cx_meta_fa/0, cx_meta_outer/0, cx_meta_goal/0, cx_meta_recovery/0,
    cx_meta_bag/0, cx_meta_set/0, cx_meta_later_ok/0, cx_meta_rec_later_ok/0,
    cx_meta_dispatch/0, cx_call_loop/0, cx_drive_nested/0, cx_drive_cut/0,
    cx_drive_fail/0, cx_drive_throw/0, cx_drive_guard/0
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

mode_dir(interpreter, 'output/js_wam_catch_interpreter').
mode_dir(functions, 'output/js_wam_catch_functions').
mode_dir(mixed, 'output/js_wam_catch_mixed').
mode_dir(mixed(Callees), 'output/js_wam_catch_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_catch_sel_caller') :-
    sel_caller_preds(Callers).

true_queries([
    cx_atom, cx_struct, cx_nested, cx_list, cx_bind, cx_roll, cx_pre,
    cx_share, cx_distinct, cx_alias, cx_alias_bound, cx_mismatch,
    cx_rethrow, cx_rethrow_inner, cx_recfail, cx_recfail_bind, cx_meta,
    cx_goal_ok, cx_goal_fail, cx_naf, cx_wrap_low, cx_cross, cx_inh,
    cx_call_disj, cx_call_ite_goal, cx_naf_throw, cx_ignore_throw,
    cx_include_throw, cx_exclude_throw, cx_maplist_throw, cx_predsort_throw,
    cx_predsort_after,
    cx_ite_throw, cx_once_throw, cx_findall_throw, cx_findall_later,
    cx_bagof_throw, cx_bagof_later, cx_findall_comp_throw, cx_findall_comp_later,
    cx_bagof_comp_throw, cx_bagof_comp_later, cx_forall_ok,
    cx_forall_gen_throw, cx_forall_act_throw, cx_later_clause, cx_partial,
    cx_meta_cont, cx_meta_alt, cx_meta_after, cx_meta_cut,
    cx_alts_ok, cx_alts_throw, cx_run,
    cx_inc_roll, cx_exc_roll, cx_inc_keep, cx_exc_keep,
    cx_inc_later_bind, cx_exc_later_bind, cx_inc_backtrack, cx_exc_backtrack,
    cx_naf_nobind, cx_throw_var, cx_throw_var_inner, cx_throw_ctx_fresh,
    cx_throw_ctx_keep, cx_setof_later,
    cx_redo_all, cx_redo_goal, cx_redo_rec, cx_redo_rec_all,
    cx_later_throw, cx_later_returned, cx_redo_mismatch,
    cx_life_outer, cx_life_under, cx_life_same,
    cx_cut_redo, cx_once_redo, cx_bagof_redo, cx_setof_redo,
    cx_call_redo_goal, cx_mixed_redo,
    cx_call_member_redo, cx_nested_catch_redo, cx_rec_call_redo,
    cx_once_guard_redo, cx_cut_goal_redo, cx_cut_rec_redo,
    cx_naf_catch_fail, cx_tail_all, cx_tail_guard_all,
    cx_tail_rec_all, cx_tail_outer_throw, cx_tail_dispatch,
    cx_meta_fa, cx_meta_outer, cx_meta_goal, cx_meta_recovery,
    cx_meta_bag, cx_meta_set, cx_meta_later_ok, cx_meta_rec_later_ok,
    cx_meta_dispatch, cx_call_loop, cx_drive_nested, cx_drive_cut,
    cx_drive_fail, cx_drive_throw, cx_drive_guard
]).

false_queries([
    cx_wrong_id, cx_redo_first, cx_naf_catch_ok
]).

setup_catch_throw :-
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
    catch_preds(Preds),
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

reject_stderr(Stderr) :-
    assertion(Stderr == "").

must_cli_stdout_records(Stdout, Records, Result) :-
    (   cli_stdout_records(Stdout, Records, Result)
    ->  true
    ;   format(atom(Msg), 'CLI stdout did not match the known trailer: ~q', [Stdout]),
        assertion(cli_stdout_trailer(Msg))
    ).

check_bool_mode(Mode, Pred, Expect) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    assertion(Swi == Expect),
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

dispatch_of(Text, Key, Sel) :-
    (   dispatch_lowered(Text, Key)
    ->  Sel = lowered
    ;   Sel = interpreter
    ).

mode_lowers_thrower(interpreter, false).
mode_lowers_thrower(functions, true).
mode_lowers_thrower(mixed, true).
mode_lowers_thrower(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_thrower(mixed(Callers), false) :-
    sel_caller_preds(Callers).

mode_lowers_catcher(interpreter, false).
mode_lowers_catcher(functions, true).
mode_lowers_catcher(mixed, true).
mode_lowers_catcher(mixed(Callees), false) :-
    sel_callee_preds(Callees).
mode_lowers_catcher(mixed(Callers), true) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    dispatch_of(Text, 'cx_throw_atom/0', ThrowSel),
    dispatch_of(Text, 'cx_throw_struct/1', StructSel),
    dispatch_of(Text, 'cx_hda_thr/1', ThrSel),
    dispatch_of(Text, 'cx_help/1', HelpSel),
    dispatch_of(Text, 'cx_cross/0', CrossSel),
    dispatch_of(Text, 'cx_wrap_low/0', WrapSel),
    dispatch_of(Text, 'cx_meta/0', MetaSel),
    dispatch_of(Text, 'cx_redo_first/0', RedoSel),
    dispatch_of(Text, 'cx_tail_q/1', TailSel),
    dispatch_of(Text, 'cx_tail_help/1', TailHelpSel),
    format('catch-throw mode ~w throw_atom=~w throw_struct=~w hda_thr=~w help=~w cross=~w wrap=~w meta=~w redo=~w tail=~w tail_help=~w~n',
           [Mode, ThrowSel, StructSel, ThrSel, HelpSel, CrossSel, WrapSel, MetaSel, RedoSel, TailSel, TailHelpSel]),
    assertion(MetaSel == interpreter),
    assertion(RedoSel == interpreter),
    assertion(TailSel == interpreter),
    mode_lowers_thrower(Mode, ExpectThrow),
    mode_lowers_catcher(Mode, ExpectCatch),
    (   ExpectThrow == true
    ->  assertion(ThrowSel == lowered),
        assertion(StructSel == lowered),
        assertion(ThrSel == lowered),
        assertion(HelpSel == lowered)
    ;   assertion(ThrowSel == interpreter),
        assertion(StructSel == interpreter),
        assertion(ThrSel == interpreter),
        assertion(HelpSel == interpreter),
        assertion(TailHelpSel == interpreter)
    ),
    (   ExpectThrow == true
    ->  assertion(TailHelpSel == lowered)
    ;   true
    ),
    (   ExpectCatch == true
    ->  assertion(CrossSel == lowered),
        assertion(WrapSel == lowered)
    ;   assertion(CrossSel == interpreter),
        assertion(WrapSel == interpreter)
    ).

profile_json(Stderr, Prof) :-
    split_string(Stderr, "\n", "\n", Lines),
    include(is_json_object_line, Lines, JsonLines),
    JsonLines = [Json|_],
    atom_json_dict(Json, Prof, []).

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
    ;   assertion(profile_row_present(Pred))
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

profile_query(Dir, Key, Prof) :-
    profile_query_args(Dir, [Key], true, Prof).

profile_query_args(Dir, Args, Expect, Prof) :-
    run_node_env(Dir, Args, ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    (   Expect == true
    ->  assertion(Exit =:= 0),
        must_cli_stdout_records(Stdout, _Records, true)
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ),
    profile_json(Stderr, Prof).

expect_profile(Prof, Pred, ExpectLowered) :-
    profile_calls(Prof, Pred, Calls, Lowered),
    assertion(Calls > 0),
    (   ExpectLowered == true
    ->  assertion(Lowered == true)
    ;   assertion(Lowered == false)
    ).

:- begin_tests(js_wam_catch_throw).

test(swi_expected_catch_throw) :-
    true_queries(TruePreds),
    forall(member(Pred, TruePreds),
           ( assertion(once(user:Pred)) )),
    false_queries(FalsePreds),
    forall(member(Neg, FalsePreds), assertion(\+ user:Neg)),
    assertion(\+ user:cx_redo_first),
    assertion(once(user:cx_redo_all)),
    catch(( user:cx_miss -> SwiMiss = true ; SwiMiss = false ), Ball, SwiMiss = thrown(Ball)),
    assertion(SwiMiss == thrown(ball)).

test(compile_all_modes, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path)),
             assert_compiled_aggregates(Mode)
           )).

% The compiled bodies, not the findall/bagof written inside catch/3,
% are the BeginAggregate path. Witnessed bagof names its witness register.
assert_compiled_aggregates(Mode) :-
    generated_program(Mode, Text),
    assertion(sub_string(Text, _, _, _, 'I.BeginAggregate("collect"')),
    assertion(sub_string(Text, _, _, _, 'I.BeginAggregate("bagof"')),
    assertion(sub_string(Text, _, _, _, 'I.EndAggregate(')),
    witnessed_bagof_emitted(Text),
    format('catch-throw compiled aggregates mode ~w begin_collect=yes begin_bagof=yes~n',
           [Mode]).

witnessed_bagof_emitted(Text) :-
    sub_string(Text, _, _, After, 'I.BeginAggregate("bagof"'),
    sub_string(Text, _, After, 0, Rest),
    split_string(Rest, "\n", "", [Line|_]),
    assertion(sub_string(Line, _, _, _, ', [')),
    assertion(\+ sub_string(Line, _, _, _, ', []')).

test(lowering_selection, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(boolean_probes_match_swi, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    true_queries(TruePreds),
    false_queries(FalsePreds),
    forall(member(Mode, Modes),
           ( forall(member(Pred, TruePreds),
                    check_bool_mode(Mode, Pred, true)),
             forall(member(Neg, FalsePreds),
                    check_bool_mode(Mode, Neg, false))
           )).

test(catch_redo_matches_swi, [setup(setup_catch_throw)]) :-
    assertion(once(user:cx_redo_all)),
    assertion(\+ user:cx_redo_first),
    assertion(once(user:cx_redo_goal)),
    assertion(once(user:cx_later_throw)),
    assertion(once(user:cx_life_under)),
    assertion(once(user:cx_life_same)),
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node(Dir, ['cx_redo_first/0'], FirstExit, FirstOut, FirstErr),
             reject_stderr(FirstErr),
             assertion(FirstExit =:= 1),
             assertion(FirstOut == "false\n"),
             run_node(Dir, ['cx_redo_all/0'], AllExit, AllOut, AllErr),
             reject_stderr(AllErr),
             assertion(AllExit =:= 0),
             must_cli_stdout_records(AllOut, [], true),
             format('catch-throw redo mode ~w first=~w all=~w~n',
                    [Mode, FirstOut, AllOut])
           )).

% Same run that throws and catches. catch/3 enters cx_throw_via/0 by
% jumping to its label, so that body is interpreted and has no profile
% row. The Call inside that body still reaches cx_help_throw/0, and the
% recovery Call reaches cx_help/1. Those rows are the dispatch evidence.
test(profile_dispatch_crossings, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), profile_mode(Mode)),
    mode_dir(functions, FunDir),
    profile_query(FunDir, 'cx_meta/0', FunMetaProf),
    expect_profile(FunMetaProf, 'cx_meta/0', false),
    profile_calls(FunMetaProf, 'cx_meta/0', FunMetaCalls, FunMetaLowered),
    format('catch-throw functions meta profile meta_calls=~w meta_lowered=~w~n',
           [FunMetaCalls, FunMetaLowered]),
    !.

profile_mode(Mode) :-
    mode_dir(Mode, Dir),
    mode_lowers_thrower(Mode, ExpectThrow),
    mode_lowers_catcher(Mode, ExpectCatch),
    profile_query(Dir, 'cx_run/0', RunProf),
    expect_profile(RunProf, 'cx_run/0', ExpectCatch),
    expect_profile(RunProf, 'cx_help_throw/0', ExpectThrow),
    expect_profile(RunProf, 'cx_help/1', ExpectThrow),
    % catch/3 enters cx_redo_help/1 by jumping to its label, so that body
    % is interpreted and has no profile row. The Call inside that body
    % still reaches cx_help_tag/1. Those rows are the redo dispatch evidence.
    profile_query(Dir, 'cx_mixed_redo/0', RedoProf),
    expect_profile(RedoProf, 'cx_mixed_redo/0', false),
    expect_profile(RedoProf, 'cx_help_tag/1', ExpectThrow),
    profile_query(Dir, 'cx_tail_dispatch/0', TailProf),
    expect_profile(TailProf, 'cx_tail_dispatch/0', false),
    expect_profile(TailProf, 'cx_tail_help/1', ExpectThrow),
    profile_calls(TailProf, 'cx_tail_dispatch/0', TailCalls, TailLowered),
    profile_calls(TailProf, 'cx_tail_help/1', TailHelpCalls, TailHelpLowered),
    format('catch-throw tail profile mode ~w dispatch_calls=~w dispatch_lowered=~w help_calls=~w help_lowered=~w~n',
           [Mode, TailCalls, TailLowered, TailHelpCalls, TailHelpLowered]),
    % The metacalled aggregate caller stays interpreted because its goal
    % still needs member/2 choice points. The wrapper that only calls it
    % may lower; the catch goal itself does not.
    profile_query(Dir, 'cx_meta_fa/0', MetaProf),
    expect_profile(MetaProf, 'cx_meta_fa/0', false),
    profile_calls(MetaProf, 'cx_meta_fa/0', MetaCalls, MetaLowered),
    format('catch-throw metacall profile mode ~w fa_calls=~w fa_lowered=~w~n',
           [Mode, MetaCalls, MetaLowered]),
    profile_calls(RedoProf, 'cx_mixed_redo/0', RedoCalls, RedoLowered),
    profile_calls(RedoProf, 'cx_help_tag/1', TagCalls, TagLowered),
    (   profile_row_optional(RedoProf, 'cx_redo_help/1', HelpRedoCalls, HelpRedoLowered)
    ->  format('catch-throw redo profile mode ~w mixed_calls=~w mixed_lowered=~w help_calls=~w help_lowered=~w tag_calls=~w tag_lowered=~w~n',
               [Mode, RedoCalls, RedoLowered, HelpRedoCalls, HelpRedoLowered, TagCalls, TagLowered])
    ;   format('catch-throw redo profile mode ~w mixed_calls=~w mixed_lowered=~w help_row=absent tag_calls=~w tag_lowered=~w~n',
               [Mode, RedoCalls, RedoLowered, TagCalls, TagLowered])
    ),
    profile_calls(RunProf, 'cx_run/0', RunCalls, RunLowered),
    profile_calls(RunProf, 'cx_help_throw/0', HelpThrowCalls, HelpThrowLowered),
    profile_calls(RunProf, 'cx_help/1', HelpCalls, HelpLowered),
    (   profile_row_optional(RunProf, 'cx_throw_via/0', ViaCalls, ViaLowered)
    ->  format('catch-throw profile mode ~w run_calls=~w run_lowered=~w via_calls=~w via_lowered=~w help_throw_calls=~w help_throw_lowered=~w help_calls=~w help_lowered=~w~n',
               [Mode, RunCalls, RunLowered, ViaCalls, ViaLowered, HelpThrowCalls, HelpThrowLowered, HelpCalls, HelpLowered])
    ;   format('catch-throw profile mode ~w run_calls=~w run_lowered=~w via_row=absent help_throw_calls=~w help_throw_lowered=~w help_calls=~w help_lowered=~w~n',
               [Mode, RunCalls, RunLowered, HelpThrowCalls, HelpThrowLowered, HelpCalls, HelpLowered])
    ).

profile_row_optional(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    once((member(Row, Prof.predicates),
          row_pred_string(Row.pred, PredStr))),
    Calls = Row.calls,
    (   Row.lowered == true
    ->  Lowered = true
    ;   Lowered = false
    ).

% Direct enumeration of a clause that ends in Execute catch/3. The CLI
% reports only the first answer, so these checks call collect_run.
test(tail_catch_collect_matches_swi, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), tail_collect_mode(Mode)).

tail_collect_mode(Mode) :-
    generated_program(Mode, Text),
    assertion(sub_string(Text, _, _, _, 'I.Execute("catch", 3)')),
    mode_dir(Mode, Dir),
    tail_collect(Dir, 'cx_tail_q/1', false, [1, 2, 3]),
    tail_collect(Dir, 'cx_tail_q/1', true, [1, 2, 3]),
    tail_collect(Dir, 'cx_tail_guard/1', false, [1, 2]),
    tail_collect(Dir, 'cx_tail_guard/1', true, [1, 2]),
    tail_collect(Dir, 'cx_tail_rec/1', false, [1, 2, 3]),
    tail_collect(Dir, 'cx_tail_rec/1', true, [1, 2, 3]),
    format('catch-throw tail collect mode ~w q=[1,2,3] guard=[1,2] recovery=[1,2,3]~n',
           [Mode]).

tail_collect(Dir, Label, Profile, Expect) :-
    directory_file_path(Dir, 'js', JsDir),
    format(atom(Script),
           'const M=require("./generated_program.js");~nconst {Runtime}=M;~nconst program=M.program;~nif (~w) Runtime.profile("json");~nconst state=Runtime.new_state();~nstate.program=program;~nconst x=Runtime.new_var(state);~nRuntime.put_reg(state,1,x);~nstate.pc=program.labels["~w"];~nconst answers=[];~nRuntime.collect_run(program,state,(s)=>{const v=Runtime.deref(s,x); answers.push(v&&v.tag==="int"?v.val:null);});~nconsole.log(JSON.stringify(answers));~n',
           [Profile, Label]),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    process_create(path(node), ['-e', Script],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(['PATH'=Path])]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    assertion(Exit =:= 0),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Answers, []),
    assertion(Answers == Expect),
    (   Profile == true
    ->  assertion(Stderr \== "")
    ;   assertion(Stderr == "")
    ).

test(metacalled_catch_aggregate_matches_swi, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( check_bool_mode(Mode, cx_meta_fa, true),
             check_bool_mode(Mode, cx_meta_outer, true),
             check_bool_mode(Mode, cx_meta_goal, true),
             check_bool_mode(Mode, cx_meta_recovery, true),
             check_bool_mode(Mode, cx_meta_bag, true),
             check_bool_mode(Mode, cx_meta_set, true),
             check_bool_mode(Mode, cx_meta_later_ok, true),
             check_bool_mode(Mode, cx_meta_rec_later_ok, true),
             format('catch-throw metacall aggregate mode ~w matched SWI~n', [Mode])
           )).

test(drive_result_entries_stay_bounded, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), drive_entries_mode(Mode)).

drive_entries_mode(Mode) :-
    mode_dir(Mode, Dir),
    drive_entries(Dir, 'cx_call_loop/0', 0),
    drive_entries(Dir, 'cx_drive_nested/0', 0),
    drive_entries(Dir, 'cx_drive_cut/0', 0),
    drive_entries(Dir, 'cx_drive_fail/0', 0),
    drive_entries(Dir, 'cx_drive_throw/0', 0),
    format('catch-throw drive entries mode ~w remaining=0~n', [Mode]).

drive_entries(Dir, Label, Expect) :-
    directory_file_path(Dir, 'js', JsDir),
    format(atom(Script),
           'const M=require("./generated_program.js");~nconst {Runtime}=M;~nconst program=M.program;~nconst state=Runtime.new_state();~nstate.program=program;~nstate.pc=program.labels["~w"];~nconst ok=Runtime.run(program,state)===true;~nconst entries=state._drive_result?Object.keys(state._drive_result).length:0;~nconsole.log(JSON.stringify({ok:ok,entries:entries}));~n',
           [Label]),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    process_create(path(node), ['-e', Script],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(['PATH'=Path])]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    assertion(Exit =:= 0),
    assertion(Stderr == ""),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.ok == true),
    assertion(Result.entries =:= Expect).

test(catch_drive_guard_raises_runtime_error, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), drive_guard_mode(Mode)).

drive_guard_mode(Mode) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js', JsDir),
    Script = 'const M=require("./generated_program.js");\nconst {Runtime}=M;\nconst program=M.program;\nRuntime.catch_drive_limit=1;\nconst state=Runtime.new_state();\nstate.program=program;\nstate.pc=program.labels["cx_call_member_redo/0"];\nlet message="";\ntry { Runtime.run(program,state); } catch (err) { message=String(err && err.message || err); }\nconst barrier=state.cp_barrier===undefined;\nconst cleaned=state._await_drive===undefined && (state._drive_result===undefined || Object.keys(state._drive_result).length===0);\nconsole.log(JSON.stringify({message:message,barrier:barrier,ball:state.ball===null||state.ball===undefined,cleaned:cleaned}));\n',
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    process_create(path(node), ['-e', Script],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(['PATH'=Path])]),
    read_string(O, _, Stdout),
    read_string(E, _, _Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    assertion(Exit =:= 0),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.message == "JS WAM catch redo: drive guard exhausted"),
    assertion(Result.barrier == true),
    assertion(Result.ball == true),
    assertion(Result.cleaned == true),
    format('catch-throw drive guard mode ~w error=~w~n', [Mode, Result.message]).

test(uncaught_mismatch_reports_ball, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node(Dir, ['cx_miss/0'], Exit, Stdout, Stderr),
             assertion(Exit =:= 2),
             assertion(Stdout == ""),
             assertion(Stderr == "uncaught: \"ball\"\n"),
             format('catch-throw uncaught mismatch mode ~w exit=~w stderr=~q~n',
                    [Mode, Exit, Stderr])
           )).

:- end_tests(js_wam_catch_throw).

test_wam_javascript_catch_throw :-
    run_tests(js_wam_catch_throw).

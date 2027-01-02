:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% Every answer of a predicate with cuts, in order and with duplicates, on the
% Haskell, Elixir and Scala WAM targets, compared with SWI-Prolog.
%
% The conformance suite asks true/false questions, so it cannot see an answer
% that comes twice or in the wrong place. Here a driver per target calls the
% predicate, prints the answer, backtracks and goes on until it fails. No
% findall/3 is involved, except in the predicates that test it.
%
% call(!) is only here for Elixir (gl_cut), and call((G, !)) for none. They give
% wrong answers on the others, also on main before the cut barrier was fixed
% (measured 2026-12-25): a gap of the meta-call, not of the barrier.
%
% Usage (from the repo root; a target without its toolchain is an error):
%   CUT_ANSWERS_TARGETS=haskell,elixir,elixir_probe,scala \
%     swipl -q -g run_tests -t halt tests/test_wam_clause_cut_answers.pl
% Without CUT_ANSWERS_TARGETS every target whose toolchain is there runs.

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_target', [compile_predicate_to_wam/3]).
:- use_module('../src/unifyweaver/targets/wam_elixir_target', [write_wam_elixir_project/3,
                                                                       compile_wam_runtime_to_elixir/2]).
:- use_module('../src/unifyweaver/targets/wam_haskell_target', [write_wam_haskell_project/3]).
:- use_module('../src/unifyweaver/targets/wam_scala_target', [write_wam_scala_project/3]).

:- discontiguous user:ca_shape/1.

% --- the predicates ------------------------------------------------------
% ca_shape(Name): Name/2 is queried with both arguments unbound.

user:ca_p(1).
user:ca_p(2).
user:ca_p(3).
user:ca_q(1, a).
user:ca_q(2, b).
user:ca_q(3, c).
user:ca_goal(Y) :- user:ca_p(Y), !.
user:ca_goal(9).

% The caller's alternatives stay when the callee cuts, also in a tail call.
user:ca_shape(ca_caller).
user:ca_caller(X, Y) :- user:ca_p(X), user:ca_goal(Y).
user:ca_shape(ca_tail).
user:ca_tail(X, Y) :- user:ca_q(_, X), user:ca_tail2(Y).
user:ca_tail2(Y) :- user:ca_goal(Y).
user:ca_shape(ca_after).
user:ca_after(X, Y) :- user:ca_goal(X), user:ca_p(Y).

% Cut in a middle clause, in a branch, in a disjunction, then fail.
user:ca_shape(ca_middle).
user:ca_middle(0, z).
user:ca_middle(X, Y) :- user:ca_q(X, Y), X > 1, !.
user:ca_middle(9, never).
user:ca_shape(ca_branch).
user:ca_branch(X, Y) :- user:ca_p(X), user:ca_branch1(X, Y).
user:ca_branch1(X, Y) :- ( X > 1 -> !, Y = then ; Y = else ).
user:ca_branch1(_, next).
user:ca_shape(ca_arm).
user:ca_arm(X, Y) :- user:ca_p(X), user:ca_arm1(X, Y).
user:ca_arm1(X, Y) :- ( X > 2, !, Y = left ; Y = right ).
user:ca_arm1(_, next).
user:ca_shape(ca_fail).
user:ca_fail(X, Y) :- user:ca_p(X), user:ca_fail1(X, Y).
user:ca_fail1(X, Y) :- user:ca_p(Y), Y >= X, !, Y > 1.
user:ca_fail1(_, next).
user:ca_shape(ca_two).
user:ca_two(X, Y) :- user:ca_p(X), !, user:ca_p(Y), !.
user:ca_two(9, 9).

% A local commit: one answer each, and nothing else is lost.
user:ca_shape(ca_once).
user:ca_once(X, Y) :- user:ca_p(X), once(user:ca_q(_, Y)).
user:ca_shape(ca_ite).
user:ca_ite(X, Y) :- user:ca_p(X), ( user:ca_p(Z), Z > X -> Y = Z ; Y = none ).
user:ca_ite(9, next).
user:ca_shape(ca_neg).
user:ca_neg(X, Y) :- user:ca_q(X, Y), \+ X = 2.
user:ca_neg(9, next).
% The question of the conformance program cond_cut_all, without its findall/3.
user:ca_shape(ca_order).
user:ca_order(X, Y) :- ( X = 1 ; X = 2 ; X = 3 ), user:ca_cond1(X, Y).
user:ca_shape(ca_cond_cut).
user:ca_cond_cut(X, Y) :- user:ca_p(X), user:ca_cond1(X, Y).
user:ca_cond1(X, Y) :- ( ( X = 1 ; X = 2, ! ) -> Y = a ; Y = b ).
user:ca_cond1(_, next).
user:ca_shape(ca_cond_cut_fail).
user:ca_cond_cut_fail(X, Y) :- user:ca_p(X), ( ( user:ca_p(Z), Z > 1, !, Z > X ; Z = 7 ) -> Y = Z ; Y = else ).
user:ca_cond_cut_fail(9, next).
user:ca_shape(ca_nested).
user:ca_nested(X, Y) :- user:ca_p(X), ( ( X > 1 -> user:ca_p(Z), Z > 1, ! ; fail ) -> Y = Z ; Y = none ).
user:ca_nested(9, next).

% A nested construct that ends where the one around it ends.
user:ca_shape(ca_else_if).
user:ca_else_if(X, Y) :- user:ca_p(X), ( X > 2 -> Y = c ; X > 1 -> user:ca_q(_, Y) ; Y = a ; Y = b ).
user:ca_shape(ca_deep).
user:ca_deep(X, Y) :-
    user:ca_p(X), ( X > 2 -> Y = 2 ; ( X > 1 -> \+ X = 5, Y = 1 ; ( user:ca_goal(Y) ; Y = 0, ! ; Y = 7 ) ) ).
user:ca_deep(9, next).

% The two source forms that the legacy text cannot tell apart: a negation, and
% the same pattern spelled out, whose cut is the clause's.
user:ca_shape(ca_genuine).
user:ca_genuine(X, Y) :- user:ca_p(X), user:ca_genuine1(X, Y).
user:ca_genuine1(X, first) :- \+ X > 1.
user:ca_genuine1(_, next).
user:ca_shape(ca_spelled).
user:ca_spelled(X, Y) :- user:ca_p(X), user:ca_spelled1(X, Y).
user:ca_spelled1(X, first) :- ( X > 1, !, fail ; true ).
user:ca_spelled1(_, next).

% The same registers in caller and callee: a recursion through a condition, a
% callee that leaves alternatives there, with and without a frame of its own.
user:ca_shape(ca_rec).
user:ca_rec(X, Y) :- user:ca_p(X), user:ca_down(X, Y).
user:ca_down(N, Y) :- ( N > 0, M is N - 1, user:ca_down(M, Z) -> Y = Z ; Y = N ).
user:ca_down(_, next).
user:ca_shape(ca_leaves).
user:ca_leaves(X, Y) :- user:ca_p(X), ( user:ca_open(X, Z) -> Y = Z ; Y = none ), user:ca_p(_).
user:ca_open(X, Y) :- ( X > 1 -> user:ca_q(_, Y) ; user:ca_p(Y) ).
user:ca_open(_, open).
user:ca_shape(ca_frameless).
user:ca_frameless(X, Y) :- user:ca_p(X), user:ca_flat(X, Y).
user:ca_flat(X, Y) :- ( X > 1 -> Y = big ; Y = small ).
user:ca_flat(X, Y) :- ( X = 1 -> Y = one ; Y = other ).
user:ca_flat(_, last).

% Three clauses, pure, with a cut before the last: Haskell and Elixir fork the
% clauses of such a predicate under findall/3 unless the cut forbids it.
% ca_forced/1 is also declared order independent, which changes nothing.
:- dynamic clause_body_analysis:order_independent/1.
clause_body_analysis:order_independent(user:ca_forced/2).
user:ca_shape(ca_fork).
user:ca_fork(2, L) :- findall(Y, user:ca_forkable(2, Y), L).
user:ca_shape(ca_fork_all).
user:ca_fork_all(1, L) :- findall(Y, user:ca_forkable(1, Y), L).
user:ca_forkable(_, a).
user:ca_forkable(X, b) :- X > 1, !.
user:ca_forkable(_, c).
user:ca_shape(ca_declared).
user:ca_declared(2, L) :- findall(Y, user:ca_forced(2, Y), L).
user:ca_forced(_, a).
user:ca_forced(X, b) :- X > 1, !.
user:ca_forced(_, c).

% A pure clause with an if-then-else, a disjunction, a negation or once/1. Its
% labels are not clauses, so findall/3 must not run its arms on their own.
user:ca_shape(ca_arms).
user:ca_arms(X, L) :- user:ca_p(X), findall(Y, user:ca_pick(X, Y), L).
user:ca_pick(X, Y) :- ( X > 2 -> Y = big ; X > 1 -> Y = mid ; Y = small ).
user:ca_shape(ca_arms_cut).
user:ca_arms_cut(X, L) :- user:ca_p(X), findall(Y, user:ca_cond1(X, Y), L).
user:ca_shape(ca_arms_or).
user:ca_arms_or(X, L) :- user:ca_p(X), findall(Y, user:ca_either(X, Y), L).
user:ca_either(X, Y) :- ( Y = X ; Y = 5 ; X > 1, Y = 6 ).
user:ca_shape(ca_arms_not).
user:ca_arms_not(X, L) :- user:ca_p(X), findall(Y, user:ca_unless(X, Y), L).
user:ca_unless(X, no) :- \+ X = 1.
user:ca_unless(X, Y) :- once(user:ca_q(X, Y)).
user:ca_shape(ca_arms_last).
user:ca_arms_last(X, L) :- user:ca_p(X), findall(Y, user:ca_mixed(X, Y), L).
user:ca_mixed(_, first).
user:ca_mixed(X, Y) :- ( X > 1 -> Y = then ; Y = else ).
% Answers from before the fork of ca_p/1. The test after it drops the branches'
% own, so an earlier one that a branch returned again would show.
user:ca_shape(ca_before).
user:ca_before(X, L) :- user:ca_p(X), findall(Y, ( ( Y = 7 ; Y = 8 ; user:ca_p(Y) ), Y > 6 ), L).
% ca_q/2 is one that findall/3 may fork, but not from inside a condition.
user:ca_shape(ca_in_cond).
user:ca_in_cond(X, L) :- user:ca_p(X), findall(Y, ( user:ca_q(Z, _), Z > X -> Y = Z ; Y = none ), L).
user:ca_shape(ca_in_once).
user:ca_in_once(X, L) :- user:ca_p(X), findall(Y, once(( user:ca_q(Z, Y), Z >= X )), L).
user:ca_shape(ca_in_not).
user:ca_in_not(X, L) :- user:ca_p(X), findall(Y, ( \+ user:ca_q(X, b), Y = X ), L).
% A cut after a call that findall/3 may fork: in the goal, in the clause that
% calls, in the caller of that clause, in an arm, after two calls, and behind a
% meta-call. It has to drop what the call has left.
user:ca_shape(ca_late).
user:ca_late(X, L) :- user:ca_p(X), findall(Y, user:ca_late1(X, Y), L).
user:ca_late1(X, Y) :- user:ca_p(Y), Y >= X, !.
user:ca_shape(ca_late_goal).
user:ca_late_goal(X, L) :- user:ca_p(X), findall(Y, ( user:ca_q(Z, Y), Z >= X, ! ), L).
user:ca_shape(ca_late_caller).
user:ca_late_caller(X, L) :- user:ca_p(X), findall(Y, user:ca_late2(X, Y), L).
user:ca_late2(X, Y) :- user:ca_late3(Y), Y >= X, !.
user:ca_late3(Y) :- user:ca_p(Y).
user:ca_shape(ca_late_arm).
user:ca_late_arm(X, L) :- user:ca_p(X), findall(Y, user:ca_late4(X, Y), L).
user:ca_late4(X, Y) :- user:ca_p(Y), ( Y < X -> true ; ! ).
user:ca_shape(ca_late_two).
user:ca_late_two(X, L) :- user:ca_p(X), findall(Y, user:ca_late5(X, Y), L).
user:ca_late5(X, Y) :- user:ca_p(Z), user:ca_q(Z, Y), Z >= X, !.
user:ca_shape(ca_late_meta).
user:ca_late_meta(X, L) :- user:ca_p(X), findall(Y, user:ca_late6(X, Y), L).
user:ca_late6(X, Y) :- call(ca_p(Y)), Y >= X, !.

% How often a predicate forks on Haskell and Elixir, next to its answers: a call
% with a cut ahead must not, and a cut that does not concern the call must not stop it.
% ca_forks(Name, Forks): Name/2 is queried once, with both arguments unbound.
% The answers have to be the same list, with a fork and without.
:- discontiguous user:ca_forks/2.
% The cut is behind the findall/3.
user:ca_forks(fk_behind, 1).
user:fk_behind(0, L) :- findall(Y, user:ca_p(Y), L), !.
% And in the caller of the clause that has the findall/3.
user:ca_forks(fk_above, 1).
user:fk_above(0, L) :- user:fk_above1(L), !.
user:fk_above1(L) :- findall(Y, user:ca_p(Y), L).
% It has run before the second call: the note goes from true to false.
user:ca_forks(fk_passed, 1).
user:fk_passed(0, L) :- findall(Y, user:fk_passed1(Y), L).
user:fk_passed1(Y) :- user:ca_p(X), X > 1, !, user:ca_q(Z, Y), Z >= X.
% The same after a helper that ends in a tail call and has a cut of its own.
user:ca_forks(fk_helper, 1).
user:fk_helper(0, L) :- findall(Y, user:fk_helper1(Y), L).
user:fk_helper1(Y) :- user:ca_tail2(X), !, user:ca_q(Z, Y), Z > X.
% And with a cut ahead in the caller, whose note that false must not replace.
user:ca_forks(fk_owner, 0).
user:fk_owner(0, L) :- findall(Y, user:fk_owner1(Y), L).
user:fk_owner1(Y) :- user:fk_passed1(Y), !.
% A condition after the call, whose own goal leaves alternatives. Its commit is
% no cut of the clause and drops only those.
user:ca_forks(fk_local, 1).
user:fk_local(0, L) :- findall(Y, user:fk_local1(Y), L).
user:fk_local1(Y) :- user:ca_p(X), ( user:ca_q(Z, Y0), Z >= X -> Y = Y0 ; Y = none ).
% A nested findall/3: a cut in the inner goal and one behind the outer. The
% outer goal forks. The inner call has the cut ahead.
user:ca_forks(fk_inner, 1).
user:fk_inner(0, L) :- findall(X, ( user:ca_q(X, _), findall(Y, ( user:ca_p(Y), ! ), M), M = [1] ), L), !.
% A cut in the outer goal behind the inner findall/3. The outer goal has
% alternatives left when the inner one forks.
user:ca_forks(fk_outer, 1).
user:fk_outer(0, L) :- findall(X, ( user:ca_q(X, _), findall(Y, user:ca_p(Y), M), M = [_|_], ! ), L).
% The same with the cut in the caller of the clause that has the inner one.
user:ca_forks(fk_both, 1).
user:fk_both(0, L) :- findall(X, user:fk_both1(X), L).
user:fk_both1(X) :- user:fk_both2(X), !.
user:fk_both2(X) :- findall(Y, user:ca_p(Y), M), M = [_|_], user:ca_q(X, _).
% A goal that is only known at run time.
user:ca_forks(fk_call, 0).
user:fk_call(0, L) :- findall(Y, user:fk_call1(Y), L).
user:fk_call1(Y) :- user:fk_goal(Y, G), call(G), Y > 1, !.
user:fk_goal(Y, ca_p(Y)).
user:ca_forks(fk_extra, 0).
user:fk_extra(0, L) :- findall(Y, user:fk_extra1(Y), L).
user:fk_extra1(Y) :- user:fk_name(P), call(P, Y), Y > 1, !.
user:fk_name(ca_p).
user:ca_forks(fk_catch, 0).
user:fk_catch(0, L) :- findall(Y, user:fk_catch1(Y), L).
user:fk_catch1(Y) :- user:fk_goal(Y, G), catch(G, _, true), Y > 1, !.
user:ca_forks(fk_exists, 0).
user:fk_exists(0, L) :- findall(Y, user:fk_exists1(Y), L).
user:fk_exists1(Y) :- user:fk_goal(Y, G), _^G, Y > 1, !.
% catch/3 on the way to the aggregate: Haskell runs its goal on its own, so a
% branch of a call in there would not get to the aggregate. The call of ca_p/1
% after it can fork, unless the catch/3 goal has an alternative left.
user:ca_forks(fk_caught, 1).
user:fk_caught(0, L) :- findall(Y, user:fk_caught1(Y), L).
user:fk_caught1(Y) :- catch(fk_third, _, true), user:ca_p(Y).
user:fk_third :- user:ca_p(X), X > 2.
user:ca_forks(fk_caught_left, 0).
user:fk_caught_left(0, L) :- findall(Y, user:fk_caught2(Y), L).
user:fk_caught2(Y) :- catch(fk_second_only, _, true), user:ca_p(Y).
user:fk_second_only :- user:ca_q(7, _).
user:fk_second_only :- user:ca_q(2, _).
user:fk_second_only :- user:ca_q(8, _).

% One branch per clause, each answer once and in clause order. The first clause
% of fk_slow1/1 has the most to do, so its branch ends last.
user:ca_forks(fk_plain, 1).
user:fk_plain(0, L) :- findall(Y, user:ca_q(_, Y), L).
user:ca_forks(fk_slow, 1).
user:fk_slow(0, L) :- findall(Y, user:fk_slow1(Y), L).
user:fk_slow1(Y) :- user:fk_down(3000), user:ca_p(Y).
user:fk_slow1(4).
user:fk_slow1(Y) :- user:ca_q(_, Y).
user:fk_down(0).
user:fk_down(N) :- N > 0, M is N - 1, user:fk_down(M).
% Answers that the aggregate has before the fork come first.
user:ca_forks(fk_before, 1).
user:fk_before(0, L) :- findall(Y, user:fk_before1(Y), L).
user:fk_before1(8).
user:fk_before1(Y) :- user:ca_p(Y).
% A bound first argument: the indexing would send it to one clause, and a
% clause with a variable there has to run as well.
user:ca_forks(fk_bound, 1).
user:fk_bound(0, L) :- findall(Y, user:fk_index(b, Y), L).
user:ca_forks(fk_first, 1).
user:fk_first(0, L) :- findall(Y, user:fk_index(a, Y), L).
user:ca_forks(fk_nokey, 1).
user:fk_nokey(0, L) :- findall(Y, user:fk_index(z, Y), L).
user:ca_forks(fk_unbound, 1).
user:fk_unbound(0, L) :- findall(X, user:fk_index(X, _), L).
user:fk_index(a, 1).
user:fk_index(b, 2).
user:fk_index(a, 3).
user:fk_index(b, 4).
user:ca_forks(fk_vars, 1).
user:fk_vars(0, L) :- findall(Y, user:fk_open(b, Y), L).
user:ca_forks(fk_vars_nokey, 1).
user:fk_vars_nokey(0, L) :- findall(Y, user:fk_open(z, Y), L).
user:fk_open(_, 1).
user:fk_open(b, 2).
user:fk_open(a, 3).
user:fk_open(_, 4).
user:fk_open(b, 5).
user:ca_forks(fk_struct, 1).
user:fk_struct(0, L) :- findall(Y, user:fk_term(g(2), Y), L).
user:fk_term(f(_), 1).
user:fk_term(g(X), X).
user:fk_term(a, 3).
user:fk_term(g(_), 4).
user:fk_term([_|_], 5).
user:ca_forks(fk_second, 1).
user:fk_second(0, L) :- findall(X, user:fk_index(X, 3), L).
% A set of answers that differ in a new variable first. Variables sort by age, and
% SWI-Prolog makes those of the last answer first: with forks, without, and in a
% nested aggregate. Haskell forks from three clauses on, Elixir from two.
user:ca_forks(fk_set, 1).
user:fk_set(0, L) :- aggregate_all(set(T), user:fk_free(T), S), user:fk_names(S, L).
user:ca_forks(fk_set_plain, 0).
user:fk_set_plain(0, L) :- aggregate_all(set(T), user:fk_free1(T), S), user:fk_names(S, L).
user:ca_forks(fk_set_in, 1).
user:fk_set_in(0, L) :- findall(N, user:fk_set_in1(N), L).
user:fk_set_in1(N) :- user:ca_p(_), aggregate_all(set(T), user:fk_free1(T), S), S = [f(_, N)|_].
user:fk_names([], []).
user:fk_names([f(_, N)|T], [N|R]) :- user:fk_names(T, R).
user:fk_free(f(_, a)).
user:fk_free(f(_, b)).
user:fk_free(f(_, c)).
user:fk_free1(f(_, a)).
user:fk_free1(T) :- user:fk_free2(T).
user:fk_free2(f(_, b)).
user:fk_free2(f(_, c)).
% The same answer from two clauses comes twice.
user:ca_forks(fk_twice, 1).
user:fk_twice(0, L) :- findall(Y, user:fk_same(Y), L).
user:fk_same(1).
user:fk_same(2).
user:fk_same(1).
% A clause that throws keeps the clauses in order, also when the predicate is
% declared: the first exception goes to the catch/3 around the findall/3. What a
% branch does with an exception is in branch_ends_script/1. fk_calm throws
% nothing: the wrapper with a cost probe decides on a call that comes back.
user:ca_forks(fk_calm, 0).
user:fk_calm(0, L) :- findall(Y, user:fk_throw1(no, Y), L).
user:ca_forks(fk_throw, 0).
user:fk_throw(0, E) :- catch(fk_throw2(_), E, true).
user:fk_throw2(L) :- findall(Y, user:fk_throw1(yes, Y), L).
clause_body_analysis:order_independent(user:fk_throw1/2).
user:fk_throw1(_, 1).
user:fk_throw1(T, Y) :- user:ca_p(Y), Y > 2, T = yes, throw(second).
user:fk_throw1(_, 3).
user:fk_throw1(yes, _) :- throw(fourth).
% An exception after the call of a predicate that forks. Of two, the first one in
% the order of the clauses comes out, also when a later branch gets there sooner.
% Elixir does not fork here. Haskell does (known_wrong_forks/3 has its count), and
% as often without an exception.
user:ca_forks(fk_after_slow, 0).
user:fk_after_slow(0, E) :- catch(fk_after_slow1(_), E, true).
user:fk_after_slow1(L) :- findall(Y, ( user:fk_even(Y), user:fk_bad(1, Y) ), L).
user:ca_forks(fk_after_answer, 0).
user:fk_after_answer(0, E) :- catch(fk_after_answer1(_), E, true).
user:fk_after_answer1(L) :- findall(Y, ( user:fk_even(Y), user:fk_bad(2, Y) ), L).
user:ca_forks(fk_after_none, 0).
user:fk_after_none(0, L) :- findall(Y, ( user:fk_even(Y), user:fk_bad(9, Y) ), L).
user:fk_even(2).
user:fk_even(4).
user:fk_even(6).
user:fk_bad(1, 2) :- user:fk_count(20000), throw(early).
user:fk_bad(2, 4) :- user:fk_count(20000), throw(early).
user:fk_bad(N, 6) :- N < 9, throw(late).
user:fk_bad(N, Y) :- N > 1, Y < N.
user:fk_count(0).
user:fk_count(N) :- N > 0, M is N - 1, user:fk_count(M).
% Two clauses are too few to fork, also when the second has a label for its body.
user:ca_forks(fk_two, 0).
user:fk_two(0, L) :- findall(Y, user:fk_pair(Y), L).
user:fk_pair(1).
user:fk_pair(2).

% Side effects under findall/3 on Elixir, the only one of the three with output
% builtins. ca_effects(Name, Forks) is like ca_forks/2, and what the clauses
% write has to come out as SWI-Prolog writes it, before the answer. The first
% clause has the most to do before it writes, so its branch would write last.
:- discontiguous user:ca_effects/2.
% In a clause: in an arm, a disjunction, a negation, once/1, a findall/3 goal, a
% predicate that the clause calls, one that this one calls, and by format/1.
user:ca_effects(fx_ite, 0).
user:fx_ite(0, L) :- findall(Y, user:fx_ite1(Y), L).
user:fx_ite1(1) :- user:fk_down(3000), ( user:ca_goal(_) -> write(a) ; true ).
user:fx_ite1(2) :- ( user:ca_goal(_) -> write(b) ; true ).
user:fx_ite1(3) :- ( fail ; write(c) ).
user:ca_effects(fx_local, 0).
user:fx_local(0, L) :- findall(Y, user:fx_local1(Y), L).
user:fx_local1(1) :- user:fk_down(3000), \+ ( write(a), fail ).
user:fx_local1(2) :- once(write(b)).
user:fx_local1(3).
user:ca_effects(fx_nested, 0).
user:fx_nested(0, L) :- findall(Y, user:fx_nested1(Y), L).
user:fx_nested1(1) :- user:fk_down(3000), findall(X, ( user:ca_p(X), write(X) ), _).
user:fx_nested1(2) :- findall(X, ( X = 7, write(X) ), _).
user:fx_nested1(3).
user:ca_effects(fx_called, 0).
user:fx_called(0, L) :- findall(Y, user:fx_called1(Y), L).
user:fx_called1(1) :- user:fk_down(3000), user:fx_say(a).
user:fx_called1(2) :- user:fx_say_line(b).
user:fx_called1(3).
user:fx_say(X) :- write(X).
user:fx_say_line(X) :- user:fx_say(X), nl.
user:ca_effects(fx_format, 0).
user:fx_format(0, L) :- findall(Y, user:fx_format1(Y), L).
user:fx_format1(1) :- user:fk_down(3000), format(a).
user:fx_format1(2) :- format(b).
user:fx_format1(3).
% After a call of a pure predicate, once for each of its answers: in the goal,
% in a predicate called there, in the caller of the clause with the call, in an
% arm, a negation, a findall/3 goal and by a goal that is only known at run time.
user:ca_effects(fx_after, 0).
user:fx_after(0, L) :- findall(Y, ( user:fk_slow1(Y), write(Y) ), L).
user:ca_effects(fx_after_say, 0).
user:fx_after_say(0, L) :- findall(Y, ( user:fk_slow1(Y), user:fx_say(Y) ), L).
user:ca_effects(fx_after_up, 0).
user:fx_after_up(0, L) :- findall(Y, user:fx_up1(Y), L).
user:fx_up1(Y) :- user:fx_up2(Y), write(Y).
user:fx_up2(Y) :- user:fk_slow1(Y).
user:ca_effects(fx_after_arm, 0).
user:fx_after_arm(0, L) :- findall(Y, ( user:fk_slow1(Y), ( Y == 1 -> true ; write(Y) ) ), L).
user:ca_effects(fx_after_not, 0).
user:fx_after_not(0, L) :- findall(Y, ( user:fk_slow1(Y), \+ ( write(Y), fail ) ), L).
user:ca_effects(fx_after_nested, 0).
user:fx_after_nested(0, L) :- findall(Y, ( user:fk_slow1(Y), findall(z, write(Y), _) ), L).
user:ca_effects(fx_after_call, 0).
user:fx_after_call(0, L) :- findall(Y, ( user:fx_goal(Y, G), user:fk_slow1(Y), call(G) ), L).
user:fx_goal(Y, fx_say(Y)).
user:ca_effects(fx_after_catch, 0).
user:fx_after_catch(0, L) :- findall(Y, ( user:fk_slow1(Y), catch(fx_say(Y), _, true) ), L).
% These do not stop a fork: an effect before the call, one behind the findall/3
% and one in the caller of the clause that has it.
user:ca_effects(fx_before, 1).
user:fx_before(0, L) :- findall(Y, ( write(x), user:ca_p(Y) ), L).
user:ca_effects(fx_behind, 1).
user:fx_behind(0, L) :- findall(Y, user:ca_p(Y), L), write(x).
user:ca_effects(fx_above, 1).
user:fx_above(0, L) :- user:fk_above1(L), user:fx_say(x).

% Goals that call/N, catch/3 and \+ get as a term, on Elixir. ca_goals(Name,
% Forks) is like ca_forks/2.
:- discontiguous user:ca_goals/2.
% The goal forks: a predicate with three clauses, called by call/1, by call/2,
% by catch/3, by a catch/3 in another one and by call/1 in it.
user:ca_goals(gl_call, 1).
user:gl_call(0, L) :- user:gl_name(ca_p(Y), Y, G), findall(Y, call(G), L).
user:ca_goals(gl_extra, 1).
user:gl_extra(0, L) :- findall(Y, call(ca_p, Y), L).
user:ca_goals(gl_catch, 1).
user:gl_catch(0, L) :- findall(Y, catch(ca_p(Y), _, true), L).
user:ca_goals(gl_catch2, 1).
user:gl_catch2(0, L) :- findall(Y, catch(catch(ca_p(Y), a, true), b, true), L).
user:ca_goals(gl_catch_call, 1).
user:gl_catch_call(0, L) :- findall(Y, catch(call(ca_p, Y), _, true), L).
user:gl_name(G, _, G).
% A goal in a branch, which succeeds in some of them only, has several answers
% or is a builtin. What follows it runs too.
user:ca_goals(gl_in_branch, 1).
user:gl_in_branch(0, L) :- findall(Y, ( user:ca_p(Y), catch(gl_big(Y), _, true) ), L).
user:ca_goals(gl_twice, 1).
user:gl_twice(0, L) :- findall(X-Y, ( user:ca_p(X), catch(gl_two(Y), _, true) ), L).
user:ca_goals(gl_builtin, 1).
user:gl_builtin(0, L) :-
    findall(Z, ( user:ca_p(Y), catch(Y > 1, _, true), Z is Y * 10, Z < 30 ), L).
user:ca_goals(gl_row, 1).
user:gl_row(0, L) :-
    findall(Y, ( catch(ca_p(X), _, true), catch(true, _, true), catch(gl_two(Y), _, true), X > Y ), L).
user:ca_goals(gl_cond, 1).
user:gl_cond(0, L) :- findall(X, ( user:ca_p(Y), ( catch(gl_big(Y), _, true) -> X = Y ; X = n ) ), L).
user:ca_goals(gl_not, 0).
user:gl_not(0, L) :- findall(Y, user:gl_not1(Y), L).
user:gl_not1(Y) :- user:ca_p(Y), user:gl_name(gl_big(Y), Y, G), \+ G.
user:gl_big(Y) :- Y > 1.
user:gl_two(1).
user:gl_two(2).
% The same without a findall/3 around it: a goal without an answer goes back to
% the one before.
user:ca_goals(gl_back, 0).
user:gl_back(X, Y) :- user:ca_p(X), catch(gl_big(X), _, true), user:gl_two(Y).
user:ca_goals(gl_back_call, 0).
user:gl_back_call(X, 0) :- user:ca_p(X), user:gl_name(X > 1, X, G), call(G).
% findall/3 as a goal, with an answer and without. Its clauses run in order.
user:ca_goals(gl_findall, 0).
user:gl_findall(0, L) :- catch(findall(Y, ca_p(Y), L), _, true).
user:ca_goals(gl_findall_none, 0).
user:gl_findall_none(0, L) :- catch(findall(Y, gl_none(Y), L), _, true).
user:gl_none(Y) :- user:gl_two(Y), Y > 2.
user:ca_goals(gl_findall_fails, 0).
user:gl_findall_fails(0, L) :- catch(findall(z, gl_big(0), L), _, true).
user:ca_goals(gl_findall_builtin, 0).
user:gl_findall_builtin(X, L) :- user:gl_two(X), catch(findall(z, X > 1, L), _, true).
% \+ as the goal: one that fails, a builtin, one that throws, and one that catches
% its own exception and fails then.
user:ca_goals(gl_goal_not, 1).
user:gl_goal_not(0, L) :- findall(Y, ( user:ca_p(Y), catch(\+ gl_big(Y), _, true) ), L).
user:ca_goals(gl_goal_not2, 1).
user:gl_goal_not2(0, L) :- findall(Y, ( user:ca_p(Y), catch(\+ Y > 1, _, true) ), L).
user:ca_goals(gl_goal_not3, 0).
user:gl_goal_not3(0, X) :- catch(\+ gl_throw(2), E, X = E).
user:ca_goals(gl_goal_not4, 0).
user:gl_goal_not4(X, 0) :- user:gl_two(X), call(\+ gl_quiet).
user:gl_quiet :- catch(throw(a), a, fail).
% A cut as the goal drops nothing.
user:ca_goals(gl_cut, 0).
user:gl_cut(X, Y) :- user:gl_two(X), call(!), user:gl_two(Y), catch(!, _, true).
% An exception goes to the catch/3 that is still running. The first one here has
% ended, with an alternative left.
user:ca_goals(gl_after, 0).
user:gl_after(0, X) :- catch(gl_after1(X), E, X = E).
user:gl_after1(X) :- catch(gl_two(X), _, X = wrong), user:gl_throw(X).
user:ca_goals(gl_after_both, 0).
user:gl_after_both(0, X-Y) :- catch(gl_two(X), _, X = wrong), catch(gl_same(X, Y), E, Y = E).
user:gl_same(X, X) :- user:gl_throw(X).
% What the clause has bound before the catch/3 is there after the exception.
user:ca_goals(gl_kept, 0).
user:gl_kept(X, Y) :- user:gl_two(X), catch(gl_kept1(X), _, true), user:gl_name(Y, X, Y), Y = X.
user:gl_kept1(X) :- user:ca_q(Y, _), user:gl_two(Z), Y > X, user:gl_throw(Z), Z > 1.
% The goal is entered again and throws then: its catch/3 is running again.
user:ca_goals(gl_again_plain, 0).
user:gl_again_plain(0, X) :- catch(gl_later(X), E, X = E).
% Nothing takes this exception. The answers before it stay.
user:ca_goals(gl_uncaught, 0).
user:gl_uncaught(0, X) :- user:gl_later(X).
user:ca_goals(gl_again, 0).
user:gl_again(0, L) :- findall(X, catch(gl_later(X), E, X = E), L).
user:ca_goals(gl_again_up, 0).
user:gl_again_up(0, L) :- findall(X, catch(catch(gl_later(X), other, X = wrong), oops(E), X = E), L).
user:ca_goals(gl_again_out, 0).
user:gl_again_out(0, L) :- catch(findall(X, catch(gl_later(X), other, X = wrong), L), E, L = E).
user:gl_later(1).
user:gl_later(X) :- user:gl_two(X), user:gl_throw(X).
user:gl_later(3).
user:gl_throw(X) :- X > 1, throw(oops(X)).
user:gl_throw(_).
% The recovery has answers of its own, fails, throws, or is reached from a
% builtin in the middle of a clause.
user:ca_goals(gl_recovery, 1).
user:gl_recovery(0, L) :- findall(X, catch(throw(a), a, ca_p(X)), L).
user:ca_goals(gl_recovery_fails, 0).
user:gl_recovery_fails(0, X) :- user:gl_two(X), catch(gl_throw(X), _, fail).
user:ca_goals(gl_recovery_throws, 0).
user:gl_recovery_throws(0, X) :- catch(catch(throw(a), a, throw(b)), E, X = E).
user:ca_goals(gl_in_not, 0).
user:gl_in_not(0, X) :- user:gl_name(gl_throw(2), X, G), catch(gl_in_not1(G), E, X = E).
user:gl_in_not1(G) :- \+ \+ G.
% A throw/1 that is only known at run time does not keep the clauses of a
% declared predicate in order. The exception comes after the answers of the
% clauses before it, and the later ones do not count. The catch/3 runs since
% before the fork, within a branch, or both. An answer from before the fork
% stays.
user:ca_goals(gl_fork, 1).
user:gl_fork(0, L) :- findall(X, catch(gl_fork1(X), E, X = E), L).
user:ca_goals(gl_fork_up, 1).
user:gl_fork_up(0, L) :- findall(X, catch(catch(gl_fork1(X), b, X = wrong), oops(2), X = up), L).
user:ca_goals(gl_fork_out, 1).
user:gl_fork_out(0, E) :- catch(gl_fork_out1(_), E, true).
user:gl_fork_out1(L) :- findall(X, catch(gl_fork1(X), b, X = wrong), L).
user:ca_goals(gl_fork_within, 1).
user:gl_fork_within(0, L) :- findall(X, catch(gl_fork2(X), E, X = E), L).
user:ca_goals(gl_fork_later, 1).
user:gl_fork_later(0, L) :- findall(X, ( X = 0 ; catch(gl_fork1(X), E, X = E) ), L).
% Here the first catch/3 has ended in each branch when the second one runs. A
% declaration settles that what comes after the call is not known.
user:ca_goals(gl_fork_left, 1).
user:gl_fork_left(0, E) :- catch(gl_fork_left1(_), E, true).
user:gl_fork_left1(L) :- findall(X, user:gl_fork_left2(X), L).
clause_body_analysis:order_independent(user:gl_fork_left2/1).
user:gl_fork_left2(X) :- catch(gl_fork3(X), _, true), user:gl_raise(X, G), catch(G, 3, true).
clause_body_analysis:order_independent(user:gl_fork1/1).
user:gl_fork1(1).
user:gl_fork1(X) :- user:ca_p(X), user:gl_raise(oops(X), G), catch(G, oops(1), true).
user:gl_fork1(X) :- user:ca_p(X).
user:gl_fork1(_) :- user:gl_raise(b, G), call(G).
clause_body_analysis:order_independent(user:gl_fork2/1).
user:gl_fork2(X) :- user:gl_raise(a, G), catch(G, a, ca_p(X)).
user:gl_fork2(4) :- user:gl_raise(a, G), catch(call(G), E, E = a).
user:gl_fork2(5) :- user:gl_raise(a, G), catch(G, b, true).
user:gl_fork2(6).
clause_body_analysis:order_independent(user:gl_fork3/1).
user:gl_fork3(3).
user:gl_fork3(2).
user:gl_fork3(1).
user:gl_raise(T, throw(T)).
% Out of a findall/3 inside the catch/3, past one that does not take it, and into
% one in an outer findall/3: what the inner findall/3 had is gone, what the outer
% one had stays, and the recovery has two solutions. The inner goal forks, then it
% does not, then the outer one does.
user:ca_goals(gl_nested, 1).
user:gl_nested(0, L) :- findall(X, ( X = first ; catch(gl_nested1(X), oops(_), gl_two(X)) ), L).
user:gl_nested1(L) :- catch(gl_nested2(L), other, L = wrong).
user:gl_nested2(L) :- findall(X, user:gl_fork1(X), L).
user:ca_goals(gl_nested_plain, 0).
user:gl_nested_plain(0, L) :-
    findall(X, ( X = first ; catch(gl_nested_plain1(X), oops(_), gl_two(X)) ), L).
user:gl_nested_plain1(L) :- catch(findall(X, gl_later(X), L), other, L = wrong).
user:ca_goals(gl_nested_fork, 1).
user:gl_nested_fork(0, L) :- findall(X, user:gl_nested_fork1(X), L).
clause_body_analysis:order_independent(user:gl_nested_fork1/1).
user:gl_nested_fork1(first).
user:gl_nested_fork1(X) :- user:gl_nested_fork2(X).
user:gl_nested_fork1(last).
user:gl_nested_fork2(X) :- X = 0 ; catch(gl_nested1(X), oops(_), gl_two(X)).
% What is thrown keeps its values, and a variable that is in it twice is still one
% variable. The branch has a solution before it throws, and a later one throws
% something else.
user:ca_goals(gl_ball, 1).
user:gl_ball(0, L) :- findall(X, catch(gl_ball1(X), b(V, W, K, T), gl_ball2(V, W, K, T, X)), L).
clause_body_analysis:order_independent(user:gl_ball1/1).
user:gl_ball1(first).
user:gl_ball1(early).
user:gl_ball1(X) :- user:gl_ball3(X).
user:gl_ball1(_) :- user:gl_raise(b(9, 9, 9, []), G), call(G).
user:gl_ball3(0).
user:gl_ball3(X) :-
    user:gl_name(K, K, K0), user:gl_raise(b(V, V, K, [K, [V]]), G), K0 = 5,
    catch(G, b(_, _, 6, _), X = wrong).
user:gl_ball2(V, W, K, [K1, [U]], r(V, U, K, K1)) :- user:gl_two(W).
% The same for the lists that a builtin or a findall/3 makes, which are not on
% the heap. A variable in it gets its value after the list is made.
user:ca_goals(gl_ball_list, 1).
user:gl_ball_list(0, L) :- findall(X, catch(gl_ball_list1(X), l(T, V, F), gl_ball_list2(T, V, F, X)), L).
clause_body_analysis:order_independent(user:gl_ball_list1/1).
user:gl_ball_list1(first).
user:gl_ball_list1(second).
user:gl_ball_list1(X) :-
    append([A, V], [V], T), A = 5, findall(f(Y), user:gl_two(Y), F),
    user:gl_raise(l(T, V, F), G), catch(G, l([6|_], _, _), X = wrong).
user:gl_ball_list2(T, V, Fs, r(A, B, C, F)) :- user:gl_two(V), T = [A, B, C], Fs = [F|_].
user:ca_goals(gl_ball_list_plain, 0).
user:gl_ball_list_plain(0, X) :- catch(gl_ball_list1(X), l(T, V, F), gl_ball_list2(T, V, F, X)).
% What the branch has bound in a term of its caller before it throws is undone.
user:ca_goals(gl_ball_older, 1).
user:gl_ball_older(0, L) :- user:gl_name(c(V, V), V, C), findall(X, catch(gl_older1(C, X), b, gl_older2(C, X)), L).
clause_body_analysis:order_independent(user:gl_older1/2).
user:gl_older1(_, first).
user:gl_older1(c(1, _), X) :- user:gl_raise(b, G), catch(G, a, X = wrong).
user:gl_older1(_, last).
user:gl_older2(C, C) :- C = c(7, _).
user:ca_goals(gl_copy, 0).
user:gl_copy(0, r(A1, B1, C1, V1, B)) :-
    append([A, B], [B], T), A = 5, copy_term(c(T, B), c([A1, B1, C1], V1)), user:gl_two(V1), B = old.

% A solution that an aggregate has is a copy too: its variables have the values
% that they had, or are new ones, not those of the other solutions, and a later
% copy_term/2 or throw/1 can copy it again.
user:ca_goals(gl_all_list, 0).
user:gl_all_list(0, L) :- findall(T, ( append([A], [2], T), user:gl_two(A) ), L).
user:ca_goals(gl_all_vars, 0).
user:gl_all_vars(0, r(P, Q, R)) :-
    findall(T, user:gl_all_vars1(T), L), L = [A, B], A = t(_, x, P, 9), B = t(_, Q, y, R), R = z.
user:gl_all_vars1(t(U, V, V, _)) :- user:gl_two(U).
user:ca_goals(gl_all_set, 0).
user:gl_all_set(0, N) :- setof(T, gl_all_set1(T), L), length(L, N).
user:gl_all_set1(f(_)) :- user:gl_two(_).
user:ca_goals(gl_all_copy, 0).
user:gl_all_copy(0, r(A, B, C, D)) :-
    findall(X, user:gl_all_copy1(X), L), copy_term(L, M), L = [A, B], M = [C, D],
    A = 1, B = 2, C = 3, D = 4.
user:gl_all_copy1(_) :- user:gl_two(_).
user:ca_goals(gl_all_ball, 0).
user:gl_all_ball(0, r(A, B, L)) :-
    findall(X, user:gl_all_set1(X), L), user:gl_raise(l(L), G), catch(G, l(M), M = [f(A), f(B)]),
    L = [f(3), f(4)], A = 1, B = 2.
user:ca_goals(gl_all_apart, 0).
user:gl_all_apart(Y, L) :- findall(X, user:gl_free1(X, Y), L), L = [1], Y = 2.
% With bagof/3 and setof/3 the goal can make a free variable and one of the
% template the same. Then they are the same in the answer too, for each group, and
% in a copy of it.
user:ca_goals(gl_free_bag, 0).
user:gl_free_bag(Y, R) :- bagof(X, gl_free1(X, Y), L), L = [Z], ( Z == Y -> R = same ; R = other ), Y = 0.
user:ca_goals(gl_free_set, 0).
user:gl_free_set(Y, R) :- setof(X, gl_free1(X, Y), L), L = [Z], ( Z == Y -> R = same ; R = other ), Y = 0.
user:ca_goals(gl_free_bag_bind, 0).
user:gl_free_bag_bind(Y, L) :- bagof(X, gl_free1(X, Y), L), Y = 1.
user:ca_goals(gl_free_set_bind, 0).
user:gl_free_set_bind(Y, L) :- setof(X, gl_free1(X, Y), L), L = [2].
user:gl_free1(X, X).
user:ca_goals(gl_free_groups, 0).
user:gl_free_groups(K-Y, L) :- bagof(X, gl_free2(X, K, Y), L), Y = 0.
user:gl_free2(X, K, X) :- user:gl_two(K).
user:ca_goals(gl_free_copy, 0).
user:gl_free_copy(Y, r(A, B)) :-
    bagof(X, gl_free3(X, Y), L), copy_term(L-Y, M-W), L = [f(1, Y, A)|_], Y = 3, M = [f(5, _, B)|_], W = 6.
user:ca_goals(gl_free_ball, 0).
user:gl_free_ball(Y, r(C, D)) :-
    bagof(X, gl_free3(X, Y), L), user:gl_raise(l(L, Y), G), catch(G, l(M, D), true),
    M = [f(1, 2, C)|_], Y = 9.
user:gl_free3(f(A, B, A), B) :- user:gl_two(_).
user:ca_goals(gl_all_bag, 0).
user:gl_all_bag(X, L) :- bagof(Y, gl_all_bag1(Y, X), L), X = 0.
user:gl_all_bag1(1, _).
user:gl_all_bag1(2, _).

goal_helpers([ca_p/1, ca_q/2, gl_name/3, gl_not1/1, gl_big/1, gl_two/1, gl_none/1, gl_quiet/0,
              gl_after1/1, gl_same/2, gl_kept1/1, gl_later/1, gl_throw/1, gl_in_not1/1,
              gl_fork1/1, gl_fork2/1, gl_fork3/1, gl_fork_out1/1, gl_fork_left1/1,
              gl_fork_left2/1, gl_raise/2, gl_nested1/1, gl_nested2/1, gl_nested_plain1/1,
              gl_nested_fork1/1, gl_nested_fork2/1, gl_ball3/1,
              gl_ball1/1, gl_ball2/5, gl_ball_list1/1, gl_ball_list2/4, gl_older1/2, gl_older2/2,
              gl_all_vars1/1, gl_all_set1/1, gl_all_copy1/1, gl_all_bag1/2,
              gl_free1/2, gl_free2/3, gl_free3/2]).

effect_helpers([ca_p/1, ca_q/2, ca_goal/1, fk_slow1/1, fk_down/1, fk_above1/1, fx_ite1/1,
                fx_local1/1, fx_nested1/1, fx_called1/1, fx_say/1, fx_say_line/1, fx_format1/1,
                fx_up1/1, fx_up2/1, fx_goal/2]).

fork_helpers([ca_p/1, ca_q/2, ca_goal/1, ca_tail2/1, fk_above1/1, fk_passed1/1, fk_local1/1, fk_helper1/1,
              fk_owner1/1, fk_both1/1, fk_both2/1, fk_call1/1, fk_goal/2, fk_extra1/1, fk_name/1,
              fk_catch1/1, fk_exists1/1, fk_caught1/1, fk_third/0, fk_caught2/1,
              fk_second_only/0, fk_slow1/1, fk_down/1, fk_before1/1, fk_index/2,
              fk_open/2, fk_free/1, fk_free1/1, fk_free2/1, fk_names/2, fk_set_in1/1, fk_term/2, fk_same/1, fk_throw1/2, fk_throw2/1, fk_pair/1,
              fk_after_slow1/1, fk_after_answer1/1, fk_even/1, fk_bad/2, fk_count/1]).

% known_wrong(Target, Name, Answers): what the target gives for a reason of its
% own. The test fails when that changes, also when it comes right.
% haskell: call/1 in a clause that findall/3 runs has no answer (2026-12-27).
known_wrong(haskell, ca_late_meta, ["1 []", "2 []", "3 []"]).

% The same for the predicates of ca_forks/2, with the number of forks.
% haskell: call/N, (^)/2, and catch/3 with a goal that has arguments, find no
% predicate to call (2026-12-27).
known_wrong_forks(haskell, fk_call, ["0 []", "forks 0"]).
known_wrong_forks(haskell, fk_extra, ["0 []", "forks 0"]).
known_wrong_forks(haskell, fk_catch, ["0 []", "forks 0"]).
known_wrong_forks(haskell, fk_exists, ["0 []", "forks 0"]).
% haskell: catch/3 gives the first answer of its goal only, so nothing of it is
% left when the next call forks.
known_wrong_forks(haskell, fk_caught_left, ["0 [1,2,3]", "forks 1"]).
% haskell: right answers, and a fork before a goal that may throw.
known_wrong_forks(haskell, fk_after_slow, ["0 early", "forks 1"]).
known_wrong_forks(haskell, fk_after_answer, ["0 early", "forks 1"]).
known_wrong_forks(haskell, fk_after_none, ["0 [2,4,6]", "forks 1"]).
% elixir, both wrappers: this is not wrong. The goal of catch/3 is not run on its
% own there, so its clauses fork, and no alternative is left.
known_wrong_forks(Options, fk_caught_left, ["0 [1,2,3]", "forks 1"]) :- is_list(Options).
% With a cost probe the first call decides when it comes back. These do not: they
% end in an exception.
known_wrong_forks([runtime_cost_probe(_) | _], gl_fork_within, ["0 [1,2,3,4,a]", "forks 0"]).
known_wrong_forks([runtime_cost_probe(_) | _], gl_fork_left, ["0 2", "forks 0"]).
% elixir, both wrappers: new variables sort first answer first, and a list of terms
% that a set gave finds no answer in fk_names/2. Not looked into (2026-12-28).
known_wrong_forks(Options, Name, ["forks 0"]) :-
    is_list(Options), memberchk(Name, [fk_set, fk_set_plain]).
known_wrong_forks(Options, fk_set_in, ["0 [a,a,a]", "forks 1"]) :- is_list(Options).

shapes(Names) :- findall(N, user:ca_shape(N), Names).

helpers([ca_p/1, ca_q/2, ca_goal/1, ca_tail2/1, ca_branch1/2, ca_arm1/2, ca_fail1/2,
         ca_cond1/2, ca_genuine1/2, ca_spelled1/2, ca_down/2, ca_open/2, ca_flat/2,
         ca_forkable/2, ca_forced/2, ca_pick/2, ca_either/2, ca_unless/2, ca_mixed/2,
         ca_late1/2, ca_late2/2, ca_late3/1, ca_late4/2, ca_late5/2, ca_late6/2]).

predicates(Preds) :-
    shapes(Names),
    findall(N/2, member(N, Names), Shapes),
    helpers(Helpers),
    append(Shapes, Helpers, Preds).

% --- what SWI-Prolog answers ----------------------------------------------

expected(Name, Lines) :-
    Goal =.. [Name, X, Y],
    findall(Line, ( call(user:Goal), answer_line(X, Y, Line) ), Lines).

answer_line(X, Y, Line) :-
    term_text(X, XT), term_text(Y, YT),
    format(string(Line), "~w ~w", [XT, YT]).

term_text(T, Text) :- is_list(T), !,
    maplist(term_text, T, Ts), atomic_list_concat(Ts, ',', In), format(atom(Text), '[~w]', [In]).
term_text(T, Text) :- compound(T), !,
    T =.. [F|As], maplist(term_text, As, Ts), atomic_list_concat(Ts, ',', In),
    format(atom(Text), '~w(~w)', [F, In]).
term_text(T, T).

% --- the targets -----------------------------------------------------------

target_exe(haskell, cabal).
target_exe(elixir, elixir).
target_exe(elixir_probe, elixir).
target_exe(scala, scalac).

active(Target) :-
    (   getenv('CUT_ANSWERS_TARGETS', V), V \== ''
    ->  split_string(V, ",", " ", Names),
        atom_string(Target, Name), memberchk(Name, Names)
    ;   target_exe(Target, Exe),
        catch(absolute_file_name(path(Exe), _, [access(execute), file_errors(fail)]), _, fail)
    ).

% answers(+Target, +Dir, -Text): lines "== name", one line per answer.
answers(elixir, Dir, Text) :-
    elixir_answers([], Dir, Text).
% The other wrapper: it times the first call of a predicate under findall/3 and
% then decides. With this threshold every later call forks.
answers(elixir_probe, Dir, Text) :-
    elixir_answers([runtime_cost_probe(-1)], Dir, Text).
answers(haskell, Dir, Text) :-
    predicates(Preds),
    haskell_project(Preds, Dir),
    shapes(Names),
    haskell_run(Names, Dir, Text).
answers(scala, Dir, Text) :-
    predicates(Preds),
    findall(user:P, member(P, Preds), Qual),
    write_wam_scala_project(Qual, [package('generated.cut_answers'),
                                   runtime_package('generated.cut_answers'),
                                   module_name('cut-answers')], Dir),
    directory_file_path(Dir, classes, Classes), make_directory_path(Classes),
    driver_file(Dir, 'src/CutAnswers.scala', scala),
    directory_file_path(Dir, src, Src),
    findall(F, ( directory_member(Src, R, [extensions([scala]), recursive(true)]),
                 directory_file_path(Src, R, F) ), Sources),
    run(scalac, ['-d', Classes|Sources], Dir, _),
    shapes(Names),
    run(scala, ['-cp', Classes, 'generated.cut_answers.CutAnswers'|Names], Dir, Text).

haskell_project(Preds, Dir) :-
    findall(user:P, member(P, Preds), Qual),
    write_wam_haskell_project(Qual, [no_kernels(true), module_name('uw-hs-cut'),
                                     use_hashmap(false)], Dir),
    driver_file(Dir, 'src/Main.hs', haskell).

% The code runs in both forms: with labels, and with the addresses that a
% generated program puts in their place at the start, on one core and on four.
% All must print the same.
haskell_run(Names, Dir, Text) :-
    run(cabal, ['build', '-v0'], Dir, _),
    findall(Form/Cores-T,
            ( member(Cores, ['-N1', '-N4']), member(Form, [addresses, labels]),
              append([run, '-v0', 'uw-hs-cut', --, Form|Names], ['+RTS', Cores], Args),
              run(cabal, Args, Dir, T) ),
            Runs),
    Runs = [_-Text|_],
    (   forall(member(_-T1, Runs), T1 == Text) -> true
    ;   throw(error(cut_answers_forms_differ(Runs), _))
    ).

% Make the generated runtime print a line for each fork.
haskell_note_forks(Dir) :-
    directory_file_path(Dir, 'src/WamRuntime.hs', Path),
    read_file_to_string(Path, Text0, [encoding(utf8)]),
    Fork = "  in finalizeAggregate combined",
    (   sub_string(Text0, B, L, A, Fork), \+ ( sub_string(Text0, B1, _, _, Fork), B1 =\= B )
    ->  sub_string(Text0, 0, B, _, Before), Start is B + L, sub_string(Text0, Start, A, 0, After)
    ;   throw(error(cut_answers_fork_line(Path), _))
    ),
    setup_call_cleanup(open(Path, write, S, [encoding(utf8)]),
        format(S, "~w  in unsafePerformIO (putStrLn (\"fork at \" ++ show (wsPC s)))\n\c
                   \s    `seq` finalizeAggregate combined~w", [Before, After]),
        close(S)).

elixir_answers(Options, Dir, Text) :-
    predicates(Preds),
    elixir_project(Preds, Options, Dir),
    driver_file(Dir, 'answers.exs', elixir),
    shapes(Names),
    run(elixir, ['answers.exs'|Names], Dir, Text).

elixir_project(Preds, Options, Dir) :-
    findall(P-W, ( member(P, Preds),
                   compile_predicate_to_wam(user:P, [ite_use_y_level(true) | Options], W) ), Pairs),
    write_wam_elixir_project(Pairs, [module_name('cut_answers'), emit_mode(lowered),
                                     source_module(user), ite_use_y_level(true) | Options], Dir).

driver_file(Dir, Rel, Target) :-
    directory_file_path(Dir, Rel, Path),
    driver(Target, Text),
    setup_call_cleanup(open(Path, write, S, [encoding(utf8)]), write(S, Text), close(S)).

run(Exe, Args, Dir, Out) :-
    directory_file_path(Dir, 'answers.err', ErrFile),
    setup_call_cleanup(open(ErrFile, write, Err),
        ( process_create(path(Exe), Args, [cwd(Dir), stdout(pipe(O)), stderr(stream(Err)),
                                           process(Pid)]),
          read_string(O, _, Out), close(O), process_wait(Pid, Status) ),
        close(Err)),
    (   Status == exit(0) -> true
    ;   read_file_to_string(ErrFile, ErrText, []),
        throw(error(cut_answers_run_failed(Exe, Status, ErrText), _))
    ).

driver(elixir, '
Code.require_file("lib/wam_runtime.ex", __DIR__)
Code.require_file("lib/wam_dispatcher.ex", __DIR__)
for f <- File.ls!(Path.join(__DIR__, "lib")), String.ends_with?(f, ".ex"),
    f not in ["wam_runtime.ex", "wam_dispatcher.ex"],
    do: Code.require_file("lib/" <> f, __DIR__)

defmodule Answers do
  def text(s, v) do
    case WamRuntime.deref_var(s, v) do
      l when is_list(l) -> "[" <> Enum.map_join(l, ",", &text(s, &1)) <> "]"
      {:unbound, _} -> "_"
      {:ref, addr} -> struct_text(s, addr)
      # The form of a structure in what a findall/3 has collected.
      {:struct, name, args} ->
        hd(String.split(name, "/")) <> "(" <> Enum.map_join(args, ",", &text(s, &1)) <> ")"
      other -> to_string(other)
    end
  end

  defp struct_text(s, addr) do
    {:str, name} = Map.get(s.heap, addr)
    [f, n] = String.split(name, "/")
    args = for i <- 1..String.to_integer(n), do: text(s, Map.get(s.heap, addr + i))
    if f in [".", "[|]"], do: cons(args), else: f <> "(" <> Enum.join(args, ",") <> ")"
  end

  defp cons([h, "[]"]), do: "[" <> h <> "]"
  defp cons([h, "[" <> t]), do: "[" <> h <> "," <> t

  def all({:ok, s}, left) when left > 0 do
    IO.puts(text(s, s.regs[1]) <> " " <> text(s, s.regs[2]))
    all(WamRuntime.next_solution(s), left - 1)
  end
  def all(:fail, _), do: :ok
  def all(other, _), do: IO.puts("odd end: " <> String.slice(inspect(other), 0, 60))
end

# With FORKS set, the last line says how often a parallel wrapper has run its
# clauses as branches. The first round is not shown: the
# wrapper with a cost probe never forks the first call of a predicate.
fork = {WamRuntime, :run_branches, 2}
forks = System.get_env("FORKS")
module = fn name -> Module.concat(["CutAnswers", Macro.camelize(name)]) end
if forks,
  do: for(name <- System.argv(), do: module.(name).run([{:unbound, make_ref()}, {:unbound, make_ref()}]))
if forks, do: IO.puts("ROUND 2")
for name <- System.argv() do
  IO.puts("== " <> name)
  mod = module.(name)
  if forks, do: 1 = :erlang.trace_pattern(fork, true, [:local, :call_count])
  Answers.all(mod.run([{:unbound, make_ref()}, {:unbound, make_ref()}]), 50)
  if forks, do: IO.puts("forks #{elem(:erlang.trace_info(fork, :call_count), 1)}")
end
').
driver(haskell, '
module Main where
import qualified Data.Map.Strict as Map
import qualified Data.IntMap.Strict as IM
import Data.Array (listArray)
import Data.List (intercalate)
import System.Environment (getArgs)
import WamTypes
import WamRuntime
import Predicates
import Lowered (loweredPredicates)

text :: IM.IntMap Value -> Value -> String
text b v = case derefVar b v of
  Atom i     -> name i
  Integer n  -> show n
  VList vs   -> "[" ++ intercalate "," (map (text b) vs) ++ "]"
  Str f [h, t] | name f `elem` ["[|]", ".", "[|]/2", "./2"] -> cons (text b h) (text b t)
  Str f as   -> takeWhile (/= (toEnum 47)) (name f) ++ "(" ++ intercalate "," (map (text b) as) ++ ")"
  Unbound _  -> "_"
  other      -> show other
  where name i = IM.findWithDefault ("?" ++ show i) i (itReverse compileTimeAtomTable)
        cons h "[]"      = "[" ++ h ++ "]"
        cons h (_ : t)   = "[" ++ h ++ "," ++ t
        cons h []        = h

main :: IO ()
main = getArgs >>= \\(form : names) -> mapM_ (one (context form)) names
  where
    code "labels" = allCode
    code _        = resolveCallInstrs allLabels [] allCode
    context form = WamContext
      { wcCode = listArray (1, length allCode) (code form), wcLabels = allLabels
      , wcForeignFacts = Map.empty, wcForeignConfig = Map.empty
      , wcLoweredPredicates = loweredPredicates, wcInternTable = compileTimeAtomTable
      , wcFfiFacts = Map.empty, wcFfiWeightedFacts = Map.empty
      , wcInlineFacts = Map.empty, wcFactSources = Map.empty, wcEdgeLookups = Map.empty }
    one ctx key = do
      putStrLn ("== " ++ key)
      let start = emptyState { wsPC = allLabels Map.! (key ++ "/2"), wsCP = 0
                             , wsVarCounter = 1000
                             , wsRegs = IM.fromList [(1, Unbound 998), (2, Unbound 999)] }
      go ctx (50 :: Int) (run ctx start)
    go ctx n (Just s) | n > 0 = do
      putStrLn (text (wsBindings s) (Unbound 998) ++ " " ++ text (wsBindings s) (Unbound 999))
      go ctx (n - 1) (backtrack s >>= run ctx)
    go _ _ _ = return ()
').
driver(scala, '
package generated.cut_answers
import WamRuntime._
object CutAnswers {
  private val names = GeneratedProgram.sharedProgram.internTable
  def text(t: WamTerm): String = t match {
    case Atom(i)    => names.stringOf(i)
    case IntTerm(n) => n.toString
    case Struct(f, 2, a) if names.stringOf(f).startsWith("[|]") =>
      val (h, r) = (text(a(0)), text(a(1)))
      if (r == "[]") s"[$h]" else s"[$h,${r.drop(1)}"
    case Struct(f, _, a) =>
      names.stringOf(f).takeWhile(_ != (47: Char)) + a.map(text).mkString("(", ",", ")")
    case other      => "_"
  }
  def main(args: Array[String]): Unit = args.foreach { key =>
    println("== " + key)
    val program = GeneratedProgram.sharedProgram
    val s = newState(program.dispatch(key + "/2"), Array.empty[WamTerm])
    val (x, y) = (freshVar(s), freshVar(s))
    s.regs(1) = x
    s.regs(2) = y
    var live = run(s, program)
    var left = 50
    while (live && left > 0) {
      println(text(deepDeref(s, x)) + " " + text(deepDeref(s, y)))
      left -= 1
      backtrack(s)
      live = s.status != Failed && run(s, program)
    }
  }
}
').

sections(Text, Sections) :-
    split_string(Text, "\n", "\r ", Lines0),
    exclude(==(""), Lines0, Lines),
    sections_(Lines, Sections).

% Fails when the output does not start with a header.
sections_([], []).
sections_([L|Ls], [Name-Answers|Rest]) :-
    string_concat("== ", N, L), atom_string(Name, N),
    append(Answers, Tail, Ls), ( Tail = [] ; Tail = [H|_], string_concat("== ", _, H) ), !,
    sections_(Tail, Rest).

check(Target) :-
    tmp_file(cut_answers, Dir), make_directory_path(Dir),
    setup_call_cleanup(true, answers(Target, Dir, Text), delete_directory_and_contents(Dir)),
    (   sections(Text, Sections) -> true
    ;   throw(error(cut_answers_output(Target, Text), _))
    ),
    shapes(Names),
    % One section for each predicate, in order: no more, no fewer, none twice.
    pairs_keys(Sections, Got),
    (   Got == Names -> true
    ;   throw(error(cut_answers_sections(Target, expected(Names), got(Got)), _))
    ),
    findall(differs(Name, expected(E), got(G)),
            ( member(Name-G, Sections),
              ( known_wrong(Target, Name, E) -> true ; expected(Name, E) ),
              G \== E ),
            Bad),
    (   Bad == [] -> true
    ;   throw(error(cut_answers(Target, Bad), _))
    ).

% Which notes about a cut count for a call under findall/3: the ones in the env
% frames that the findall goal has pushed, and in the frame of its own clause.
% The frames below go on when the findall/3 is done, so a cut there must not
% stop the parallel run. A wrong list of answers would not show that.
env_frames_script('
Code.require_file("wam_runtime.ex", __DIR__)
env = fn ahead -> WamRuntime.note_order_ahead(%{stack: [%{cp: nil}]}, ahead).stack |> hd() end
ask = fn pushed, outer ->
  frame = %{agg_type: :findall, stack: outer}
  IO.puts(WamRuntime.order_ahead?(%{choice_points: [frame], stack: pushed ++ outer}))
end
{cut, no, plain, ctx} = {env.(true), env.(false), %{cp: nil}, {:write_ctx, 2}}
ask.([], [cut, no])
ask.([plain, cut, no], [no])
ask.([ctx, cut], [ctx, plain])
ask.([], [no, cut])
ask.([plain, no], [ctx, no, cut])
ask.([], [plain])
ask.([], [])
again = WamRuntime.note_order_ahead(%{stack: [ctx, cut, cut]}, false).stack
IO.puts(again == [ctx, no, cut])
').

% The check before a fork on Haskell, on code and frames made by hand. A line for
% each case that does not come out as it should, and the number of cases.
haskell_scan('
module Main where
import qualified Data.Map.Strict as Map
import qualified Data.IntMap.Strict as IM
import WamTypes
import WamRuntime

main :: IO ()
main = do
  mapM_ putStrLn [name | (name, want, got) <- cases, want /= got]
  putStrLn (show (length cases) ++ " cases")
  where cases = scans ++ frames

scan :: [(String, Int)] -> [Instruction] -> Bool
scan labels code = cutAhead (mkContext code (Map.fromList labels)) 1

cut, true :: Instruction
cut = BuiltinCall "!/0" 0
true = BuiltinCall "true/0" 0

scans :: [(String, Bool, Bool)]
scans =
  [ ("plain", False, scan [] [Deallocate, Proceed])
  , ("cut", True, scan [] [true, cut, Proceed])
  , ("cut after the end", False, scan [] [Proceed, cut])
  , ("cut after a tail call", False, scan [] [Execute "p/1", cut])
  , ("cut after fail", False, scan [] [BuiltinCall "fail/0" 0, cut])
  ] ++
  -- Only the target at 4 reaches the cut.
  [ (name, True, scan [("there", 4)] [i, true, Proceed, cut, Proceed]) | (name, i) <- branches ] ++
  -- Only the next instruction reaches it.
  [ (name ++ ", next", True, scan [("there", 4)] [i, cut, Proceed, true, Proceed])
  | (name, i) <- branches, take 4 name /= "Jump" ] ++
  [ (name ++ ", none", False, scan [("there", 4)] [i, true, Proceed, true, Proceed])
  | (name, i) <- branches ] ++
  [ (name ++ ", lost", True, scan [] [i, true, Proceed, true, Proceed]) | (name, i) <- lost ] ++
  [ ("cut in a later aggregate", False
    , scan [] [BeginAggregate "collect" 1 2, cut, EndAggregate 1, Proceed])
  , ("cut in a nested one", False
    , scan [] [ BeginAggregate "collect" 1 2, BeginAggregate "collect" 3 4, EndAggregate 3, cut
              , EndAggregate 1, Proceed ])
  , ("cut behind a later aggregate", True
    , scan [] [BeginAggregate "collect" 1 2, true, EndAggregate 1, cut, Proceed])
  , ("cut behind this aggregate", False, scan [] [true, EndAggregate 1, cut, Proceed])
  , ("loop", False, scan [] [true, JumpPc 1])
  , ("loop with a level", False, scan [] [GetLevel 201, TryMeElsePc 1, Cut 201, JumpPc 1])
  , ("loop and a cut", True, scan [] [TryMeElsePc 3, JumpPc 1, cut])
  , ("condition opened here", False
    , scan [] [GetLevel 201, TryMeElsePc 5, Cut 201, Proceed, TrustMe, Proceed])
  , ("condition opened before", True, scan [] [Cut 201, Proceed])
  , ("level of another one", True, scan [] [GetLevel 202, Cut 201, Proceed])
  , ("level on one way only", True
    , scan [] [TryMeElsePc 4, GetLevel 201, JumpPc 5, TrustMe, Cut 201, Proceed])
  , ("CutIte", True, scan [] [TryMeElsePc 4, CutIte, Proceed, TrustMe, Proceed])
  , ("runs off the code", True, scan [] [true])
  ]

branches, lost :: [(String, Instruction)]
branches =
  [ ("Jump", Jump "there"), ("JumpPc", JumpPc 4)
  , ("TryMeElse", TryMeElse "there"), ("TryMeElsePc", TryMeElsePc 4)
  , ("RetryMeElse", RetryMeElse "there"), ("RetryMeElsePc", RetryMeElsePc 4)
  , ("ParTryMeElse", ParTryMeElse "there"), ("ParTryMeElsePc", ParTryMeElsePc 4)
  , ("ParRetryMeElse", ParRetryMeElse "there"), ("ParRetryMeElsePc", ParRetryMeElsePc 4)
  , ("SwitchOnConstant", SwitchOnConstant (Map.fromList [(Integer 1, "there")]))
  , ("SwitchOnConstantPc", SwitchOnConstantPc (IM.fromList [(1, 4)])) ]
lost =
  [ ("Jump", Jump "there"), ("JumpPc", JumpPc 9), ("TryMeElse", TryMeElse "there")
  , ("TryMeElsePc", TryMeElsePc 0), ("RetryMeElse", RetryMeElse "there")
  , ("ParTryMeElse", ParTryMeElse "there"), ("ParRetryMeElse", ParRetryMeElse "there")
  , ("SwitchOnConstant", SwitchOnConstant (Map.fromList [(Integer 1, "there")]))
  , ("SwitchOnConstantPc", SwitchOnConstantPc (IM.fromList [(1, -1)])) ]

-- A return to 1 meets no cut, a return to 2 does. The frames in the second list
-- are there since before the aggregate.
frames :: [(String, Bool, Bool)]
frames =
  [ ("no frame", True, keeps 1 [] [])
  , ("no frame, cut", False, keeps 2 [] [])
  , ("no frame, cut below", True, keeps 1 [] [2, 2])
  , ("one frame", True, keeps 1 [1] [2])
  , ("one frame, cut after the call", False, keeps 2 [1] [])
  , ("one frame, cut after it", False, keeps 1 [2] [1])
  , ("three frames", True, keeps 1 [1, 1, 1] [2])
  , ("three frames, cut after the last", False, keeps 1 [1, 1, 2] [1])
  , ("three frames, cut after the second", False, keeps 1 [1, 2, 1] [1])
  , ("goal run on its own", False, keeps 0 [1] [])
  , ("caller run on its own", False, keeps 1 [0] [])
  , ("return behind the code", False, keeps 9 [] [])
  , ("return before the code", False, keeps (-1) [] [])
  , ("frame behind the code", False, keeps 1 [9] [])
  , ("a frame is missing", False, forkKeepsAnswers ctx (state 1 [1]) { wsCPs = [agg [1, 1]] })
  , ("no frames left", False, forkKeepsAnswers ctx (state 1 []) { wsCPs = [agg [1]] })
  , ("no aggregate", False, forkKeepsAnswers ctx (state 1 [1])) ]
  where
    ctx = mkContext [Proceed, cut, Proceed] Map.empty
    env pc = EnvFrame pc IM.empty 0
    state cp pcs = emptyState { wsCP = cp, wsStack = map env pcs }
    keeps cp pushed outer =
      forkKeepsAnswers ctx (state cp (pushed ++ outer)) { wsCPs = [agg outer], wsCPsLen = 1 }
    agg outer = ChoicePoint
      { cpNextPC = 0, cpRegs = IM.empty, cpStack = map env outer, cpCP = 0, cpTrailLen = 0
      , cpHeapLen = 0, cpBindings = IM.empty, cpCutBar = 0, cpBuiltin = Nothing
      , cpLevels = IM.empty
      , cpAggFrame = Just (AggFrame "collect" 1 2 3 [] MergeFindall emptyInternTable) }
').

% What run_branches/2 does with each way that a branch can end. The first one
% is slower than the time limit that Task.async_stream has by default.
branch_ends_script('
Code.require_file("wam_runtime.ex", __DIR__)
state = %{choice_points: [%{agg_type: :findall}], stack: [%{catch: :outer}, %{cp: nil}]}
done = fn list -> fn _ -> {:branch_exhausted, list} end end
ask = fn branches ->
  try do
    case WamRuntime.run_branches(branches, state) do
      list when is_list(list) -> IO.puts("list " <> Enum.join(list, ","))
      threw -> IO.puts(inspect(threw))
    end
  catch
    :error, e -> IO.puts("error " <> Exception.message(e))
    kind, reason -> IO.puts("#{kind} #{inspect(reason)}")
  end
end
ask.([fn _ -> Process.sleep(5500); {:branch_exhausted, [1, 2]} end, done.([]), done.([3])])
ask.([done.([1]), fn _ -> throw({:return, {:branch_exhausted, [2]}}) end])
ask.([done.([1]), fn _ -> {:ok, %{}} end])
ask.([done.([1]), fn _ -> throw({:return, :fail}) end])
ask.([done.([1]), fn _ -> throw({:fail, %{}}) end])
ask.([done.([1]), fn _ -> raise "broken" end])
ask.([done.([1]), fn _ -> exit(:gone) end])
ask.([done.([1]), fn _ -> Process.sleep(50); throw({:branch_throw, [2, 3], :outer, "a", %{}, 0}) end,
      done.([4]), fn _ -> throw({:branch_throw, [], :none, "b", %{}, 0}) end])
ask.([fn s -> {:branch_exhausted, hd(s.choice_points).branch_catches} end])
').
branch_ends([ "list 1,2,3", "list 1,2",
              "error a parallel branch ended before its alternatives were used up",
              "error a parallel branch ended before its alternatives were used up",
              "error a parallel branch failed outside its aggregate",
              "error broken", "exit :gone", "{:threw, [1, 2, 3], :outer, \"a\", %{}, 0}", "list outer" ]).

% What the runtime does with an exception when the state is not what it has to be.
% The catch/3 was called with an aggregate frame and one choice point below it.
catch_state_script('
Code.require_file("wam_runtime.ex", __DIR__)
defmodule WamDispatcher do
  def call(pred, s), do: IO.puts("#{pred} #{length(s.choice_points)} #{inspect(hd(s.choice_points)[:agg_accum])} #{s.trail_len}")
end
agg = %{agg_type: :findall, agg_accum: [], agg_witness_accum: [], trail_len: 0, regs: %{1 => "r"}}
other = %{pc: 7, regs: %{}}
frame = %{catch: make_ref(), catcher: {:unbound, make_ref()}, recovery: "done", cp: nil,
          cut_point: [agg, other], trail_len: 2, regs: %{}, y_regs: %{}}
trail = for n <- [3, 2, 1], do: {n, :not_set}
state = struct!(WamRuntime.WamState, regs: %{1 => "ball"}, stack: [frame, %{cp: nil}],
          heap_len: 5, choice_points: [other, agg, other], trail: trail, trail_len: 3)
ask = fn state, act ->
  try do
    act.(state)
  catch
    :error, e -> IO.puts("error " <> Exception.message(e))
    :throw, {:return, _} -> :ok
    :throw, {:wam_throw, ball, _, _} -> IO.puts("uncaught " <> inspect(ball))
  end
end
throw_it = &WamRuntime.run_builtin_goal(&1, "throw/1")
cps = &ask.(%{state | choice_points: &1}, throw_it)
cps.([other, agg, other])
cps.([%{agg | agg_accum: [1]}, other])
cps.([other, %{agg | agg_accum: [2, 1], agg_witness_accum: [[3]]}, other])
cps.([other])
cps.([other, other])
cps.([agg, other, other])
cps.([%{agg | regs: %{}}, other])
cps.([agg, %{other | pc: 8}])
ask.(%{state | trail: tl(tl(trail)), trail_len: 1}, throw_it)
from_branch = fn state, id, ball, heap ->
  ask.(state, &WamRuntime.merge_into_aggregate(&1, {:threw, [1, 2], id, ball, heap, 9}))
end
pair = %{0 => "old", 5 => {:str, "f/1"}, 6 => "a"}
from_branch.(state, frame.catch, {:ref, 5}, pair)
from_branch.(state, :none, "ball", %{})
from_branch.(state, make_ref(), "ball", %{})
from_branch.(%{state | heap_len: 6}, frame.catch, {:ref, 5}, pair)
from_branch.(state, frame.catch, {:ref, 5}, %{pair | 6 => {:unbound, {:heap_ref, 0}}})
from_branch.(state, frame.catch, [{:struct, "g/1", [{:unbound, 201}]}], %{})
ask.(%{state | regs: %{1 => {:ref, 0}}, heap: %{0 => "no structure"}}, throw_it)
collect = fn s -> hd(WamRuntime.aggregate_collect(s, 1).choice_points).agg_accum |> inspect() |> IO.puts() end
with_ref = fn cp, addr -> %{state | regs: %{1 => {:ref, addr}}, heap: pair, choice_points: [cp]} end
grouped = Map.put(agg, :agg_witness_regs, [2])
ask.(with_ref.(agg, 5), collect)
ask.(with_ref.(agg, 0), collect)
ask.(with_ref.(agg, 9), collect)
ask.(with_ref.(grouped, 9), collect)
').
catch_state([ "done/0 2 [] 3", "done/0 2 [1] 3", "done/0 2 [2, 1] 3",
              CpsGone, CpsGone, CpsGone, CpsGone, CpsGone,
              "error catch/3: the trail from before its goal is gone",
              "done/0 2 [2, 1] 3", "uncaught \"ball\"",
              "error a parallel branch gave an exception for a catch/3 that is not running",
              "error throw/1: the ball is not a copy: {:ref, 5}",
              "error throw/1: the ball is not a copy: {:ref, 5}",
              "error throw/1: the ball is not a copy: [{:struct, \"g/1\", [unbound: 201]}]",
              "error throw/1: the ball is not a copy: {:ref, 0}",
              "[{:struct, \"f/1\", [\"a\"]}]",
              "error an aggregate cannot copy its solution: no structure at 0, but \"old\"",
              "error an aggregate cannot copy its solution: no structure at 9, but nil",
              "error an aggregate cannot copy its solution: no structure at 9, but nil" ]) :-
    CpsGone = "error catch/3: the choice points from before its goal are gone".

% runtime_script(+Script, -Lines): what Script prints next to the runtime.
runtime_script(Script, Lines) :-
    tmp_file(cut_frames, Dir), make_directory_path(Dir),
    compile_wam_runtime_to_elixir([], Runtime),
    setup_call_cleanup(true,
        ( forall(member(File-Text, ['wam_runtime.ex'-Runtime, 'script.exs'-Script]),
                 ( directory_file_path(Dir, File, Path),
                   setup_call_cleanup(open(Path, write, S, [encoding(utf8)]), write(S, Text), close(S)) )),
          run(elixir, ['script.exs'], Dir, Out) ),
        delete_directory_and_contents(Dir)),
    split_string(Out, "\n", "\r ", Lines0),
    exclude(==(""), Lines0, Lines).

% fork_counts(+Options, -Bad): the predicates of ca_forks/2 with other answers
% or another number of forks than they should have. Options are for Elixir, or
% the atom haskell. effect_counts/2 is the same for ca_effects/2,
% and goal_counts/2 for ca_goals/2.
fork_counts(Options, Bad) :-
    fork_helpers(Helpers),
    fork_counts(ca_forks, Helpers, Options, Bad).

effect_counts(Options, Bad) :-
    effect_helpers(Helpers),
    fork_counts(ca_effects, Helpers, Options, Bad).

goal_counts(Options, Bad) :-
    goal_helpers(Helpers),
    fork_counts(ca_goals, Helpers, Options, Bad).

fork_counts(Table, Helpers, Options, Bad) :-
    findall(N, call(user:Table, N, _), Names),
    findall(N/2, member(N, Names), Shapes),
    append(Shapes, Helpers, Preds),
    tmp_file(cut_forks, Dir), make_directory_path(Dir),
    setup_call_cleanup(true, fork_sections(Options, Preds, Names, Dir, Sections),
                       delete_directory_and_contents(Dir)),
    assertion(pairs_keys(Sections, Names)),
    findall(differs(Name, expected(Want), got(Got)),
            ( member(Name-Got, Sections),
              (   known_wrong_forks(Options, Name, Want)
              ->  true
              ;   call(user:Table, Name, Forks),
                  fork_answers(Name, Answers),
                  format(string(Last), "forks ~w", [Forks]),
                  append(Answers, [Last], Want)
              ),
              Got \== Want ),
            Bad).

fork_sections(haskell, Preds, Names, Dir, Sections) :- !,
    haskell_project(Preds, Dir),
    haskell_note_forks(Dir),
    haskell_run(Names, Dir, Text),
    sections(Text, Noted),
    findall(Name-Lines, ( member(Name-Lines0, Noted),
                          partition([L]>>string_concat("fork at ", _, L), Lines0, Forks, Answers),
                          length(Forks, N), format(string(Last), "forks ~w", [N]),
                          append(Answers, [Last], Lines) ), Sections).
fork_sections(Options, Preds, Names, Dir, Sections) :-
    elixir_project(Preds, Options, Dir),
    driver_file(Dir, 'answers.exs', elixir),
    setup_call_cleanup(setenv('FORKS', '1'),
                       run(elixir, ['answers.exs'|Names], Dir, Text0),
                       unsetenv('FORKS')),
    % The first round is not shown, but what the clauses write in it is.
    once(sub_string(Text0, _, _, After, "ROUND 2\n")),
    sub_string(Text0, _, After, 0, Text),
    sections(Text, Sections).

% SWI-Prolog does not run ^/2 as a goal.
fork_answers(fk_exists, Lines) :- !, expected(fk_call, Lines).
fork_answers(Name, Lines) :- user:ca_effects(Name, _), !,
    Goal =.. [Name, X, Y],
    with_output_to(string(Text),
                   forall(call(user:Goal), ( answer_line(X, Y, Line), writeln(Line) ))),
    split_string(Text, "\n", "\r ", Lines0),
    exclude(==(""), Lines0, Lines).
% The driver goes on until the query ends, also with an exception.
fork_answers(gl_uncaught, Lines) :- !,
    with_output_to(string(Text),
                   catch(forall(user:gl_uncaught(X, Y), ( answer_line(X, Y, L), writeln(L) )),
                         oops(_), true)),
    split_string(Text, "\n", "", Lines0),
    exclude(==(""), Lines0, Lines).
fork_answers(Name, Lines) :- expected(Name, Lines).

:- begin_tests(wam_clause_cut_answers).
test(elixir_forks, [condition(active(elixir))]) :-
    fork_counts([], Bad), assertion(Bad == []).
test(elixir_probe_forks, [condition(active(elixir_probe))]) :-
    fork_counts([runtime_cost_probe(-1)], Bad), assertion(Bad == []).
test(elixir_effects, [condition(active(elixir))]) :-
    effect_counts([], Bad), assertion(Bad == []).
test(elixir_probe_effects, [condition(active(elixir_probe))]) :-
    effect_counts([runtime_cost_probe(-1)], Bad), assertion(Bad == []).
test(elixir_goals, [condition(active(elixir))]) :-
    goal_counts([], Bad), assertion(Bad == []).
test(elixir_probe_goals, [condition(active(elixir_probe))]) :-
    % Also with bagof/3 and setof/3 in line, which elixir_goals has as a called goal.
    goal_counts([runtime_cost_probe(-1), inline_bagof_setof(true)], Bad), assertion(Bad == []).
test(elixir_order_ahead, [condition(active(elixir))]) :-
    env_frames_script(Script), runtime_script(Script, Lines),
    assertion(Lines == ["true", "true", "true", "false", "false", "false", "false", "true"]).
test(elixir_branch_ends, [condition(active(elixir))]) :-
    branch_ends_script(Script), runtime_script(Script, Lines),
    branch_ends(Want), assertion(Lines == Want).
test(elixir_catch_state, [condition(active(elixir))]) :-
    catch_state_script(Script), runtime_script(Script, Lines),
    catch_state(Want), assertion(Lines == Want).
test(haskell_forks, [condition(active(haskell))]) :-
    fork_counts(haskell, Bad), assertion(Bad == []).
test(haskell_scan, [condition(active(haskell))]) :-
    tmp_file(cut_scan, Dir), make_directory_path(Dir),
    setup_call_cleanup(true,
        ( haskell_project([ca_p/1], Dir), haskell_scan(Main),
          directory_file_path(Dir, 'src/Main.hs', Path),
          setup_call_cleanup(open(Path, write, S, [encoding(utf8)]), write(S, Main), close(S)),
          run(cabal, ['run', '-v0', 'uw-hs-cut'], Dir, Out) ),
        delete_directory_and_contents(Dir)),
    assertion(Out == "78 cases\n").
test(haskell, [condition(active(haskell))]) :- once(check(haskell)).
test(elixir,  [condition(active(elixir))])  :- once(check(elixir)).
test(elixir_probe, [condition(active(elixir_probe))]) :- once(check(elixir_probe)).
test(scala,   [condition(active(scala))])   :- once(check(scala)).
:- end_tests(wam_clause_cut_answers).

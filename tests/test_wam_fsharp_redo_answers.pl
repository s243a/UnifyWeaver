:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% Every answer, in order, of clauses that go on after a call, on the F# WAM in
% both emit modes, compared with SWI-Prolog. A driver takes an answer and
% backtracks into the machine for the next one (tests/fixtures/
% fsharp_redo_answers), so no findall/3 hides what a call leaves behind.
%
% It also asks the runtime whether the builtins that a lowered function runs
% itself (det_builtin_fs/1) leave the choice points alone.
%
%   swipl -q -g run_tests -t halt tests/test_wam_fsharp_redo_answers.pl

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('helpers/smoke_paths', [tmp_root/1]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_target', [write_wam_fsharp_project/3]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_lowered_emitter', []).

:- discontiguous user:rd/1.
:- dynamic user:rd/1.
:- dynamic user:rd_f/2.

% rd(Name): Name/1 is asked for all its answers.

user:rd_c(1).
user:rd_c(2).
user:rd_c(3).
user:rd_k(1, one).
user:rd_k(2, two).
user:rd_k(3, one).

% The call gives its next answer when a later goal fails.
user:rd(rd_reject).
user:rd_reject(V) :- user:rd_c(V), V > 1.
% Two calls, and a predicate with two calls inside another.
user:rd(rd_two).
user:rd_two(V) :- user:rd_c(A), user:rd_c(B), V is 10 * A + B.
user:rd(rd_two_filter).
user:rd_two_filter(V) :- user:rd_c(A), user:rd_c(B), A + B =:= 4, V is 10 * A + B.
user:rd(rd_three).
user:rd_three(V) :- user:rd_two(A), user:rd_c(B), A > 21, V is 10 * A + B.
user:rd(rd_last).
user:rd_last(V) :- user:rd_c(_), user:rd_last1(V).
user:rd_last1(V) :- user:rd_k(V, one).
user:rd(rd_member).
user:rd_member(V) :- member(A, [1, 2]), member(B, [A, 7]), V is 10 * A + B.
user:rd(rd_branch).
user:rd_branch(V) :- user:rd_c(X), ( X > 1 -> user:rd_k(V, one) ; V = 8 ).

% A clause that fails, before or after a call, and a later one that matches.
user:rd(rd_later).
user:rd_later(V) :- user:rd_c(V), V > 5.
user:rd_later(V) :- user:rd_c(V), V > 1.
user:rd_later(9).
user:rd(rd_first_head).
user:rd_first_head(V) :- user:rd_head(2, V).
user:rd_head(X, V) :- X < 2, V = 10.
user:rd_head(X, V) :- user:rd_c(C), V is X * C.
user:rd_head(X, V) :- X > 1, V = 20.

% The caller's alternatives stay when a clause of the callee fails or cuts.
user:rd(rd_caller).
user:rd_caller(V) :- user:rd_c(V), user:rd_callee(V).
user:rd_callee(X) :- X > 2, user:rd_c(_), X < 3.
user:rd_callee(X) :- X < 3.
user:rd(rd_caller_more).
user:rd_caller_more(V) :- user:rd_c(V), user:rd_more(V).
user:rd_more(X) :- user:rd_c(Y), Y > X.
user:rd(rd_cut_after_call).
user:rd_cut_after_call(V) :- user:rd_c(A), user:rd_first(B), V is 10 * A + B.
user:rd_first(B) :- user:rd_c(B), B > 1, !.
user:rd_first(9).
user:rd(rd_cut_then_fail).
user:rd_cut_then_fail(V) :- user:rd_c(V), user:rd_cut_fail(V).
user:rd_cut_fail(X) :- X > 1, !, X > 2.
user:rd_cut_fail(_).

% A cut after a goal that gave its answer on a second try: it takes the choice
% points of its own clause, and no others.
user:rd(rd_cut_nested).
user:rd_cut_nested(V) :- user:rd_c(A), user:rd_outer(B), V is 10 * A + B.
user:rd_outer(B) :- user:rd_mid(B), B > 1, !.
user:rd_outer(9).
user:rd_mid(B) :- user:rd_inner(B), B > 0.
user:rd_mid(8).
user:rd_inner(B) :- user:rd_c(B).
user:rd(rd_cut_two_calls).
user:rd_cut_two_calls(V) :- user:rd_c(A), user:rd_pair(B), V is 100 * A + B.
user:rd_pair(V) :- user:rd_c(A), user:rd_c(B), A + B =:= 5, !, V is 10 * A + B.
user:rd_pair(99).
user:rd(rd_cut_both).
user:rd_cut_both(V) :- user:rd_c(A), user:rd_cb(A, V).
user:rd_cb(A, V) :- user:rd_c(C), user:rd_first(B), C >= A, !, V is 100 * A + 10 * C + B.
user:rd_cb(_, 99).
user:rd(rd_cut_clauses).
user:rd_cut_clauses(V) :- user:rd_first(V).
user:rd_cut_clauses(V) :- user:rd_c(V), user:rd_first(B), V >= B.
user:rd_cut_clauses(7).
user:rd(rd_cut_goal_after).
user:rd_cut_goal_after(V) :- user:rd_c(A), user:rd_ga(B), V is 10 * A + B.
user:rd_ga(V) :- user:rd_c(A), A > 1, !, user:rd_c(V), V >= A.
user:rd_ga(9).
user:rd(rd_cut_member).
user:rd_cut_member(V) :- user:rd_c(A), user:rd_cm(B), V is 10 * A + B.
user:rd_cm(B) :- member(B, [1, 2, 3]), B > 1, !.
user:rd_cm(9).
user:rd(rd_cut_table).
user:rd_cut_table(V) :- user:rd_c(A), user:rd_ct(B), V is 100 * A + B.
user:rd_ct(B) :- user:rd_f(1, B), B > 11, !.
user:rd_ct(9).
user:rd(rd_cut_findall).
user:rd_cut_findall(V) :- user:rd_c(A), user:rd_cf(B), V is 10 * A + B.
user:rd_cf(B) :- user:rd_c(B), findall(X, ( user:rd_mid(X), X > 1 ), L), length(L, N), N > B, B > 1, !.
user:rd_cf(9).
user:rd(rd_cut_first_findall).
user:rd_cut_first_findall(V) :- user:rd_c(A), user:rd_cff(B), V is 10 * A + B.
user:rd_cff(N) :- findall(X, ( user:rd_c(X), X > 1 ), L), length(L, N), !.
user:rd_cff(9).
user:rd(rd_cut_empty_findall).
user:rd_cut_empty_findall(V) :- user:rd_c(A), user:rd_cef(B), V is 10 * A + B.
user:rd_cef(N) :- findall(X, ( user:rd_c(X), X > 5 ), L), length(L, N), !.
user:rd_cef(9).
user:rd(rd_cut_nested_findall).
user:rd_cut_nested_findall(V) :- user:rd_c(A), user:rd_cnf(B), V is 10 * A + B.
user:rd_cnf(N) :-
    findall(X, ( user:rd_c(X), findall(Y, ( user:rd_c(Y), Y > X ), M), length(M, K), K > 0 ), L),
    length(L, N), !.
user:rd_cnf(9).
user:rd(rd_cut_catch).
user:rd_cut_catch(V) :- user:rd_c(A), user:rd_cc3(B), V is 10 * A + B.
user:rd_cc3(B) :- user:rd_c(B), catch(rd_one(_), _, fail), B > 1, !.
user:rd_cc3(9).
user:rd_one(1).
user:rd(rd_cut_last_catch).
user:rd_cut_last_catch(V) :- user:rd_c(A), user:rd_cl(B), B > 1, user:rd_first(C), V is 100 * A + 10 * B + C.
user:rd_cl(B) :- user:rd_c(B), catch(rd_one(_), _, fail).
user:rd(rd_cut_recovery).
user:rd_cut_recovery(V) :- user:rd_c(A), user:rd_cr(B), V is 10 * A + B.
user:rd_cr(B) :- user:rd_c(B), catch(rd_throws(B), _, true), B > 1, !.
user:rd_cr(9).
user:rd_throws(B) :- throw(rd(B)).
% is_lax/2 is a call to a predicate of the runtime, here as the last goal too.
user:rd(rd_cut_runtime_call).
user:rd_cut_runtime_call(V) :- user:rd_c(A), user:rd_rc(B), V is 10 * A + B.
user:rd_rc(B) :- user:rd_c(C), user:rd_lax(D, C), is_lax(B, D + 1), B > 3, !.
user:rd_rc(9).
user:rd_lax(D, C) :- user:rd_c(_), is_lax(D, C + 0).
user:is_lax(X, Expression) :- X is Expression.

% What the goal and the recovery of a catch/3 do, with the caller's alternatives
% there: fail, cut, bind.
user:rd(rd_catch_fails).
user:rd_catch_fails(V) :- user:rd_c(A), user:rd_xf(B), V is 10 * A + B.
user:rd_xf(B) :- catch(rd_no(B), _, true).
user:rd_xf(7).
user:rd_no(B) :- user:rd_c(B), B > 5.
user:rd(rd_not_fails).
user:rd_not_fails(V) :- user:rd_c(A), user:rd_nf(B), V is 10 * A + B.
user:rd_nf(B) :- \+ rd_no(_), B = 1.
user:rd_nf(7).
user:rd(rd_not_runtime).
user:rd_not_runtime(V) :- user:rd_c(A), user:rd_nr(B), V is 10 * A + B.
user:rd_nr(B) :- G = rd_no(_), \+ G, B = 1.
user:rd_nr(7).
user:rd(rd_catch_cut).
user:rd_catch_cut(V) :- user:rd_c(A), catch(rd_first(B), _, fail), V is 10 * A + B.
user:rd(rd_catch_ball).
user:rd_catch_ball(V) :- user:rd_c(A), catch(rd_throws(A), rd(E), true), V is 10 * E.
user:rd(rd_catch_recovery).
user:rd_catch_recovery(V) :- user:rd_c(A), catch(rd_throws(A), rd(_), rd_recover(B)), V is 10 * A + B.
user:rd_recover(5).
user:rd(rd_catch_recovery_fails).
user:rd_catch_recovery_fails(V) :- user:rd_c(V), catch(rd_throws(V), rd(E), rd_over(E)).
user:rd_over(E) :- E > 1.
user:rd(rd_catch_recovery_cut).
user:rd_catch_recovery_cut(V) :- user:rd_c(V), catch(rd_throws(V), rd(_), rd_first(_)).
user:rd(rd_catch_nested).
user:rd_catch_nested(V) :- user:rd_c(A), catch(rd_cn(B), _, fail), V is 10 * A + B.
user:rd_cn(B) :- catch(rd_c(B), _, fail), rd_one(_).
user:rd(rd_catch_nested_cut).
user:rd_catch_nested_cut(V) :- user:rd_c(A), catch(rd_cx(B), _, fail), V is 10 * A + B.
user:rd_cx(B) :- catch(rd_c(B), _, fail), rd_one(_), !.
user:rd(rd_catch_nested_fails).
user:rd_catch_nested_fails(V) :- user:rd_c(A), user:rd_cn_or(B), V is 10 * A + B.
user:rd_cn_or(B) :- catch(rd_cn_no(B), _, true).
user:rd_cn_or(7).
user:rd_cn_no(B) :- user:rd_c(B), catch(rd_no(_), _, true).
user:rd(rd_catch_in_findall).
user:rd_catch_in_findall(V) :- user:rd_c(A), findall(B, user:rd_xf(B), L), L = [B1], V is 10 * A + B1.
user:rd(rd_catch_findall_fails).
user:rd_catch_findall_fails(V) :-
    user:rd_c(A), findall(B, ( user:rd_c(B), catch(rd_no(_), _, true) ), L), L == [], V is 10 * A.
% With a variable clause beside the constants, the index jumps to a clause's own
% retry_me_else or trust_me, with only the barrier of the catch/3 below it.
user:rd(rd_catch_index).
user:rd_catch_index(V) :- user:rd_c(A), catch(rd_ck_retry(B), _, fail), V is 100 * A + B.
user:rd_ck_retry(B) :- user:rd_q(3, B), B > 20, !.
user:rd(rd_catch_index_last).
user:rd_catch_index_last(V) :- user:rd_c(A), catch(rd_ck_trust(B), _, fail), V is 10 * A + B.
user:rd_ck_trust(B) :- user:rd_ck(20, 20), user:rd_first(B).
user:rd_ck(_, 10).
user:rd_ck(20, 20).
user:rd(rd_catch_index_fails).
user:rd_catch_index_fails(V) :- user:rd_c(A), user:rd_ck_or(B), V is 10 * A + B.
user:rd_ck_or(B) :- catch(rd_ck_no(B), _, true).
user:rd_ck_or(7).
user:rd_ck_no(B) :- user:rd_ck(20, 20), user:rd_no(B).
user:rd(rd_catch_redo).
user:rd_catch_redo(V) :- user:rd_c(A), catch(rd_c(B), _, fail), B > 1, V is 10 * A + B.
% A goal that throws after it has given answers. The bindings are undone, and the
% answers that an aggregate around it has are kept.
user:rd_late(1).
user:rd_late(2).
user:rd_late(B) :- B = 3, throw(rd(B)).
user:rd_late(4).
user:rd(rd_catch_late).
user:rd_catch_late(V) :- user:rd_c(A), catch(rd_late(B), rd(E), rd_more_than(E, B)), V is 10 * A + B.
user:rd_more_than(E, B) :- user:rd_c(C), B is E + C.
user:rd(rd_catch_late_filter).
user:rd_catch_late_filter(V) :- user:rd_c(A), catch(rd_late(B), _, rd_recover(B)), B > 2, V is 10 * A + B.
user:rd(rd_catch_late_findall).
user:rd_catch_late_findall(V) :-
    user:rd_c(A), findall(B, catch(rd_late(B), _, rd_recover(B)), L), rd_sum(L, S), V is 100 * A + S.
user:rd_sum([], 0).
user:rd_sum([X|Xs], S) :- user:rd_sum(Xs, S0), S is S0 + X.
% An aggregate that the throw ends, with one around the catch/3.
user:rd(rd_catch_findall_throws).
user:rd_catch_findall_throws(V) :-
    user:rd_c(A), findall(B, ( user:rd_c(C), catch(rd_all(C, B), _, rd_recover(B)) ), L),
    rd_sum(L, S), V is 100 * A + S.
user:rd_all(C, B) :- findall(X, ( user:rd_late(X), X > C ), [B|_]).
% A throw through two aggregates that have answers, 5 and then 6 and 7, in the
% goal of a catch/3 that is in a third one with an answer.
user:rd(rd_catch_two_aggregates).
user:rd_catch_two_aggregates(V) :- user:rd_c(A), findall(B, rd_cta(A, B), L), rd_digits(L, 0, V).
user:rd_cta(A, A).
user:rd_cta(_, B) :- catch(rd_middle(B), rd(E), rd_less(E, B)).
user:rd_cta(_, 9).
user:rd_middle(B) :- findall(X, rd_middle_(X), [B|_]).
user:rd_middle_(5).
user:rd_middle_(X) :- findall(Y, rd_low(Y), [X|_]).
user:rd_low(6).
user:rd_low(7).
user:rd_low(X) :- X = 8, throw(rd(X)).
user:rd_less(E, B) :- B is E - 7.
user:rd_less(E, B) :- B is E - 6.
user:rd_digits([], V, V).
user:rd_digits([X|Xs], V0, V) :- V1 is 10 * V0 + X, user:rd_digits(Xs, V1, V).
% The same with a sum around it.
user:rd(rd_catch_two_in_sum).
user:rd_catch_two_in_sum(V) :- user:rd_c(A), aggregate_all(sum(B), rd_cta(A, B), S), V is 100 * A + S.
% A catch/3 between the aggregates that does not take the term.
user:rd(rd_catch_between).
user:rd_catch_between(V) :- user:rd_c(A), findall(B, rd_ctb(A, B), L), rd_digits(L, 0, V).
user:rd_ctb(A, A).
user:rd_ctb(_, B) :- catch(rd_midc(B), rd(E), rd_less(E, B)).
user:rd_ctb(A, A).
user:rd_midc(B) :- findall(X, rd_midc_(X), [B|_]).
user:rd_midc_(5).
user:rd_midc_(X) :- catch(rd_middle(X), rd(0), true).
user:rd_midc_(4).
% One that takes it, and goes on with the answers of the middle aggregate.
user:rd(rd_catch_inside).
user:rd_catch_inside(V) :- user:rd_c(A), findall(B, rd_ci(A, B), L), rd_digits(L, 0, V).
user:rd_ci(A, A).
user:rd_ci(_, B) :- findall(X, rd_ci_(X), L), rd_digits(L, 0, B0), B is B0 mod 10.
user:rd_ci(_, B) :- findall(X, rd_ci_(X), L), rd_sum(L, S), B is S - 10.
user:rd_ci_(5).
user:rd_ci_(X) :- catch(rd_middle(X), rd(E), rd_less(E, X)).
user:rd_ci_(4).
% A recovery that throws in an aggregate of its own, to the catch/3 around.
user:rd(rd_catch_recovery_aggregate).
user:rd_catch_recovery_aggregate(V) :- user:rd_c(A), findall(B, rd_cra(A, B), L), rd_digits(L, 0, V).
user:rd_cra(A, A).
user:rd_cra(_, B) :- catch(rd_crb(B), rd(E), rd_less(E, B)).
user:rd_cra(_, 9).
user:rd_crb(B) :- findall(X, rd_crc(X), [B|_]).
user:rd_crc(3).
user:rd_crc(X) :- catch(rd_throws(4), rd(4), rd_middle(X)).
% Builtins as the goal and the recovery, with an answer of the caller left.
user:rd(rd_catch_builtin).
user:rd_catch_builtin(V) :- user:rd_c(A), user:rd_c(B), catch(B > A, _, true), V is 10 * A + B.
user:rd(rd_catch_builtin_recovery).
user:rd_catch_builtin_recovery(V) :- user:rd_c(A), user:rd_c(B), catch(throw(rd(B)), rd(E), W is E + A), V is 10 * A + W.
user:rd(rd_catch_builtin_recovery_fails).
user:rd_catch_builtin_recovery_fails(V) :- user:rd_c(A), user:rd_c(B), catch(throw(rd(B)), rd(E), E > A), V is 10 * A + B.
user:rd(rd_catch_builtin_recovery_throws).
user:rd_catch_builtin_recovery_throws(V) :-
    user:rd_c(A), catch(rd_cbt(A, B), rd(E), rd_more_than(E, B)), V is 10 * A + B.
user:rd_cbt(A, B) :- user:rd_c(B), catch(throw(rd(B)), rd(E), B < 3), E < 9, A < 9.
user:rd_cbt(A, _) :- user:rd_c(B), catch(throw(rd(B)), rd(_), throw(rd(A))).
% What comes after a catch/3 is not in it, also after the goal has gone on to
% another answer.
user:rd(rd_catch_after).
user:rd_catch_after(V) :- user:rd_c(A), catch(rd_ca(_), rd(E), true), V is 10 * A + E.
user:rd_ca(B) :- catch(rd_c(B), _, rd_recover(B)), B > 1, throw(rd(B)).
user:rd(rd_catch_after_last).
user:rd_catch_after_last(V) :- user:rd_c(A), catch(rd_cal(_), rd(E), true), V is 10 * A + E.
user:rd_cal(B) :- user:rd_cl(B), throw(rd(B)).
% The recovery: more answers, a throw of its own, a cut.
user:rd(rd_catch_recovery_redo).
user:rd_catch_recovery_redo(V) :- user:rd_c(A), catch(rd_throws(A), _, rd_c(B)), B > 1, V is 10 * A + B.
user:rd(rd_catch_recovery_throws).
user:rd_catch_recovery_throws(V) :- user:rd_c(A), catch(rd_crt(A), rd(E), rd_c(B)), V is 100 * A + 10 * E + B.
user:rd_crt(A) :- catch(rd_throws(A), rd(_), rd_throws(7)).
user:rd(rd_catch_other).
user:rd_catch_other(V) :- user:rd_c(A), catch(rd_cot(A), rd(E), true), V is 10 * A + E.
user:rd_cot(A) :- catch(rd_throws(A), rd(9), true).
user:rd(rd_catch_catch).
user:rd_catch_catch(V) :- user:rd_c(A), catch(catch(rd_late(B), rd(9), true), rd(E), rd_more_than(E, B)), V is 10 * A + B.
user:rd(rd_catch_direct).
user:rd_catch_direct(V) :- user:rd_c(A), catch(catch(throw(rd(A)), rd(9), true), rd(E), rd_from(E, B)), V is 10 * A + B.
user:rd_from(E, B) :- user:rd_c(B), B >= E.
% A variable in the term is a new one, and what the goal bound is free again.
user:rd(rd_catch_variable).
user:rd_catch_variable(V) :- user:rd_c(A), catch(rd_tv(A, Z, _), f(X, X, Y), rd_c(Y)), rd_free(Z, W), X = 4, V is 100 * A + 10 * Y + W + X.
user:rd_tv(A, Z, Y) :- Z = A, throw(f(_, X, Y)), X = 1.
user:rd_free(Z, 1) :- var(Z).
user:rd_free(Z, 2) :- nonvar(Z).
% The last goal of a clause, a builtin with more answers, and cuts.
user:rd(rd_catch_last).
user:rd_catch_last(V) :- user:rd_c(A), user:rd_cl2(B), V is 10 * A + B.
user:rd_cl2(B) :- catch(rd_c(B), _, fail).
user:rd_cl2(B) :- catch(rd_late(B), _, rd_c(B)).
user:rd(rd_catch_member).
user:rd_catch_member(V) :- user:rd_c(A), catch(member(B, [1, 2, 3]), _, fail), B > A, V is 10 * A + B.
user:rd(rd_catch_then_cut).
user:rd_catch_then_cut(V) :- user:rd_c(A), user:rd_ctc(B), V is 10 * A + B.
user:rd_ctc(B) :- catch(rd_late(B), _, fail), B > 1, !.
user:rd_ctc(9).
user:rd(rd_catch_cut_in).
user:rd_catch_cut_in(V) :- user:rd_c(A), user:rd_cci(B), V is 10 * A + B.
user:rd_cci(B) :- catch(rd_first(B), _, fail).
user:rd_cci(B) :- catch(rd_late(B), _, fail).
% A negation as the goal: a throw in it, a catch/3 in it, and a goal in it that
% fails, which must not go on in the answers of the caller.
user:rd(rd_catch_negation).
user:rd_catch_negation(V) :-
    user:rd_c(A), catch(\+ rd_throws(A), rd(E), rd_c(B)), V is 100 * A + 10 * E + B.
user:rd(rd_negation_catch).
user:rd_negation_catch(V) :- user:rd_c(V), catch(\+ rd_ncb(V), _, fail).
user:rd_ncb(X) :- catch(rd_late(B), _, fail), B > X.
user:rd(rd_negation_catch_atom).
user:rd_negation_catch_atom(V) :- user:rd_c(V), catch(\+ rd_none, _, fail).
user:rd_none :- user:rd_c(X), X > 5.
% Many in each other.
user:rd(rd_catch_deep).
user:rd_catch_deep(V) :- user:rd_c(A), catch(rd_deep(3000, B), rd(E), rd_more_than(E, B)), V is 10 * A + B.
user:rd_deep(0, B) :- user:rd_late(B).
user:rd_deep(N, B) :- N > 0, N1 is N - 1, catch(rd_deep(N1, B), rd(9), true), B < 3.

% The facts of a table, with the key bound, free and from a call.
:- forall(between(1, 70, N), ( K is N mod 10, assertz(user:rd_f(K, N)) )).
user:rd(rd_key_bound).
user:rd_key_bound(V) :- user:rd_f(3, V).
user:rd(rd_key_free).
user:rd_key_free(V) :- user:rd_f(K, V), K > 3, V < 18.
user:rd(rd_key_call).
user:rd_key_call(V) :- user:rd_c(A), user:rd_f(A, B), B < 14, V is 100 * A + B.
user:rd(rd_two_tables).
user:rd_two_tables(V) :- user:rd_f(1, A), A < 22, user:rd_f(2, B), B < 23, V is 100 * A + B.

% A negation commits locally. The same thing written out cuts the clause, and
% the WAM text of the two is the same.
user:rd(rd_negation).
user:rd_negation(V) :- user:rd_c(V), user:rd_neg(V).
user:rd_neg(X) :- \+ X > 1.
user:rd_neg(_).
user:rd(rd_written).
user:rd_written(V) :- user:rd_c(V), user:rd_wri(V).
user:rd_wri(X) :- ( X > 1, !, fail ; true ).
user:rd_wri(_).
user:rd(rd_negation_true).
user:rd_negation_true(V) :- user:rd_c(V), user:rd_nt.
user:rd_nt :- \+ true.
user:rd_nt.
user:rd(rd_written_true).
user:rd_written_true(V) :- user:rd_c(V), user:rd_wt.
user:rd_wt :- ( true, !, fail ; true ).
user:rd_wt.
% Both in one predicate, and a cut in a negation.
user:rd(rd_both).
user:rd_both(V) :- user:rd_c(V), user:rd_bo(V).
user:rd_bo(X) :- ( X > 2, !, fail ; true ).
user:rd_bo(X) :- ( X > 1, !, fail ; true ), X > 0.
user:rd_bo(_).
user:rd(rd_negation_call).
user:rd_negation_call(V) :- user:rd_c(V), user:rd_nc(V).
user:rd_nc(X) :- \+ user:rd_k(X, one).
user:rd_nc(_).

% The question that goal_cut asks last, on its own: a disjunction in a condition.
user:rd(rd_condition).
user:rd_condition(V) :- user:rd_ic(1, V).
user:rd_ic(X, Y) :- ( ( X = 7 ; ( X = 1 ; X = 8 ) ) -> Y = in ; Y = out ).
% A condition that leaves choice points: a call, a builtin, and both, with the
% caller's own answers around it.
user:rd_two_of(1, a).
user:rd_two_of(2, b).
user:rd_two_of(1, c).
user:rd_two_of(3, a).
user:rd(rd_if_call).
user:rd_if_call(V) :- user:rd_c(A), ( rd_two_of(A, a) -> rd_c(B) ; B = 9 ), V is 10 * A + B.
user:rd(rd_if_call_last).
user:rd_if_call_last(V) :- user:rd_c(A), rd_icl(A, B), V is 10 * A + B.
user:rd_icl(A, B) :- ( rd_two_of(A, _) -> B = A ; B = 9 ).
user:rd_icl(_, 8).
user:rd(rd_if_member).
user:rd_if_member(V) :- user:rd_c(A), ( member(B, [2, 3, 4]), B > A -> true ; B = 9 ), V is 10 * A + B.
user:rd(rd_if_only).
user:rd_if_only(V) :- user:rd_c(A), ( rd_two_of(A, B0) -> B = B0 ), ( B = a -> V = A ; V is A + 10 ).
% One in the condition, in the then branch and in the else branch of another.
user:rd(rd_if_nested).
user:rd_if_nested(V) :- user:rd_c(A), rd_in(A, B), V is 10 * A + B.
user:rd_in(A, B) :-
    (   ( rd_two_of(A, c) -> rd_c(X) ; rd_two_of(X, b) ), X > 1
    ->  ( rd_two_of(X, _), X > A -> B = X ; rd_c(B) )
    ;   ( rd_two_of(A, a) -> B = 7 ; B = 8 )
    ).
user:rd_in(_, 0).
user:rd(rd_if_chain).
user:rd_if_chain(V) :- user:rd_c(A), rd_ich(A, B), V is 10 * A + B.
user:rd_ich(A, B) :- ( rd_two_of(A, b) -> B = 1 ; rd_two_of(A, c) -> B = 2 ; rd_two_of(A, a) -> B = 3 ; B = 4 ).
% One after the other, with conditions that are tests only.
user:rd(rd_if_row).
user:rd_if_row(V) :- user:rd_c(A), rd_irow(A, B), V is 100 * A + B.
user:rd_irow(A, B) :-
    ( A > 1 -> X = 2 ; X = 1 ), \+ A > 3, ( A > 2 -> ( X > 1 -> Y = 3 ; Y = 2 ) ; Y = 1 ), B is 10 * X + Y.
user:rd_irow(_, 0).
% The condition calls its own predicate, so levels of one name are on the stack
% for several clauses at once.
user:rd(rd_if_recursive).
user:rd_if_recursive(V) :- user:rd_c(A), rd_ir(A, B), V is 100 * A + B.
user:rd_ir(0, B) :- rd_c(B).
user:rd_ir(N, B) :- N > 0, M is N - 1, ( rd_ir(M, B0), rd_two_of(B0, _), B0 > 1 -> B is B0 + 10 * N ; B = 5 ).
user:rd_ir(N, B) :- N > 1, B = N.
% Tests only, with an if-then-else or a negation in the condition: through each
% arm of it, to each arm of the outer one, and a failure after both.
user:rd(rd_if_tests_nested).
user:rd_if_tests_nested(V) :- user:rd_c(A), member(X, [0, 1, 2, 5, 7]), rd_itn(X, B), V is 100 * A + 10 * X + B.
user:rd_itn(X, B) :- ( ( X > 1 -> X < 6 ; X =:= 0 ) -> B = 1 ; B = 2 ), X + B < 9.
user:rd_itn(X, 3) :- X < 6.
user:rd(rd_if_tests_not).
user:rd_if_tests_not(V) :- user:rd_c(A), rd_c(X), rd_itt(X, A, B), V is 100 * A + 10 * X + B.
user:rd_itt(X, A, B) :- ( \+ X > 1, ( A < 3 -> true ; fail ) -> B = 1 ; \+ \+ X < 3 -> B = 2 ; B = 4 ), B - X =\= 1.
user:rd_itt(_, _, 3).
% Tests and arithmetic first, then a condition that calls.
user:rd(rd_if_after_tests).
user:rd_if_after_tests(V) :- user:rd_c(A), rd_iat(A, B), V is 10 * A + B.
user:rd_iat(A, B) :- C is A + 1, ( C > 2 -> D = 0 ; D = 1 ), ( rd_c(X), X > D, X < C -> B = X ; B = 8 ), B > D.
user:rd_iat(_, 9).
user:rd(rd_if_deep).
user:rd_if_deep(V) :- user:rd_c(A), rd_id(3000, A, B), V is 10 * A + B.
user:rd_id(0, _, B) :- rd_c(B).
user:rd_id(N, A, B) :- N > 0, M is N - 1, ( rd_two_of(A, _) -> rd_id(M, A, B) ; B = 9 ).
% Cuts: one in a condition is local to it, one in a branch cuts the clause.
user:rd(rd_if_cut_condition).
user:rd_if_cut_condition(V) :- user:rd_c(A), rd_icc(A, B), V is 10 * A + B.
user:rd_icc(A, B) :- ( ( rd_c(B), B > 1, ! ; B = 7 ), B > A -> true ; B = 9 ).
user:rd_icc(_, 0).
user:rd(rd_if_cut_first).
user:rd_if_cut_first(V) :- user:rd_c(A), rd_icf(A, B), V is 10 * A + B.
user:rd_icf(A, B) :- ( !, rd_c(B), B > A -> true ; B = 9 ).
user:rd_icf(_, 0).
user:rd(rd_if_cut_then).
user:rd_if_cut_then(V) :- user:rd_c(A), rd_ict(A, B), V is 10 * A + B.
user:rd_ict(A, B) :- rd_c(X), ( rd_two_of(A, c) -> rd_c(B), B > X, ! ; B = X ).
user:rd_ict(_, 0).
user:rd(rd_if_cut_else).
user:rd_if_cut_else(V) :- user:rd_c(A), rd_ice(A, B), V is 10 * A + B.
user:rd_ice(A, B) :- rd_c(X), ( rd_two_of(A, c) -> B = X ; rd_c(B), B >= A, ! ).
user:rd_ice(_, 0).
user:rd(rd_if_cut_nested).
user:rd_if_cut_nested(V) :- user:rd_c(A), rd_icn(A, B), V is 10 * A + B.
user:rd_icn(A, B) :- ( ( rd_two_of(A, a) -> rd_c(X), ! ; rd_c(X) ), X >= A -> B = X ; B = 6 ).
user:rd_icn(_, 0).
% Negations: of a call with more answers, with a cut, of a negation.
user:rd(rd_not_call).
user:rd_not_call(V) :- user:rd_c(A), rd_noc(A), rd_c(B), \+ rd_two_of(B, c), V is 10 * A + B.
user:rd_noc(X) :- \+ rd_two_of(X, b).
user:rd_noc(2).
user:rd(rd_not_cut).
user:rd_not_cut(V) :- user:rd_c(V), rd_noct(V).
user:rd_noct(X) :- \+ ( rd_c(Y), Y > 1, !, Y > X ).
user:rd_noct(1).
user:rd(rd_not_not).
user:rd_not_not(V) :- user:rd_c(A), \+ \+ rd_two_of(A, c), rd_c(B), V is 10 * A + B.
user:rd(rd_not_binds).
user:rd_not_binds(V) :- user:rd_c(A), \+ ( rd_two_of(X, _), X > 5 ), \+ \+ ( X = 4, X > A ), rd_c(X), V is 10 * A + X.
user:rd(rd_forall).
user:rd_forall(V) :- user:rd_c(V), forall(rd_two_of(X, a), X >= V), rd_c(_).
% The level of a call's commit leaves the variables of its caller alone.
user:rd(rd_if_caller).
user:rd_if_caller(V) :- user:rd_c(A), user:rd_c(B), rd_ine(A, B), rd_c(C), C > B, V is 100 * A + 10 * B + C.
user:rd_ine(_, 1).
user:rd_ine(A, B) :- \+ rd_two_of(A, B).
user:rd_ine(A, B) :- ( A > B -> true ; A = B ).
% With an aggregate or a catch/3 in the condition, and in one of them.
user:rd(rd_if_findall).
user:rd_if_findall(V) :- user:rd_c(A), ( findall(X, rd_two_of(A, X), [_, _]) -> rd_c(B) ; B = 9 ), V is 10 * A + B.
user:rd(rd_if_in_findall).
user:rd_if_in_findall(V) :- user:rd_c(A), findall(B, rd_iif(A, B), L), rd_digits(L, 0, B), V is 10000 * A + B.
user:rd_iif(A, B) :- rd_c(X), ( rd_two_of(X, _), X > A -> B = X ; B = 4 ).
user:rd_iif(_, 5).
user:rd(rd_if_inline_findall).
user:rd_if_inline_findall(V) :-
    user:rd_c(A), findall(B, ( rd_c(X), ( rd_two_of(X, _), X > A -> B = X ; B = 4 ) ), L), rd_digits(L, 0, B1), V is 1000 * A + B1.
user:rd(rd_if_catch).
user:rd_if_catch(V) :- user:rd_c(A), ( catch(rd_late(B), rd(E), rd_less(E, B)), B > A -> true ; B = 9 ), V is 10 * A + B.
user:rd(rd_if_throws).
user:rd_if_throws(V) :- user:rd_c(A), catch(rd_it(A, B), rd(E), rd_more_than(E, B)), V is 10 * A + B.
user:rd_it(A, B) :- ( rd_c(X), rd_two_of(X, c), rd_c(B), B > A, rd_throws(B) -> true ; B = 9 ).

% Goals that are terms: conjunctions and other control inside catch/3, call/N,
% a goal that a variable has, module names.
user:rd(rd_goal_and).
user:rd_goal_and(V) :- user:rd_c(A), catch(( user:rd_c(B), B >= A ), _, fail), V is 10 * A + B.
user:rd(rd_goal_and_long).
user:rd_goal_and_long(V) :- user:rd_c(A), catch(( rd_c(B), B > 1, rd_two_of(B, _), rd_c(C), C > B ), _, fail), V is 100 * A + 10 * B + C.
user:rd(rd_goal_and_more).
user:rd_goal_and_more(V) :- call(( rd_c(A), rd_c(B) )), rd_c(C), C >= A, V is 100 * A + 10 * B + C.
user:rd(rd_goal_throws).
user:rd_goal_throws(V) :- user:rd_c(A), catch(( rd_c(B), rd_c(C), B > A, rd_throws(C) ), rd(E), ( B = 0, rd_more_than(E, C) )), V is 100 * A + 10 * B + C.
user:rd(rd_goal_throws_late).
user:rd_goal_throws_late(V) :- user:rd_c(A), catch(( rd_c(B), ( B < 3 -> true ; rd_throws(B) ) ), rd(E), B is E + 5), V is 10 * A + B.
user:rd(rd_goal_or).
user:rd_goal_or(V) :- user:rd_c(A), call(( rd_c(B), B > A ; B = 7 ; rd_two_of(A, _), B = 8 )), V is 10 * A + B.
user:rd(rd_goal_if).
user:rd_goal_if(V) :- user:rd_c(A), call(( rd_c(X), X > A -> rd_c(B), B >= X ; B = 9 )), V is 10 * A + B.
user:rd(rd_goal_if_only).
user:rd_goal_if_only(V) :- user:rd_c(A), call(( rd_c(X), X > A -> B = X )), V is 10 * A + B.
user:rd(rd_goal_if_chain).
user:rd_goal_if_chain(V) :- user:rd_c(A), call(( A =:= 1 -> rd_c(B) ; A =:= 2, rd_c(B) -> true ; B = 9 )), V is 10 * A + B.
user:rd(rd_goal_if_nested).
user:rd_goal_if_nested(V) :-
    user:rd_c(A), call(( ( rd_c(X), X > 1 -> X > A ; true ) -> ( rd_c(B), B > X ; B = X ) ; ( \+ A = 2 -> B = 7 ; B = 8 ) )), V is 10 * A + B.
user:rd(rd_goal_not).
user:rd_goal_not(V) :- user:rd_c(A), call(( rd_c(B), \+ ( rd_c(C), C > A, C =:= B ), \+ \+ B < 3 )), V is 10 * A + B.
user:rd(rd_goal_not_only).
user:rd_goal_not_only(V) :- user:rd_c(V), call(\+ rd_two_of(V, _)).
user:rd_goal_not_only(V) :- user:rd_c(V), call(\+ ( rd_c(X), X > V )).
% Cuts: one in the goal is local to it, but reaches out of its branches.
user:rd(rd_goal_cut).
user:rd_goal_cut(V) :- user:rd_c(A), call(( rd_c(B), B > 1, ! )), V is 10 * A + B.
user:rd_goal_cut(0).
user:rd(rd_goal_cut_first).
user:rd_goal_cut_first(V) :- user:rd_c(A), call(( ! , rd_c(B) ; B = 9 )), V is 10 * A + B.
user:rd(rd_goal_cut_branch).
user:rd_goal_cut_branch(V) :- user:rd_c(A), call(( rd_c(B), ( B >= A -> ! ; true ) ; B = 9 )), V is 10 * A + B.
user:rd(rd_goal_cut_condition).
user:rd_goal_cut_condition(V) :- user:rd_c(A), call(( ( rd_c(X), ! ; X = 9 ), X >= A -> rd_c(B) ; B = 8 ; B = 7 )), V is 10 * A + B.
user:rd(rd_goal_cut_not).
user:rd_goal_cut_not(V) :- user:rd_c(A), call(( rd_c(B), \+ ( B = 2, ! ) )), V is 10 * A + B.
user:rd(rd_goal_cut_call).
user:rd_goal_cut_call(V) :- user:rd_c(A), call(( rd_c(B), call(!) )), V is 10 * A + B.
user:rd(rd_goal_cut_variable).
user:rd_goal_cut_variable(V) :- user:rd_c(A), rd_same(Z, !), call(( rd_c(B), Z )), V is 10 * A + B.
user:rd(rd_goal_cut_late).
user:rd_goal_cut_late(V) :- user:rd_c(A), call(( rd_same(Z, !), rd_c(B), Z )), V is 10 * A + B.
user:rd(rd_goal_cut_catch).
user:rd_goal_cut_catch(V) :- user:rd_c(A), catch(( rd_c(B), !, rd_c(C), C >= B, C >= A ), _, fail), V is 100 * A + 10 * B + C.
user:rd_same(X, X).
% call/N adds arguments to a predicate, a builtin, a structure or a control name.
user:rd(rd_call_add).
user:rd_call_add(V) :- user:rd_c(A), member(G, [rd_c, rd_plus(10), rd_plus(A), user:rd_c, =(5)]), call(G, X), V is 100 * A + X.
user:rd_plus(N, X) :- rd_c(C), X is N + C.
user:rd_plus(N, C, X) :- X is N + C.
user:rd(rd_call_add_two).
user:rd_call_add_two(V) :- user:rd_c(A), member(G, [rd_plus, rd_sumup(3), user:rd_sumup(4)]), call(G, A, V).
user:rd_sumup(N, A, X) :- member(X, [N, A]).
user:rd(rd_call_control).
user:rd_call_control(V) :- user:rd_c(A), call(',', rd_c(B), B > A), call(;, C = 4, C = 5), call(call, call, rd_c(D)), V is 1000 * A + 100 * B + 10 * C + D.
user:rd(rd_call_map).
user:rd_call_map(V) :- user:rd_c(A), rd_map(rd_plus(A), [1, 2, 3], L), rd_digits(L, 0, V).
user:rd_map(_, [], []).
user:rd_map(G, [X|Xs], [Y|Ys]) :- call(G, X, Y), rd_map(G, Xs, Ys).
user:rd(rd_call_fold).
user:rd_call_fold(V) :- rd_fold([1, 2, 3], rd_step, 0, V).
user:rd_fold([], _, S, S).
user:rd_fold([X|Xs], G, S0, S) :- call(G, X, S0, S1), rd_fold(Xs, G, S1, S).
user:rd_step(X, S0, S) :- S is 10 * S0 + X.
user:rd_step(X, S0, S) :- X > 1, S is S0 - X.
user:rd(rd_call_deep).
user:rd_call_deep(V) :- user:rd_c(A), rd_down(20000, A, V).
user:rd_down(0, A, V) :- rd_c(B), V is 10 * A + B.
user:rd_down(N, A, V) :- N > 0, M is N - 1, call(rd_down(M), A, V).
user:rd(rd_call_deep_goal).
user:rd_call_deep_goal(V) :- user:rd_c(A), rd_deeper(3000, A, V).
user:rd_deeper(0, A, A).
user:rd_deeper(N, A, V) :- N > 0, call(( M is N - 1, ( N mod 2 =:= 0 -> rd_deeper(M, A, V) ; rd_deeper(M, A, W), V = W ) )).
% A goal in a variable, in every place where the compiler expands one.
user:rd(rd_goal_variable).
user:rd_goal_variable(V) :- user:rd_c(A), member(G, [rd_c(B), ( B = 7 ; B = 8 ), ( rd_c(B), B > A )]), G, V is 10 * A + B.
user:rd(rd_goal_variable_not).
user:rd_goal_variable_not(V) :- user:rd_c(A), member(G, [A > 1, rd_two_of(A, _), ( A < 3, ! ), fail]), ( \+ G -> B = 1 ; B = 2 ), V is 10 * A + B.
user:rd(rd_goal_variable_once).
user:rd_goal_variable_once(V) :- user:rd_c(A), member(G, [rd_c(B), ( rd_c(B), B >= A ), ( B = 6 ; B = 7 )]), once(G), V is 10 * A + B.
user:rd(rd_goal_variable_if).
user:rd_goal_variable_if(V) :- user:rd_c(A), member(G, [rd_c(A), rd_two_of(A, _), A > 2]), ( G -> B = 1 ; B = 2 ), V is 10 * A + B.
user:rd(rd_goal_variable_forall).
user:rd_goal_variable_forall(V) :- user:rd_c(V), member(G, [X > 0, X >= V, ( X >= V ; X < 2 )]), forall(rd_c(X), G).
% The library's control predicates, called as terms.
user:rd(rd_goal_once).
user:rd_goal_once(V) :- user:rd_c(A), call(( once(( rd_c(B), B >= A )), rd_c(C), C > B )), V is 100 * A + 10 * B + C.
user:rd(rd_goal_ignore).
user:rd_goal_ignore(V) :- user:rd_c(A), B = B0, call(ignore(( rd_c(B0), B0 > A ))), ( var(B) -> V is A ; V is 10 * A + B ).
user:rd(rd_goal_forall).
user:rd_goal_forall(V) :- user:rd_c(V), call(( forall(rd_c(X), X >= V) ; forall(rd_c(X), ( X < 3 ; V > 1 )) )).
user:rd(rd_goal_not_name).
user:rd_goal_not_name(V) :- user:rd_c(V), call(not, rd_two_of(V, c)).
% In and around an aggregate and a catch/3.
user:rd(rd_goal_findall).
user:rd_goal_findall(V) :- user:rd_c(A), findall(B, call(( rd_c(B), \+ B = A ; B = 5 )), L), rd_digits(L, 0, B1), V is 1000 * A + B1.
user:rd(rd_goal_in_goal).
user:rd_goal_in_goal(V) :-
    user:rd_c(A), catch(( rd_c(B), catch(( rd_c(C), C > B, rd_throws(C) ), rd(3), C = 8) ), rd(E), ( B = 9, C = E )), V is 100 * A + 10 * B + C.
user:rd(rd_goal_recovery).
user:rd_goal_recovery(V) :- user:rd_c(A), catch(rd_throws(A), rd(E), ( rd_c(B), B >= E ; B = 9 )), V is 10 * A + B.
user:rd(rd_goal_recovery_cut).
user:rd_goal_recovery_cut(V) :- user:rd_c(A), catch(rd_throws(A), rd(_), ( rd_c(B), B > 1, ! )), V is 10 * A + B.
user:rd(rd_goal_recovery_throws).
user:rd_goal_recovery_throws(V) :- user:rd_c(A), catch(catch(rd_throws(A), rd(E), ( E > 1, rd_throws(7) ; B = E )), rd(7), B = 8), V is 10 * A + B.
user:rd(rd_goal_aside).
user:rd_goal_aside(V) :- user:rd_c(A), catch(( rd_c(B), rd_above(B, L), rd_digits(L, 0, D) ), _, D = 0), V is 1000 * A + 100 * B + D.
user:rd_above(B, L) :- findall(C, ( rd_c(C), C > B ), L).
% A goal that is made at run time, with choice points of its caller, of its own
% before and after a cut, of a builtin and of an aggregate around it.
user:rd_made(cut, ( rd_c(N), !, rd_c(T) ), N, T).
user:rd_made(open, ( rd_c(N), rd_c(T) ), N, T).
user:rd_made(builtin, ( fail ; member(N, [3, 1, 2]), N =\= 1, rd_c(T), T < N ), N, T).
user:rd_made(builtin_cut, ( N = 9, T = 9, fail ; member(N, [1, 3, 2]), N > 1, !, member(T, [N, 7]) ; N = 8, T = 8 ), N, T).
user:rd(rd_made_cut).
user:rd_made_cut(V) :- user:rd_c(A), rd_made(cut, G, N, T), call(G), V is 100 * A + 10 * N + T.
user:rd(rd_made_open).
user:rd_made_open(V) :- user:rd_c(A), rd_made(open, G, N, T), call(G), V is 100 * A + 10 * N + T.
user:rd(rd_made_caller_cut).
user:rd_made_caller_cut(V) :- user:rd_c(A), rd_mcc(A, V).
user:rd_mcc(A, V) :- rd_c(B), rd_made(open, G, N, T), call(G), !, V is 1000 * A + 100 * B + 10 * N + T.
user:rd_mcc(_, 0).
user:rd(rd_made_builtin).
user:rd_made_builtin(V) :- user:rd_c(A), member(K, [builtin, builtin_cut]), rd_made(K, G, N, T), call(G), V is 100 * A + 10 * N + T.
user:rd(rd_made_findall).
user:rd_made_findall(V) :- user:rd_c(A), member(K, [builtin, builtin_cut, cut]), findall(X, rd_mfa(K, X), L), rd_digits(L, A, V).
user:rd_mfa(K, X) :- member(X0, [1, 2]), rd_made(K, G, N, T), call(G), X is X0 + N + T.
% A module name: the predicates of the project that are not in user.
rd_alpha:rd_rel(k, 1).
rd_alpha:rd_rel(k, 2).
rd_alpha:rd_rel(m, 3).
user:rd(rd_module).
user:rd_module(V) :- user:rd_c(A), member(G, [rd_alpha:rd_rel(k), rd_alpha:rd_rel(m), user:rd_two_of(A)]), call(G, X), ( number(X) -> V is 10 * A + X ; V = A ).
user:rd(rd_module_variable).
user:rd_module_variable(V) :- user:rd_c(A), rd_same(M, rd_alpha), G = rd_rel(k, X), call(M:G), V is 10 * A + X.
user:rd(rd_module_body).
user:rd_module_body(V) :-
    user:rd_c(A), rd_same(M, rd_alpha),
    member(G, [M:( rd_rel(_, X), X > 1 ), M:once(rd_rel(_, X)), M:( rd_rel(m, X) -> true ; X = 9 ), M:( \+ rd_rel(n, _), X = 5 ),
               M:call(rd_rel(k), X), M:( user:rd_c(X), rd_rel(k, X) ), M:catch(rd_rel(k, X), _, true), M:( H = rd_rel(m, X), H ),
               M:( forall(rd_rel(k, Y), Y < 3), X = 6 ), M:member(X, [7, 8]), M:user:rd_c(X), M:ignore(( rd_rel(k, X), X > 1 ))]),
    call(G), V is 10 * A + X.
% What is not a goal. The whole of it is checked before any of it runs, except
% for a variable.
user:rd(rd_goal_error).
user:rd_goal_error(V) :-
    member(G-N, [1-1, ( fail, 1 )-2, ( rd_c(_), \+ 1 )-3, _-4, ( rd_c(_), _ )-5, ( fail, _ )-6, ( true ; 1 )-7, (user:_)-8,
                 ( Z = 1, Z )-9, call(1, 2)-10, call(_, 2)-11, call((1 -> true))-12, call(_:rd_c(_))-13,
                 ( rd_c(_), 1:rd_c(_) )-14, ( fail, _:rd_c(_) )-15]),
    catch(( G, E = none ), error(F, _), rd_error(F, E)), rd_error_number(E, M), V is 10 * N + M.
user:rd_error(F, F).
user:rd_error_number(none, 0).
user:rd_error_number(instantiation_error, 1).
user:rd_error_number(type_error(module, 1), 9).
user:rd_error_number(type_error(callable, C), N) :- ( number(C) -> N = 2 ; functor(C, _, N0), N is N0 + 2 ).

% An index that jumps into the clause chain, with the caller's choice point on
% the stack.
user:rd(rd_index).
user:rd_index(V) :- user:rd_c(A), user:rd_q(3, B), V is 100 * A + B.
user:rd_q(1, 10).
user:rd_q(3, 20).
user:rd_q(_, 30).
user:rd(rd_index_miss).
user:rd_index_miss(V) :- user:rd_c(A), user:rd_q(7, B), V is 100 * A + B.
user:rd(rd_index_free).
user:rd_index_free(V) :- user:rd_c(A), user:rd_q(_, B), V is 100 * A + B.
user:rd(rd_index_fails).
user:rd_index_fails(V) :- user:rd_c(A), user:rd_q(3, B), B > 20, V is 100 * A + B.
user:rd(rd_index_rules).
user:rd_index_rules(V) :- user:rd_c(A), user:rd_r(two, B), V is 100 * A + B.
user:rd_r(one, B) :- user:rd_c(B).
user:rd_r(two, B) :- user:rd_c(C), B is 10 * C.
user:rd_r(three, B) :- user:rd_c(B).
user:rd_r(_, B) :- user:rd_c(C), B is 20 * C.
user:rd(rd_index_cut).
user:rd_index_cut(V) :- user:rd_c(A), user:rd_rc2(two, B), V is 100 * A + B.
user:rd_rc2(one, 1).
user:rd_rc2(two, B) :- user:rd_c(B), B > 1, !.
user:rd_rc2(_, 9).
user:rd(rd_index_twice).
user:rd_index_twice(V) :- user:rd_c(A), user:rd_q(A, B), user:rd_q(B, C), V is 1000 * A + 10 * B + C.
% The same key in two clauses: every clause of the key, in order.
user:rd(rd_index_repeat).
user:rd_index_repeat(V) :- user:rd_c(A), user:rd_m(3, B), V is 100 * A + B.
user:rd_m(1, 1).
user:rd_m(3, 2).
user:rd_m(3, 3).
user:rd_m(_, 4).
user:rd(rd_index_repeat_first).
user:rd_index_repeat_first(V) :- user:rd_c(A), user:rd_mf(3, B), V is 100 * A + B.
user:rd_mf(3, 1).
user:rd_mf(1, 2).
user:rd_mf(3, 3).
user:rd_mf(_, 4).
% A number and the atom of its digits are different keys.
user:rd(rd_index_types).
user:rd_index_types(V) :- user:rd_c(A), user:rd_ty(3, B), V is 100 * A + B.
user:rd(rd_index_types_atom).
user:rd_index_types_atom(V) :- user:rd_c(A), user:rd_ty('3', B), V is 100 * A + B.
user:rd_ty('3', 1).
user:rd_ty(3, 2).
user:rd_ty('3', 3).
user:rd_ty(_, 4).
% Structures and lists as keys, alone and beside constants.
user:rd(rd_index_structure).
user:rd_index_structure(V) :- user:rd_c(A), user:rd_st(f(A), B), V is 100 * A + B.
user:rd_st(g(X), X).
user:rd_st(f(X), B) :- user:rd_c(C), B is X + C.
user:rd_st(f(_, _), 9).
user:rd_st(f(X), X).
user:rd(rd_index_structure_first).
user:rd_index_structure_first(V) :- user:rd_c(A), user:rd_st(g(A), B), V is 100 * A + B.
user:rd(rd_index_structure_miss).
user:rd_index_structure_miss(V) :-
    user:rd_c(A), member(K, [h(1), f, f(1, 2, 3), f(1, 2)]), user:rd_st(K, B), V is 100 * A + B.
% Constants, then a variable, then structures: the index has only the constants.
user:rd(rd_index_prefix).
user:rd_index_prefix(V) :-
    user:rd_c(A), A < 3, member(K, [f(1), two, [1], one]), user:rd_pr(K, B), V is 100 * A + B.
user:rd_pr(one, 1).
user:rd_pr(two, 2).
user:rd_pr(_, 3).
user:rd_pr(f(_), 4).
user:rd_pr(two, 5).
user:rd(rd_index_structure_second).
user:rd_index_structure_second(V) :- user:rd_c(A), user:rd_sa(A, f(A), B), V is 100 * A + B.
user:rd_sa(_, g(X), X).
user:rd_sa(_, f(X), X).
user:rd_sa(_, f(X), B) :- user:rd_c(C), B is X + C.
user:rd(rd_index_mixed).
user:rd_index_mixed(V) :-
    user:rd_c(A), A < 3, member(K, [f(1), [], [1], one, 2, '2', h]), user:rd_mx(K, B), V is 100 * A + B.
user:rd_mx(one, 1).
user:rd_mx([], 2).
user:rd_mx(f(_), 3).
user:rd_mx([_|_], 4).
user:rd_mx(2, 5).
user:rd_mx(one, 6).
user:rd_mx([_], 7).
user:rd_mx('2', 8).
user:rd_mx(f(_), 9).
user:rd(rd_index_last).
user:rd_index_last(V) :- user:rd_c(A), user:rd_ck(20, 20), V is 10 * A.
user:rd(rd_index_repeat_second).
user:rd_index_repeat_second(V) :- user:rd_c(V), user:rd_ms(5, 5).
user:rd_ms(_, 1).
user:rd_ms(_, 5).
user:rd_ms(5, 5).
user:rd(rd_index_second).
user:rd_index_second(V) :- user:rd_c(V), user:rd_g(V, 1).
user:rd_g(X, 1) :- X > 1.
user:rd_g(X, 2) :- X > 1.
user:rd_g(_, 3).
% The index looks at the second argument when the first one is a variable in every
% clause. Here the caller has a key of the table as the first argument too, and
% that one must not count, not even when the second one is free.
user:rd(rd_second_constant).
user:rd_second_constant(V) :- user:rd_c(A), member(K, [1, 2, 3, 4]), user:rd_sk(A, K, B), V is 100 * A + 10 * K + B.
user:rd_sk(_, 1, 1).
user:rd_sk(X, 2, B) :- user:rd_c(B), B < X.
user:rd_sk(_, 3, 3).
user:rd_sk(X, 2, X).
user:rd(rd_second_free).
user:rd_second_free(V) :- user:rd_c(A), user:rd_sk(A, K, B), V is 100 * A + 10 * K + B.
user:rd(rd_second_prefix).
user:rd_second_prefix(V) :-
    user:rd_c(A), A < 3, member(K1, [two, 3, f(1)]), member(K2, [one, two, 3, '3', f(1), [1]]),
    user:rd_sp(K1, K2, B), V is 100 * A + B.
user:rd_sp(_, one, 1).
user:rd_sp(_, two, 2).
user:rd_sp(_, '3', 3).
user:rd_sp(_, two, 4).
user:rd_sp(_, 3, 5).
user:rd_sp(X, X, 6).
user:rd_sp(_, one, 7).
user:rd(rd_second_cut).
user:rd_second_cut(V) :- user:rd_c(A), member(K, [two, one, three]), user:rd_su(two, K, B), V is 100 * A + B.
user:rd_su(_, one, 1).
user:rd_su(_, two, B) :- user:rd_c(B), B > 1, !.
user:rd_su(_, one, 8).
user:rd_su(_, _, 9).
user:rd(rd_second_structure).
user:rd_second_structure(V) :-
    user:rd_c(A), member(K1, [f(1), g(2), 7]), member(K2, [g(A), f(A), f(A, 1), f, [A]]),
    user:rd_ss(K1, K2, B), V is 100 * A + B.
user:rd_ss(_, g(X), X).
user:rd_ss(_, f(X), B) :- user:rd_c(C), B is X + C.
user:rd_ss(_, f(_, _), 9).
user:rd_ss(_, f(X), X).
user:rd(rd_second_mixed).
user:rd_second_mixed(V) :-
    user:rd_c(A), A < 3, member(K1, [one, f(1), [1], [], 2]), member(K2, [f(1), [], [1], one, 2, '2', h]),
    user:rd_so(K1, K2, B), V is 100 * A + B.
user:rd_so(_, one, 1).
user:rd_so(_, [], 2).
user:rd_so(_, f(_), 3).
user:rd_so(_, [_|_], 4).
user:rd_so(_, 2, 5).
user:rd_so(_, one, 6).
user:rd_so(_, [_], 7).
user:rd_so(_, '2', 8).
user:rd_so(_, f(_), 9).
% The key second and the answer first.
user:rd(rd_second_output).
user:rd_second_output(V) :- user:rd_c(A), user:rd_sw(B, A), V is 100 * A + B.
user:rd_sw(X, 1) :- user:rd_c(X).
user:rd_sw(X, 2) :- X = 5.
user:rd_sw(6, 3).
user:rd_sw(X, 2) :- X = 7.

% The list [3,1,2,1] written in a clause, made by a builtin, built by clause
% heads, and with its tail filled in later. The machine keeps them in two forms.
user:rd_list(1, [3, 1, 2, 1]).
user:rd_list(2, L) :- append([3, 1], [2, 1], L).
user:rd_list(3, L) :- user:rd_down(4, L).
user:rd_list(4, [3|T]) :- T = [1|U], U = [2, 1].
user:rd_down(0, []).
user:rd_down(N, [X|L]) :- N > 0, user:rd_digit(N, X), M is N - 1, user:rd_down(M, L).
user:rd_digit(4, 3).
user:rd_digit(3, 1).
user:rd_digit(2, 2).
user:rd_digit(1, 1).
user:rd_number([], 0).
user:rd_number([X|L], N) :- user:rd_number(L, M), N is 10 * M + X.
user:rd(rd_select).
user:rd_select(V) :-
    user:rd_list(K, L), select(X, L, R), user:rd_number(R, N), V is 10000 * K + 1000 * X + N.
user:rd(rd_select_known).
user:rd_select_known(V) :-
    user:rd_list(K, L), member(X, [1, 9, 2]), select(X, L, R), user:rd_number(R, N), V is 10000 * K + 1000 * X + N.
user:rd(rd_select_rest).
user:rd_select_rest(V) :-
    user:rd_list(K, L), member(R, [[3, 2, 1], [3, 1|_], [3], []]), select(X, L, R), user:rd_number(R, N), V is 10000 * K + 1000 * X + N.
user:rd(rd_select_twice).
user:rd_select_twice(V) :- user:rd_list(K, L), select(1, L, M), select(X, M, R), user:rd_number(R, N), V is 1000 * K + 100 * X + N.
user:rd(rd_select_term).
user:rd_select_term(V) :- select(f(X), [g(1), f(2), f(Y), Z], R), Y = 5, ( Z = f(7) ; Z = h ), select(g(N), R, _), V is 10 * X + N.
user:rd(rd_select_list).
user:rd_select_list(V) :- append([1], [2], X), select(X, [[3], [1, 2], [2], [1|_]], [[A]|_]), V = A.
user:rd(rd_select_cut).
user:rd_select_cut(V) :- user:rd_c(A), user:rd_select_first(B), V is 10 * A + B.
user:rd_select_first(X) :- user:rd_list(_, L), select(X, L, _), X < 3, !.
user:rd(rd_select_all).
user:rd_select_all(V) :- user:rd_list(K, L), findall(X, select(X, L, _), Xs), user:rd_number(Xs, N), V is 10000 * K + N.
user:rd(rd_select_order).
user:rd_select_order(V) :- user:rd_order([1, 2, 3], L), user:rd_number(L, V).
user:rd_order([], []).
user:rd_order(L, [X|P]) :- select(X, L, R), user:rd_order(R, P).
user:rd(rd_select_goal).
user:rd_select_goal(V) :- user:rd_list(K, L), G = select(X, L, _), call(G), V is 10 * K + X.
% Other builtins that took only one of the two forms.
user:rd(rd_is_list).
user:rd_is_list(V) :- user:rd_list(V, L), is_list(L).
user:rd_is_list(V) :- member(L-V, [[]-5, [_]-6, [1|_]-7, [1, 2|a]-8, a-9, _-10, f([])-11]), is_list(L).
% A list that leads back into itself is none, but one that only holds such a
% term, or holds its own tail as an element, is.
user:rd_loop(1, L) :- L = [1|L].
user:rd_loop(2, L) :- L = [1, 2|T], T = [3|L].
user:rd_loop(3, L) :- L = [1, 2, 3, 4, 5|T], T = [6, 7, 8|T].
user:rd_loop(4, L) :- C = [1|C], L = [C, 2].
user:rd_loop(5, L) :- L = [E, E|E], E = [1].
user:rd_loop(6, L) :- append([1], [2], E), L = [E|T], T = [E|E].
user:rd(rd_is_list_loop).
user:rd_is_list_loop(V) :- user:rd_loop(K, L), ( is_list(L) -> V = K ; V is 10 + K ).
user:rd(rd_atom_chars_not).
user:rd_atom_chars_not(V) :- atom_chars(A, []), atom_length(A, V).
user:rd_atom_chars_not(V) :-
    member(L-V, [[a, bc]-1, [a, _]-2, [a, f(b)]-3, [a|_]-4, [a|b]-5, [a, []]-6, [a, b]-7]),
    catch(atom_chars(_, L), _, fail).
user:rd_atom_chars_not(V) :- user:rd_loop(V, L), V < 4, catch(atom_chars(_, L), _, fail).
user:rd(rd_atom_chars).
user:rd_atom_chars(V) :- X = b, atom_chars(V, [a, X, c]).
user:rd_atom_chars(V) :- append([a], [b], L), atom_chars(V, L).
user:rd_atom_chars(V) :- L = [x|T], T = [y], atom_chars(V, L).

% An answer of an aggregate is a copy: all of it stays when the goal is undone,
% at any depth, and its variables are new ones, other for each answer.
% rd_digest/2 makes a number of a term: 9 for a variable.
user:rd_digest(X, 9) :- var(X), !.
user:rd_digest(X, X) :- integer(X), !.
user:rd_digest(X, 8) :- float(X), !.
user:rd_digest(a, 6) :- !.
user:rd_digest([], 0) :- !.
user:rd_digest([X|L], N) :- !, user:rd_digest(X, A), user:rd_digest(L, B), N is ( 7 * B + A + 1 ) mod 100003.
user:rd_digest(f(X), N) :- !, user:rd_digest(X, A), N is 3 * A + 2.
user:rd_digest(X-Y, N) :- user:rd_digest(X, A), user:rd_digest(Y, B), N is ( 5 * A + 11 * B + 4 ) mod 100003.
user:rd_term(f(f(1))).
user:rd_term([3, 1]).
user:rd_term([[2], f([1, 2])-f(_), []]).
user:rd_term(X) :- user:rd_c(A), Y = f(A), X = [Y, Y].
user:rd_term(X) :- append([f(1)], [_, [4]], X).
user:rd_open(1, X, f(X)).
user:rd_open(2, X, [X, X]).
user:rd_open(3, X, [1, f(X)|X]).
user:rd_alias(A, B) :- A = B.
user:rd_aliases(A, B) :- user:rd_alias(A, B).
user:rd_aliases(A, B) :- user:rd_alias(A, B).
user:rd(rd_nested).
user:rd_nested(V) :- user:rd_c(A), findall(X, user:rd_term(X), L), user:rd_digest([A|L], V).
user:rd(rd_nested_unify).
user:rd_nested_unify(V) :- findall(X, X = [3, 1], L), L = [[A, B]], V is 10 * A + B.
user:rd_nested_unify(V) :- findall(X, X = f(f(1)), L), L = [f(f(V))].
user:rd_nested_unify(V) :- findall(X, user:rd_term(X), [f(f(V))|_]).
user:rd(rd_nested_member).
user:rd_nested_member(V) :- findall(X, user:rd_term(X), L), member(X, L), user:rd_digest(X, V).
user:rd(rd_nested_all).
user:rd_nested_all(V) :- aggregate_all(bag(X), user:rd_term(X), L), user:rd_digest(L, V).
user:rd_nested_all(V) :- aggregate_all(set(X), member(X, [f([2]), f([1]), f([2])]), L), user:rd_digest(L, V).
user:rd(rd_nested_in).
user:rd_nested_in(V) :- findall(L, ( user:rd_c(A), findall([A, f(B)], user:rd_c(B), L) ), Ls), user:rd_digest(Ls, V).
user:rd_nested_in(V) :- findall(A-L, ( user:rd_c(A), findall(X, user:rd_open(_, _, X), L) ), Ls), user:rd_digest(Ls, V).
% A template with a term in a term.
user:rd(rd_nested_template).
user:rd_nested_template(V) :- findall(f(f(A)), user:rd_c(A), L), user:rd_digest(L, V).
user:rd_nested_template(V) :- findall([A, B], ( user:rd_c(A), user:rd_c(B) ), L), user:rd_digest(L, V).
user:rd_nested_template(V) :- findall(f([A, f(3)])-[f(f(B)), A|f(_)], user:rd_k(A, B), L), L = [f([A, X])-[f(Y), _|_]|_], Y = f(one), user:rd_digest([A, X], V).
user:rd_nested_template(V) :- user:rd_wide([1, 2], 3, 4, 5, V).
user:rd_wide(P, Q, R, S, V) :- findall([[P, [Q]], [[R], f(S)], [A, [[A]]]], user:rd_c(A), L), user:rd_digest([L, P, Q, R, S], V).
% The variables: shared in an answer, but by no two answers, and not the caller's.
user:rd(rd_nested_variable).
user:rd_nested_variable(V) :- findall(X, user:rd_open(_, _, X), [f(A), [B, C], [_, f(D)|E]]), A = 1, B = 2, D = [3], user:rd_digest([A, B, C, D, E], V).
user:rd_nested_variable(V) :- findall(X-Y, user:rd_aliases(X, Y), [A-B, C-D]), A = 1, C = 2, user:rd_digest([A, B, C, D], V).
user:rd_nested_variable(V) :- Z = f(Y), findall(X-Z, user:rd_c(X), [A-f(B), _-C|_]), B = 4, user:rd_digest([A, B, C, Y, Z], V).
user:rd_nested_variable(V) :- Z = f(Y), findall(X-Z, user:rd_c(X), L), Y = 4, user:rd_digest([L, Z], V).
% Out of a throw and a cut in the goal.
user:rd(rd_nested_throw).
user:rd_nested_throw(V) :- findall(X, catch(( user:rd_term(Y), Y = [_|_], throw(t(Y)) ), t(Z), X = f(Z)), L), user:rd_digest(L, V).
user:rd_nested_throw(V) :- catch(user:rd_nested_thrower, t(L), user:rd_digest(L, V)).
user:rd_nested_throw(V) :- findall(X, user:rd_nested_first(X), L), user:rd_digest(L, V).
user:rd_nested_thrower :- findall(X, ( user:rd_term(X), findall(Y, user:rd_term(Y), L), throw(t([X|L])) ), _).
user:rd_nested_first(X) :- user:rd_term(X), X = [_, _, _], !.
% A deep term and a long list.
user:rd(rd_nested_deep).
user:rd_nested_deep(V) :- user:rd_up(30000, X), findall(X-A, user:rd_c(A), [_, Y-_|_]), user:rd_depth(Y, V).
user:rd_nested_deep(V) :- user:rd_up(30000, X), copy_term(X, Y), user:rd_depth(Y, V).
user:rd_nested_deep(V) :- user:rd_count(30000, X), findall(X-A, user:rd_c(A), [_, Y-_|_]), length(Y, V).
user:rd_up(0, 0) :- !.
user:rd_up(N, f(X)) :- M is N - 1, user:rd_up(M, X).
user:rd_depth(0, 0) :- !.
user:rd_depth(f(X), N) :- user:rd_depth(X, M), N is M + 1.
user:rd_count(0, []) :- !.
user:rd_count(N, [N|L]) :- M is N - 1, user:rd_count(M, L).
% copy_term/2 makes the same copy.
user:rd(rd_copy_term).
user:rd_copy_term(V) :- user:rd_term(X), copy_term(X, Y), user:rd_digest(Y, V).
user:rd_copy_term(V) :- X = [1|T], T = [A, f(B)|C], B = C, copy_term(X, Y), A = 2, B = [3], user:rd_digest([X, Y], V).
user:rd_copy_term(V) :- copy_term(f(X)-X, f(A)-B), A = 2, user:rd_digest([X, A, B], V).
user:rd_copy_term(V) :- X = Y, copy_term([X, Y, _], [A, B, C]), A = 2, user:rd_digest([A, B, C, X], V).
user:rd_copy_term(V) :- X = Y, Y = Z, Z = X, copy_term(X-Z, A-B), A = 3, user:rd_digest([A, B, Y], V).
% A term with each part in it twice: 2^40 paths through 40 terms. SWI-Prolog
% shares a ground term in copy_term/2, but writes an answer of findall/3 out.
user:rd(rd_shared_term).
user:rd_shared_term(V) :- user:rd_twice(40, X), copy_term(X, Y), user:rd_left(Y, V).
user:rd_shared_term(V) :- user:rd_twice(12, X), findall(X-Y, member(Y, [X, _]), [_, Y-_|_]), user:rd_left(Y, V).
user:rd_shared_term(V) :- user:rd_twice(12, X), findall(Y, ( copy_term(X, Z), findall(Z, user:rd_c(_), Y) ), [[_, Y|_]]), user:rd_left(Y, V).
user:rd_twice(0, 0) :- !.
user:rd_twice(N, g(X, X)) :- M is N - 1, user:rd_twice(M, X).
user:rd_left(0, 0) :- !.
user:rd_left(g(X, _), N) :- user:rd_left(X, M), N is M + 1.
% A cyclic term is copied by SWI-Prolog, and is an error that can be caught here.
% Either way the query goes on as usual.
user:rd(rd_cyclic_term).
user:rd_cyclic_term(V) :- catch(( X = f(a, X), copy_term(X, _), E = none ), error(E, _), true), user:rd_cyclic(E), user:rd_after(V).
user:rd_cyclic_term(V) :- catch(( X = [a|X], copy_term(X, _), E = none ), error(E, _), true), user:rd_cyclic(E), user:rd_after(V).
user:rd_cyclic_term(V) :- catch(user:rd_cyclic_answer(E), error(E, _), true), user:rd_cyclic(E), user:rd_after(V).
user:rd_cyclic_term(V) :- catch(user:rd_cyclic_inside(E), error(E, _), true), user:rd_cyclic(E), user:rd_after(V).
user:rd_cyclic_answer(none) :- findall(X, ( user:rd_c(Y), X = f(Y, X) ), _).
user:rd_cyclic_inside(none) :- findall([X], ( user:rd_c(_), X = g(Y), Y = [X] ), _).
user:rd_cyclic(none).
user:rd_cyclic(representation_error(cyclic_term)).
user:rd_after(V) :- findall(X, user:rd_term(X), L), copy_term(L, M), user:rd_digest(M, V).
user:rd_after(0).

% The standard order of terms. The lists of rd_way/3 are the same ones, written in a
% clause, built by clause heads, made by append/3 and findall/3, and with items and a
% tail that are bound later. F# has two forms of a list, and the order is that of the
% list.
user:rd_way(written, N, L) :- user:rd_sample(N, L).
user:rd_way(heads, N, L) :- user:rd_sample(N, M), user:rd_cells(M, L).
user:rd_way(append, N, L) :- user:rd_sample(N, M), append(M, [], L).
user:rd_way(findall, N, L) :- user:rd_sample(N, M), findall(X, member(X, M), L).
user:rd_way(later, N, L) :- user:rd_sample(N, M), ( M = [X|T] -> L = [Y|U], U = T, Y = X ; L = M ).
user:rd_cells([], []).
user:rd_cells([X|L], [X|M]) :- user:rd_cells(L, M).
user:rd_sample(1, []).
user:rd_sample(2, [1]).
user:rd_sample(3, [1, 2]).
user:rd_sample(4, [1, 2, 3]).
user:rd_sample(5, [2]).
user:rd_sample(6, [1.0]).
user:rd_sample(7, [[1], [2]]).
user:rd_sample(8, [[1, 2]]).
user:rd_sample(9, [f(1), a]).
user:rd_other(1, 5).
user:rd_other(2, 1.5).
user:rd_other(3, 'A').
user:rd_other(4, x).
user:rd_other(5, f([1, 2])).
user:rd_other(6, a - b).
user:rd_other(7, z(1, 2)).
user:rd_other(8, a(1, 2, 3)).
user:rd_order_number(<, 1).
user:rd_order_number(=, 2).
user:rd_order_number(>, 3).
user:rd_code([], 0).
user:rd_code([D|L], N) :- user:rd_code(L, M), N is (M * 4 + D) mod 1000003.
user:rd_test(1, A, B) :- A @< B.
user:rd_test(2, A, B) :- A @=< B.
user:rd_test(3, A, B) :- A @> B.
user:rd_test(4, A, B) :- A @>= B.
user:rd_test(5, A, B) :- A == B.
user:rd_test(6, A, B) :- A \== B.
user:rd(rd_compare_lists).
user:rd_compare_lists(V) :- user:rd_pair_of_ways(S, T), findall(D, ( user:rd_way(S, _, A), user:rd_way(T, _, B), compare(O, A, B), user:rd_order_number(O, D) ), L), user:rd_code(L, V).
user:rd_pair_of_ways(S, T) :- member(S, [written, heads, append, findall, later]), member(T, [written, append, later]).
user:rd(rd_compare_others).
user:rd_compare_others(V) :- member(S, [written, heads, append, later]), findall(D, ( user:rd_way(S, _, A), user:rd_other(_, B), compare(O, A, B), user:rd_order_number(O, D) ), L), user:rd_code(L, V).
user:rd_compare_others(V) :- member(S, [written, append]), findall(D, ( user:rd_way(S, _, A), user:rd_other(_, B), compare(O, f(B), f(A)), user:rd_order_number(O, D) ), L), user:rd_code(L, V).
user:rd(rd_compare_tests).
user:rd_compare_tests(V) :- member(I, [1, 2, 3, 4, 5, 6]), findall(D, ( user:rd_way(heads, N, A), user:rd_way(append, M, B), user:rd_test(I, A, B), D is N * 10 + M ), L), user:rd_code(L, V).
user:rd_compare_tests(V) :- member(I, [1, 2, 3, 4, 5, 6]), findall(D, ( user:rd_way(later, N, A), user:rd_other(M, B), user:rd_test(I, B, A), D is N * 10 + M ), L), user:rd_code(L, V).
user:rd(rd_sort_lists).
user:rd_sort_lists(V) :- user:rd_all_ways(L), sort(L, M), user:rd_digest(M, V).
user:rd_sort_lists(V) :- user:rd_all_ways(L), msort(L, M), user:rd_digest(M, V).
user:rd_sort_lists(V) :- user:rd_all_ways(L), sort(L, M), length(M, V).
user:rd_sort_lists(V) :- aggregate_all(set(A), user:rd_way(_, _, A), M), user:rd_digest(M, V).
user:rd_sort_lists(V) :- aggregate_all(set(A), ( user:rd_way(_, _, A) ; user:rd_other(_, A) ), M), length(M, V).
user:rd_all_ways(L) :- findall(A, user:rd_way(_, _, A), L).
% What is bound inside the terms counts, and what is undone no longer does.
user:rd(rd_compare_bound).
user:rd_compare_bound(V) :- A = f(X), B = f(Y), X = 2, Y = 1, sort([A, B], [f(V)|_]).
user:rd_compare_bound(V) :- A = f(X), B = f(Y), X = g(Z), Z = 1, Y = g(1), compare(O, A, B), user:rd_order_number(O, V).
user:rd_compare_bound(V) :- A = f(X), member(X, [3, 1, 2]), compare(O, A, f(2)), user:rd_order_number(O, V).
user:rd_compare_bound(V) :- X = [3|T], Y = [1|T], member(T, [[2], [], [2, 1]]), sort([X, Y, f(X), [1, 2], f([3, 2])], L), length(L, V).
user:rd_compare_bound(V) :- A = f(X, _), B = f(Y, _), X = Y, sort([A, B, A, X, Y], L), length(L, V).
user:rd(rd_compare_edges).
user:rd_compare_edges(V) :- user:rd_edge(A, B), compare(O, A, B), user:rd_order_number(O, V).
user:rd_edge(1, 1.0).
user:rd_edge(1.0, 1).
user:rd_edge(2, 1.5).
user:rd_edge(0.0, -0.0).
user:rd_edge([], a).
user:rd_edge([], 'A').
user:rd_edge('', []).
user:rd_edge([], 1).
user:rd_edge([], f(x)).
user:rd_edge([], _).
user:rd_edge([1|_], [1]).
user:rd_edge([1|a], [1]).
user:rd_edge([1, 2|a], [1, 2]).
user:rd_edge([1|T], [1|T]).
user:rd_edge([b], a - b).
user:rd_edge([1, 2, 3], f(0, 0)).
user:rd_edge([9], a(1, 2, 3)).
user:rd(rd_compare_cyclic).
user:rd_compare_cyclic(V) :- X = f(X, 1), Y = f(Y, 1), compare(O, X, Y), user:rd_order_number(O, V).
user:rd_compare_cyclic(V) :- X = f(X, 1), Y = f(f(Y, 1), 2), ( X \== Y -> V = 1 ; V = 0 ).
user:rd_compare_cyclic(V) :- X = [a|X], Y = [a, a|Y], ( X == Y -> V = 1 ; V = 0 ).

% What a cyclic term is refused for, and that the query goes on after it. The goals have
% no `user:`, as F# does not end when a clause builds a term in a term around a cyclic one.
user:rd(rd_cyclic_error).
user:(rd_cyclic_error(V) :- rd_cyclic_pair(X, Y), member(N, [1, 2, 3, 4, 5, 6, 7, 8]), catch(rd_cyclic_goal(N, X, Y, V), error(E, _), rd_cyclic_number(E, N, V))).
user:(rd_cyclic_error(V) :- sort([2, 1], [V|_])).
user:(rd_cyclic_pair(X, Y) :- X = f(X, 1), Y = f(Y, 2)).
user:(rd_cyclic_pair(X, Y) :- X = [X, 1], append([Z], [2], Y), Z = Y).
user:rd_cyclic_number(representation_error(cyclic_term), N, N).
user:(rd_cyclic_goal(1, X, Y, 0) :- compare(_, X, Y)).
user:(rd_cyclic_goal(2, X, Y, 0) :- X @< Y).
user:(rd_cyclic_goal(3, X, Y, 0) :- X @>= Y).
user:(rd_cyclic_goal(4, X, Y, 0) :- append([X], [Y], L), sort(L, _)).
user:(rd_cyclic_goal(5, X, Y, 0) :- append([Y], [X], L), msort(L, _)).
user:(rd_cyclic_goal(6, X, _, 0) :- copy_term(X, _)).
user:(rd_cyclic_goal(7, X, Y, 0) :- findall(Z, rd_either(X, Y, Z), _)).
user:(rd_cyclic_goal(8, X, Y, 0) :- aggregate_all(set(Z), rd_either(X, Y, Z), _)).
user:rd_either(X, _, X).
user:rd_either(_, Y, Y).

% Clauses with more registers than a bank of the register array holds: past X99,
% A99 and Y383, and templates with that many terms. Each answer is a sum in which
% every variable has a weight of its own, so a lost or exchanged one shows.

%% large_clause(?Name, -Clause)
%  The clauses of Name/1, a few sizes each, and of what they call.
large_clause(rd_large_calls, (H :- Body)) :-
    member(N, [49, 120, 410]), numbered(N, Is, Vs, Sum),
    maplist([I, V, rd_step(I, V)]>>true, Is, Vs, Calls),
    append(Calls, [R is Sum], Goals), conjunction(Goals, Body), H = rd_large_calls(R).
large_clause(rd_large_build, (rd_large_build(R) :- T = L, rd_sum(T, 1, 0, R))) :-
    member(N, [49, 120]), compounds(N, L).
large_clause(rd_large_redo, (rd_large_redo(R) :- T = L, member(X, [1, 2, 3]), rd_sum(T, X, 0, R))) :-
    member(N, [49, 120]), compounds(N, L).
large_clause(rd_large_branch, (rd_large_branch(R) :- T = L, U = g(T), ( X = 1 ; X = 2 ),
                               ( X > 1 -> W = U ; W = g([f(7)]) ), W = g(Y), rd_sum(Y, 1, 0, R))) :-
    member(N, [49, 120]), compounds(N, L).
large_clause(rd_large_head, Clause) :-
    member(N, [49, 120]), numbered(N, Is, Vs, Sum), T =.. [t|Vs], G =.. [t|Is],
    member(Clause, [(rd_large_head(R) :- rd_large_head(N, G, R)),
                    (rd_large_head(N, T, S) :- rd_step(1, Z), S is Sum + Z)]).
large_clause(rd_large_template, (rd_large_template(R) :- findall(Fs, ( T = L, member(X, [1, 2]), T = [_|_] ), As),
                                 rd_sum_all(As, 0, R))) :-
    member(N, [49, 120]), numlist(1, N, Is), template(Is, X, Fs), K is N // 3, compounds(K, L).
large_clause(rd_large_arguments, Clause) :-
    member(N, [99, 100, 101, 130]), numbered(N, Is, Vs, Sum),
    atom_concat(rd_large_arguments_, N, Name), QC =.. [Name, R|Is], QH =.. [Name, S|Vs],
    append(Before, [_], Is), append(Before, [none], Others), Wrong =.. [Name, 0|Others],
    member(Clause, [(rd_large_arguments(R) :- QC), Wrong, (QH :- S is Sum)]).

% A compound in place of an argument past A99. What the register still holds is the
% head's variable, which has to stay as it is.
large_clause(rd_large_staging, Clause) :-
    member(N, [60, 130]), numbered(N, Is, Ws, Sum), length(Vs, N), append(Vs0, [Z], Vs), append(Is0, [Last], Is),
    atom_concat(rd_large_staging_, N, Name), atom_concat(Name, '_terms', Terms),
    append(Is0, [_], Others), Query =.. [Name, R|Others], Head =.. [Name, R|Vs],
    maplist([V, f(V)]>>true, Vs0, Fs0), append(Fs0, [f(Last)], Fs), Call =.. [Terms, S|Fs],
    maplist([W, f(W)]>>true, Ws, Gs), Callee =.. [Terms, S|Gs],
    member(Clause, [(rd_large_staging(R) :- Query), (Head :- Call, ( var(Z) -> R = S ; R = 0 )), (Callee :- S is Sum)]).

% Terms with more than 99 arguments as goals.
large_clause(rd_large_called, (rd_large_called(R) :- Goal)) :-
    numlist(1, 130, Is), G =.. [rd_large_arguments_130, R|Is],
    append(First, [Y, Z], Is), G2 =.. [rd_large_arguments_130, R|First],
    W =.. [rd_large_arguments_130, 1|Is],
    member(Goal, [(T = G, call(T)), call(G2, Y, Z), catch(G, _, R = 0), (\+ W, \+ \+ G, R = 1),
                  (catch((G, throw(x(R))), x(R1), R = R1)), (findall(R, (W ; G), L), member(R1, L), R = R1)]).

% The choice point, and the catcher, are older than the longer register array.
large_clause(rd_large_again, (rd_large_again(R) :- Goal)) :-
    member(Goal, [(rd_c(X), rd_large_half(X, S), X > 1, rd_large_half(X, S1), R is S + S1),
                  (rd_c(X), catch((rd_large_half(X, S), throw(x(S))), x(S1), true), rd_large_half(X, S2), R is S1 - S2 + X)]).
large_clause(rd_large_again, (rd_large_half(X, R) :- Body)) :-
    numbered(120, Is, Vs, Sum), maplist([I, V, rd_step(I, V)]>>true, Is, Vs, Calls),
    append(Calls, [R is X * 1000 + Sum], Goals), conjunction(Goals, Body).

%% numbered(+N, -Numbers, -Variables, -Sum)
numbered(N, [1|Is], [V|Vs], Sum) :-
    numlist(2, N, Is), length([V|Vs], N),
    foldl([I, W, Sum0, Sum0 + I * W]>>true, Is, Vs, V, Sum).

template([], _, []).
template([I|Is], X, [f(I, _, X)|Fs]) :- template(Is, X, Fs).

compounds(N, L) :- findall(f(I), between(1, N, I), L).

conjunction([G], G) :- !.
conjunction([G|Gs], (G, Rest)) :- conjunction(Gs, Rest).

user:rd_step(I, V) :- V is I * 3 + 1.
user:rd_sum([], _, Sum, Sum).
user:rd_sum([f(X)|T], W, Sum0, Sum) :- Sum1 is Sum0 + W * X, W1 is W + 1, user:rd_sum(T, W1, Sum1, Sum).
user:rd_sum_all([], Sum, Sum).
user:rd_sum_all([[]|T], Sum0, Sum) :- user:rd_sum_all(T, Sum0, Sum).
user:rd_sum_all([[f(I, _, X)|Fs]|T], Sum0, Sum) :- Sum1 is Sum0 + I * X, user:rd_sum_all([Fs|T], Sum1, Sum).

:- setof(Name, Clause^Body^clause(large_clause(Name, Clause), Body), Names),
   forall(member(Name, Names), assertz(user:rd(Name))),
   forall(large_clause(_, Clause), assertz(user:Clause)).

%% stated_limit(?Name, ?Answers)
%  Where F# is other than SWI-Prolog on purpose (docs/WAM_FSHARP_TARGET.md), with
%  the answers it has to give.
stated_limit(rd_cyclic_error, [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1]).

%% known_wrong(?Mode, ?Name, ?Answers)
%  Faults that are left, with the answers they give. None now.
:- dynamic known_wrong/3.

right_answers(Name, Answers) :-
    stated_limit(Name, Answers), !.
right_answers(Name, Answers) :-
    Goal =.. [Name, V],
    findall(V, user:Goal, Answers).

indicators(Is) :-
    findall(M:N/A, ( member(M, [user, rd_alpha]), current_predicate(M:N/A), sub_atom(N, 0, _, _, rd_),
                     functor(H, N, A), \+ predicate_property(M:H, imported_from(_)) ), Is0),
    sort(Is0, Is).

build(Mode, Dir) :-
    tmp_root(Root), get_time(T), Stamp is floor(T * 1000000),
    format(atom(Name), 'wam_fsharp_redo_~w_~w', [Mode, Stamp]),
    directory_file_path(Root, Name, Dir0), absolute_file_name(Dir0, Dir),
    setenv('DOTNET_CLI_TELEMETRY_OPTOUT', '1'),
    setenv('DOTNET_NOLOGO', '1'),
    indicators(Is),
    write_wam_fsharp_project(Is, [module_name(wam_redo), no_kernels(true), emit_mode(Mode),
                                  conformance_main(true)], Dir),
    directory_file_path(Dir, 'Program.fs', Program),
    read_file_to_string(Program, Text0, []),
    once(sub_string(Text0, Before, _, _, "/// Boolean success signal for a ground 0-arity wrapper")),
    sub_string(Text0, 0, Before, _, Context),
    main_file(MainFile), read_file_to_string(MainFile, Main, []),
    setup_call_cleanup(open(Program, write, S), format(S, '~s~s', [Context, Main]), close(S)),
    run_ok(['build', '--nologo', '-v', 'q'], Dir, _).

:- prolog_load_context(directory, Here),
   atom_concat(Here, '/fixtures/fsharp_redo_answers/main.fs', Path),
   assertz(main_file(Path)).

run_ok(Args, Dir, Lines) :-
    process_create(path(dotnet), Args, [cwd(Dir), stdout(pipe(Out)), stderr(null), process(Pid)]),
    read_string(Out, _, Text), close(Out),
    process_wait(Pid, Status),
    (   Status == exit(0)
    ->  split_string(Text, "\n", "\r", Lines0), exclude(==(""), Lines0, Lines)
    ;   throw(error(command_failed(Args, Status, Text), _))
    ).

with_project(Mode, Dir, Goal) :-
    setup_call_cleanup(build(Mode, Dir), once(Goal),
                       ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true )).

%% ask(+Dir, +Args, -Pairs)
%  Pairs has Key-Words for each line, in order.
ask(Dir, Args, Pairs) :-
    run_ok(['run', '--no-build', '--'|Args], Dir, Lines),
    maplist([Line, Key-Words]>>( split_string(Line, " ", "", [KeyText|Texts]),
                                 atom_string(Key, KeyText), maplist(word, Texts, Words) ),
            Lines, Pairs).

word(Text, Word) :-
    ( catch(number_string(Number, Text), _, fail) -> Word = Number ; atom_string(Word, Text) ).

findings(Mode, Dir, Findings) :-
    findall(N, user:rd(N), Names),
    findall(Key, ( member(N, Names), atom_concat(N, '/1', Key) ), Keys),
    ask(Dir, Keys, Pairs),
    pairs_keys(Pairs, Got), assertion(Got == Keys),
    findall(Finding,
            ( member(Key-Answers, Pairs), atom_concat(N, '/1', Key),
              right_answers(N, Right), finding(Mode, N, Right, Answers, Finding) ),
            Findings).

finding(Mode, N, Right, Got, N-Finding) :-
    (   known_wrong(Mode, N, Recorded)
    ->  (   Got == Right -> Finding = known_wrong_is_right
        ;   Got \== Recorded, Finding = [expected(Recorded), got(Got)]
        )
    ;   Got \== Right, Finding = [expected(Right), got(Got)]
    ).

%% builtin_keys(+Dir, -Keys)
%  Every name/arity that a BuiltinCall case of the generated runtime names.
builtin_keys(Dir, Keys) :-
    directory_file_path(Dir, 'WamRuntime.fs', File),
    read_file_to_string(File, Text, []),
    findall(Key,
            ( sub_string(Text, _, _, After, "| BuiltinCall (\""), sub_string(Text, _, After, 0, Rest),
              once(sub_string(Rest, End, _, _, "\"")), sub_string(Rest, 0, End, _, Raw),
              atomic_list_concat(Parts, '\\\\', Raw), atomic_list_concat(Parts, '\\', Key) ),
            Keys0),
    sort(Keys0, Keys).

dotnet :- catch(absolute_file_name(path(dotnet), _, [access(execute), file_errors(fail)]), _, fail).

:- begin_tests(wam_fsharp_redo_answers).

test(interpreter, [condition(dotnet), Wrong == []]) :-
    with_project(interpreter, Dir, findings(interpreter, Dir, Wrong)).

test(functions, [condition(dotnet), Wrong-Leaving-Unknown == []-[]-[]]) :-
    with_project(functions, Dir,
        ( findings(functions, Dir, Wrong), builtins(Dir, Leaving, Unknown) )).

:- end_tests(wam_fsharp_redo_answers).

%% builtins(+Dir, -Leaving, -Unknown)
%  Leaving: builtins that a lowered function runs itself although `step` leaves
%  a choice point or goes elsewhere. Unknown: ones that no sample succeeds with.
builtins(Dir, Leaving, Unknown) :-
    builtin_keys(Dir, Keys),
    ask(Dir, ['--builtins'|Keys], Pairs),
    pairs_keys(Pairs, Got), assertion(Got == Keys),
    % The samples do find the builtins that leave a choice point.
    assertion(forall(member(Key, ['member/2', 'select/3']), memberchk(Key-[choice], Pairs))),
    findall(Key-What, ( member(Key-[What], Pairs), native(Key), memberchk(What, [choice, other]) ), Leaving),
    findall(Key, ( member(Key-[never], Pairs), native(Key), Key \== 'fail/0' ), Unknown).

native(Key) :- atom_string(Key, S), wam_fsharp_lowered_emitter:det_builtin_fs(S).

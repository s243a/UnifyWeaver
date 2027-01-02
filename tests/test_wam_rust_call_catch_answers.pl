:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_call_catch_answers.pl
%
% call/N and catch/3 give every answer of their goal on the Rust WAM target.
% Both machines ran the goal in a nested run and dropped its other answers. See
% docs/reports/wam_rust_call_catch_answers.md.
%
% Every query cq_t_<Name>/0 runs on both machines: `value` (WamState) and
% `cells` (UW_WAM_CELLS=1: the heap-cell machine, CellWam), and is compared with
% SWI-Prolog running the SAME clauses in this process.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_call_catch_answers.pl

:- module(test_wam_rust_call_catch_answers, [test_wam_rust_call_catch_answers/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Programs.
% ---------------------------------------------------------------------

:- discontiguous cq_clause/1, cq_part/1.

cq_clause(cq_p(1)).
cq_clause(cq_p(2)).
cq_clause(cq_p(3)).
cq_clause(cq_q(a)).
cq_clause(cq_q(b)).
% Two answers, then a ball.
cq_clause(cq_mt(1)).
cq_clause(cq_mt(2)).
cq_clause((cq_mt(3) :- throw(oops))).
cq_clause(cq_mem(X, [X|_])).
cq_clause((cq_mem(X, [_|T]) :- cq_mem(X, T))).
cq_clause(cq_app([], L, L)).
cq_clause((cq_app([H|T], L, [H|R]) :- cq_app(T, L, R))).

% call/1: the last goal of a clause, a goal in the middle, and a goal of a
% findall/3.
cq_clause((cq_g(X) :- G = cq_p(X), call(G))).
cq_clause((cq_t_call_last :- findall(X, cq_g(X), L), L == [1, 2, 3])).
cq_clause((cq_t_call_retry :- cq_g(X), X > 2)).
cq_clause((cq_t_call_middle :- call(cq_p(X)), call(cq_q(Y)), X > 1, Y == b)).
cq_clause((cq_t_call_findall :- findall(X, call(cq_p(X)), L), L == [1, 2, 3])).
cq_clause((cq_t_call_two :- findall(X-Y, ( call(cq_p, X), call(cq_q, Y) ), L), L == [1-a, 1-b, 2-a, 2-b, 3-a, 3-b])).
cq_clause((cq_t_call_var :- findall(X, ( cq_mem(G, [cq_p(X), cq_q(X)]), call(G) ), L), L == [1, 2, 3, a, b])).
cq_clause((cq_t_call_count :- aggregate_all(count, call(cq_p, _), N), N == 3)).
cq_clause((cq_t_call_forall :- forall(call(cq_p, X), X > 0), \+ forall(call(cq_p, X), X < 3))).
% call/N, nested, of builtins and of a list goal.
cq_clause((cq_t_calln :- findall(X, call(cq_p, X), L), L == [1, 2, 3])).
cq_clause((cq_t_calln_nested :- findall(X, call(call(call(cq_p)), X), L), L == [1, 2, 3])).
cq_clause((cq_t_calln_term :- findall(X, ( G = call(cq_p, X), call(G) ), L), L == [1, 2, 3])).
cq_clause((cq_t_calln_partial :- findall(X, call(member(X), [a, b, c]), L), L == [a, b, c])).
cq_clause((cq_t_calln_modes :- findall(X-Y, call(cq_app(X), Y, [1, 2]), L), L == [[]-[1, 2], [1]-[2], [1, 2]-[]])).
cq_clause((cq_t_call_between :- findall(X, ( G = between(1, 3, X), call(G) ), L), L == [1, 2, 3])).
cq_clause((cq_t_maplist :- maplist(call(cq_g), [1, 2, 3]))).

% A builtin with more answers, called last in a clause: its redo goes on at the
% end of the clause, not at the next instruction.
cq_clause((cq_last_member(X) :- G = member(X, [1, 2, 3]), call(G))).
cq_clause((cq_last_between(X) :- G = between(1, 3, X), call(G))).
cq_clause((cq_last_select(X) :- G = select(X, [1, 2, 3], _), call(G))).
cq_clause((cq_last_catch(X) :- catch(member(X, [1, 2, 3]), _, true))).
cq_clause((cq_last_recovery(X) :- catch(throw(a), a, member(X, [1, 2, 3])))).
cq_clause((cq_last_calln(X) :- call(cq_last_member, X))).
cq_clause(cq_after_last(99)).
cq_clause((cq_t_last_member :- findall(X, cq_last_member(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_between :- findall(X, cq_last_between(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_select :- findall(X, cq_last_select(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_catch :- findall(X, cq_last_catch(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_recovery :- findall(X, cq_last_recovery(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_calln :- findall(X, cq_last_calln(X), L), L == [1, 2, 3])).
cq_clause((cq_t_last_bound :- cq_last_member(2), cq_last_member(X), X > 2)).
cq_clause((cq_t_last_clause :- cq_new([( cq_d(1) :- true ), ( cq_d(2) :- true )]), findall(X, cq_last_clause(X), L), L == [1, 2])).
cq_clause((cq_last_clause(X) :- G = clause(cq_d(X), true), call(G))).
cq_clause((cq_t_last_rule :- cq_new([( cq_d(1) :- true ), ( cq_d(X) :- member(X, [2, 3]) )]), findall(X, cq_last_rule(X), L), L == [1, 2, 3])).
cq_clause((cq_last_rule(X) :- G = cq_d(X), call(G))).

% Control constructs, and a cut that is local to the goal.
cq_clause((cq_t_conj :- findall(X, ( G = ( cq_p(X), X > 1 ), call(G) ), L), L == [2, 3])).
cq_clause((cq_t_conj_two :- findall(X/Y, ( G = ( cq_p(X), cq_p(Y), X + Y =:= 5 ), call(G) ), L), L == [2/3, 3/2])).
cq_clause((cq_t_disj :- findall(X, ( G = ( cq_p(X) ; cq_q(X) ), call(G) ), L), L == [1, 2, 3, a, b])).
cq_clause((cq_t_ite_then :- findall(X, ( G = ( cq_p(X), X > 1 -> true ; X = 0 ), call(G) ), L), L == [2])).
cq_clause((cq_t_ite_branch :- findall(X, ( G = ( \+ cq_p(5) -> cq_p(X) ; true ), call(G) ), L), L == [1, 2, 3])).
cq_clause((cq_t_ite_else :- findall(X, ( G = ( fail -> X = 1 ; cq_p(X) ), call(G) ), L), L == [1, 2, 3])).
cq_clause((cq_t_if :- findall(X, ( G = ( cq_p(X) -> true ), call(G) ), L), L == [1])).
cq_clause((cq_t_not_inside :- findall(X, ( G = ( cq_p(X), \+ X = 2 ), call(G) ), L), L == [1, 3])).
cq_clause((cq_t_not_conj :- G = ( cq_p(X), X > 5 ), \+ G)).
cq_clause((cq_t_not_conj_fails :- G = ( cq_p(X), X > 2 ), \+ G)).
cq_clause((cq_no :- fail)).
cq_clause((cq_throws :- throw(b))).
cq_clause((cq_t_not_atom :- G = cq_no, \+ G)).
cq_clause((cq_t_not_atom_fails :- G = true, \+ G)).
cq_clause((cq_t_not_ball :- G = cq_throws, catch(( \+ G, fail ), b, true))).
cq_clause((cq_t_call_inside :- call(( cq_p(X), call(( cq_q(Y), Y == b )) )), X == 1)).
cq_clause((cq_t_same_twice :- findall(X, ( cq_p(X), call(( true ; true )) ), L), L == [1, 1, 2, 2, 3, 3])).
cq_clause((cq_cut(X) :- call(( cq_p(X), ! )))).
cq_clause(cq_cut(9)).
cq_clause((cq_t_cut_local :- findall(X, cq_cut(X), L), L == [1, 9])).
cq_clause((cq_t_cut_last :- findall(X, ( G = ( cq_p(X), X > 1, ! ), call(G) ), L), L == [2])).
cq_clause((cq_t_cut_each :- findall(X-Y, ( cq_p(X), G = ( cq_q(Y), ! ), call(G) ), L), L == [1-a, 2-a, 3-a])).
cq_clause((cq_t_cut_alone :- findall(X, ( cq_p(X), call(!) ), L), L == [1, 2, 3])).
% A cut after the call takes its answers away.
cq_clause((cq_one(X) :- call(cq_p, X), !)).
cq_clause((cq_t_cut_after :- findall(X, cq_one(X), L), L == [1])).

% Goals that want one answer still retry inside.
cq_clause((cq_t_once :- once(( call(cq_p, X), X > 1 )), X == 2)).
cq_clause((cq_t_once_term :- G = once(( cq_p(X), X > 1 )), call(G), X == 2)).
cq_clause((cq_t_once_catch :- once(( catch(cq_p(X), _, true), X > 1 )), X == 2)).
cq_clause((cq_t_ignore :- ignore(( call(cq_p, X), X > 2 )), X == 3)).
cq_clause((cq_t_condition :- ( call(cq_p, X), X > 1 -> X == 2 ; fail ))).
cq_clause((cq_t_exclude :- exclude(cq_big, [1, 2, 3, 4], L), L == [1, 2])).
cq_clause((cq_big(X) :- call(( cq_p(Y), Y > 1, X > Y )))).

% catch/3: every answer of the goal and of the recovery.
cq_clause((cq_c(X) :- catch(cq_p(X), _, true))).
cq_clause((cq_t_catch_last :- findall(X, cq_c(X), L), L == [1, 2, 3])).
cq_clause((cq_t_catch_retry :- catch(member(X, [1, 2, 3]), _, true), X > 1)).
cq_clause((cq_t_catch_two :- findall(A-B, ( cq_c(A), cq_c(B), A < B ), L), L == [1-2, 1-3, 2-3])).
cq_clause((cq_t_catch_nested :- findall(X, catch(catch(cq_mem(X, [1, 2, 3]), a, true), b, true), L), L == [1, 2, 3])).
cq_clause((cq_t_catch_sum :- aggregate_all(sum(X), catch(cq_p(X), _, true), S), S == 6)).
cq_clause((cq_t_catch_cut :- findall(X, catch(( member(X, [1, 2, 3]), ! ), _, true), L), L == [1])).
cq_clause((cq_t_catch_cut_alone :- findall(X, ( cq_p(X), catch(!, _, true) ), L), L == [1, 2, 3])).
cq_clause((cq_t_catch_fail :- \+ catch(fail, _, true), \+ catch(throw(a), a, fail))).
cq_clause((cq_t_recovery :- findall(X, catch(throw(b), b, cq_p(X)), L), L == [1, 2, 3])).
cq_clause((cq_t_recovery_conj :- findall(X, catch(throw(b), b, ( cq_p(X), X > 1 )), L), L == [2, 3])).
cq_clause((cq_rc(X) :- catch(throw(b), b, ( cq_p(X), ! )))).
cq_clause(cq_rc(8)).
cq_clause((cq_t_recovery_cut :- findall(X, cq_rc(X), L), L == [1, 8])).

% Which catch gets the ball. One thrown on a redo of the goal is the catch's;
% one thrown after the goal's exit is not, though the goal has answers left.
cq_clause((cq_t_ball_redo :- findall(X, catch(cq_mt(X), oops, X = z), L), L == [1, 2, z])).
cq_clause((cq_t_ball_redo_outer :- findall(X, catch(catch(cq_mt(X), nope, X = y), oops, X = z), L), L == [1, 2, z])).
cq_clause((cq_late(X) :- catch(cq_p(X), E, X = caught(E)), cq_check(X))).
cq_clause((cq_check(X) :- X > 1, throw(late(X)))).
cq_clause(cq_check(1)).
cq_clause((cq_t_ball_late :- catch(( cq_late(X), X > 1 ), E, true), E == late(2))).
cq_clause((cq_t_ball_late_same :- catch(( catch(cq_p(X), b, fail), X > 2, throw(b) ), b, true))).
cq_clause((cq_t_ball_late_det :- catch(( member(X, [1, 2, 3]), catch(true, _, fail), X > 1, throw(X) ), E, true), E == 2)).
cq_clause((cq_t_ball_recovery :- catch(catch(throw(a), a, throw(b)), b, true))).
cq_clause((cq_t_ball_undone :- catch(( cq_p(X), X > 1, throw(f(X)) ), f(Y), true), var(X), Y == 2)).
cq_clause((cq_t_ball_call :- catch(( call(( cq_p(X), X > 1 )), throw(got(X)) ), got(Y), true), Y == 2, var(X))).
cq_clause((cq_t_ball_ite :- findall(X, ( member(M, [1, 2]), catch(( M > 1 -> throw(k) ; cq_p(X) ), k, X = k) ), L), L == [1, 2, 3, k])).
cq_clause((cq_t_ball_answers :- findall(R, catch(call(( cq_p(X), X >= 2, throw(x(X)) )), x(Z), ( cq_p(W), R = Z-W )), L), L == [2-1, 2-2, 2-3])).
cq_clause((cq_t_ball_unknown :- catch(call(cq_nosuch, 1), error(existence_error(procedure, P), _), true), P == cq_nosuch/1)).
% The frame of a later call takes the place on the stack that the frame of the
% catch had. Its variables hold the number N itself (call/N passes it), so for
% some N they equal any number that the machine could know the catch by.
cq_clause((cq_busy(A, B, C, D, E) :- cq_p(X), X > 1, throw(b), cq_p(A), cq_p(B), cq_p(C), cq_p(D), cq_p(E))).
cq_clause((cq_taken(N) :- catch(cq_p(_), b, fail), call(cq_busy, N, N, N, N, N), cq_p(_))).
cq_clause((cq_t_ball_taken_frame :- forall(between(0, 40, N), catch(cq_taken(N), b, true)))).
cq_clause((cq_t_ball_taken_nested :- forall(between(0, 40, N), catch(( catch(cq_taken(N), c, fail), cq_p(_) ), b, true)))).
% A ball that nothing catches, and what only fails.
cq_clause((cq_t_out_throw :- cq_p(X), X > 1, throw(out(X)))).
cq_clause((cq_t_out_unmatched :- catch(( cq_p(X), X > 1, throw(a) ), b, true))).
cq_clause((cq_t_out_late :- catch(cq_p(X), a, true), X > 1, throw(a))).
cq_clause((cq_t_out_recovery :- catch(throw(a), a, throw(z)))).
cq_clause((cq_t_out_nested :- call(call(catch(throw(a), b, true))))).
cq_clause((cq_t_out_once :- once(( cq_p(X), X > 1, throw(a) )))).
cq_clause((cq_t_out_not :- G = ( cq_p(X), X > 1, throw(a) ), \+ G)).
cq_clause((cq_t_out_aggregate :- findall(X, cq_mt(X), _))).
cq_clause((cq_t_fail_goal :- catch(( cq_p(X), X > 5 ), _, true))).
cq_clause((cq_t_fail_recovery :- catch(throw(a), a, ( cq_p(X), X > 5 )))).
cq_clause((cq_t_fail_recovery_retry :- cq_p(X), catch(throw(a), a, fail), X > 0)).
cq_clause((cq_t_fail_call :- call(( cq_p(X), call(cq_q, X) )))).
cq_clause((cq_t_nested_fails :- findall(X, ( cq_p(X), ( catch(( findall(Y, ( cq_p(Y), Y > X ), L), L = [_, _] ), _, true) -> true ; X > 2 ) ), R), R == [1, 3])).
% An aggregate that the ball ends: the one around it keeps its answers.
cq_clause((cq_all(L) :- findall(Y, cq_mt(Y), L))).
cq_clause((cq_sum(S) :- aggregate_all(sum(Y), cq_mt(Y), S))).
cq_clause((cq_t_aggregate_ends :- findall(X-R, ( cq_p(X), catch(( cq_all(_), R = y ), oops, R = no) ), L), L == [1-no, 2-no, 3-no])).
cq_clause((cq_t_aggregate_sum_ends :- findall(X-R, ( cq_p(X), catch(( cq_sum(_), R = y ), oops, R = no) ), L), L == [1-no, 2-no, 3-no])).
cq_clause((cq_t_aggregate_once_ends :- findall(X-R, ( cq_p(X), catch(( once(cq_all(_)), R = y ), oops, R = no) ), L), L == [1-no, 2-no, 3-no])).
cq_clause((cq_t_findall_called :- G = findall(X, catch(cq_mt(X), oops, X = z), L), call(G), L == [1, 2, z])).

% Clauses that were added at run time.
cq_clause((cq_t_rule_call :- cq_new([( cq_d(1) :- true ), ( cq_d(X) :- cq_p(Y), X is Y * 10 )]),
           findall(X, call(cq_d, X), L), L == [1, 10, 20, 30])).
cq_clause((cq_t_rule_catch :- cq_new([( cq_d(X) :- catch(cq_p(X), _, true), X > 1 )]), findall(X, cq_d(X), L), L == [2, 3])).
cq_clause((cq_t_rule_ball :- cq_new([( cq_d(0) :- true ), ( cq_d(X) :- cq_mt(X) )]),
           findall(X, catch(cq_d(X), oops, X = z), L), L == [0, 1, 2, z])).
cq_clause((cq_new(Cs) :- retractall(cq_d(_)), cq_add(Cs))).
cq_clause(cq_add([])).
cq_clause((cq_add([C|Cs]) :- assertz(C), cq_add(Cs))).

% Long recursion through call/1 and catch/3 (each level used to take a nested
% run of the host program, which ran out of stack).
cq_clause(cq_loop(0)).
cq_clause((cq_loop(N) :- N > 0, N1 is N - 1, call(cq_loop(N1)))).
cq_clause(cq_loop_conj(0)).
cq_clause((cq_loop_conj(N) :- N > 0, N1 is N - 1, call(( true, cq_loop_conj(N1) )))).
cq_clause(cq_loop_catch(0)).
cq_clause((cq_loop_catch(N) :- N > 0, N1 is N - 1, catch(cq_loop_catch(N1), _, true))).
cq_clause((cq_loop_ball(0) :- throw(0))).
cq_clause((cq_loop_ball(N) :- N > 0, N1 is N - 1, catch(cq_loop_ball(N1), E, ( E1 is E + 1, throw(E1) )))).
cq_clause((cq_t_loop_call :- cq_loop(3000))).
cq_clause((cq_t_loop_conj :- cq_loop_conj(3000))).
cq_clause((cq_t_loop_catch :- cq_loop_catch(3000))).
cq_clause((cq_t_loop_ball :- catch(cq_loop_ball(1000), E, true), E == 1000)).

% The ball is a copy: none of its variables is one of the program's. See
% docs/reports/wam_rust_throw_copy.md.
cq_clause((cq_t_copy_other :- catch(throw(w(B)), w(A), true), A \== B)).
cq_clause((cq_t_copy_bind_catcher :- catch(throw(w(B)), w(A), true), A = 1, var(B))).
cq_clause((cq_t_copy_bind_program :- catch(throw(w(B)), w(A), true), B = 1, var(A))).
cq_clause((cq_t_copy_recovery :- catch(throw(w(B)), w(A), A = 1), var(B))).
cq_clause((cq_t_copy_variable :- catch(throw(f(_, B)), E, true), E = f(1, 2), var(B))).
cq_clause((cq_t_copy_shared :- catch(throw(w(B, C, B)), w(X, Y, Z), true), X == Z, X \== Y, B \== C)).
cq_clause((cq_t_copy_bound :- catch(( B = f(C), throw(w(B, C)) ), w(X, Y), true), var(B), X == f(Y), Y \== C)).
cq_clause((cq_t_copy_outer_bound :- B = 7, catch(throw(w(B)), w(A), true), A == 7)).
cq_clause((cq_t_copy_list :- catch(throw([A, B|T]), [X, Y|Z], true), X = 1, Y = 2, Z = [3], var(A), var(B), var(T))).
cq_clause((cq_t_copy_catcher_outer :- catch(throw(w(B, B)), w(C, D), true), D = 1, C == 1, var(B))).
% The catcher has the thrown variable itself: it stays another variable, but it
% is bound to what the ball has.
cq_clause((cq_t_copy_same_catcher :- catch(throw(w(B, 5)), w(A, B), true), B == 5, var(A))).
cq_clause((cq_t_copy_twice :- catch(catch(throw(w(B)), w(A), throw(v(A, B))), v(X, Y), true), X \== Y, X = 1, Y = 2, var(A), var(B))).
cq_clause((cq_t_copy_passed_on :- catch(catch(throw(w(B)), v(_), true), w(A), true), A = 1, var(B))).
% The inner catcher unifies with the first argument and not with the second:
% nothing of that is left.
cq_clause((cq_t_copy_partly :- catch(catch(throw(f(X, 1)), f(Y, 2), true), f(Z, 1), true), var(X), var(Y), Z = 3, var(X), var(Y))).
cq_clause((cq_t_copy_partly_bound :- catch(catch(throw(f(X, g(X), 1)), f(a, Y, 2), true), f(Z, g(W), 1), true), var(X), var(Y), Z == W, Z = 3, var(X))).
cq_clause((cq_t_copy_call :- G = throw(w(B)), catch(call(G), w(A), true), A = 1, var(B))).
cq_clause((cq_t_copy_call_catch :- G = catch(throw(w(B)), w(A), true), call(G), A = 1, var(B))).
cq_clause((cq_t_copy_findall :- findall(A-B, ( cq_p(_), catch(throw(w(B)), w(A), A = 1) ), L), L = [1-X|_], var(X))).
cq_clause((cq_t_copy_in_findall :- catch(findall(X, ( cq_p(X), throw(w(B, X)) ), _), w(A, N), true), N == 1, A = 1, var(B))).
cq_clause((cq_t_copy_answers :- findall(A, ( cq_p(X), catch(throw(w(B, X)), w(A, _), true), A = X, var(B) ), L), L == [1, 2, 3])).
cq_clause((cq_t_copy_unknown :- catch(call(cq_nosuch, _), E, true), E = error(_, context(A, B)), A \== B)).
% An unbound ball is an instantiation error, whatever the catcher.
cq_clause((cq_t_unbound_ball :- catch(throw(_), E, true), nonvar(E), E = error(F, _), F == instantiation_error)).
cq_clause((cq_t_unbound_ball_call :- G = throw(_), catch(catch(call(G), oops, true), error(F, _), true), F == instantiation_error)).
cq_clause((cq_t_out_unbound :- catch(throw(_), oops, true))).
% A variable made after the catch is not the one in the ball, though both may be
% the first new variable since the catch was entered.
cq_clause((cq_t_copy_new_later :- catch(( length(L, 2), throw(w(L)) ), w([A, B]), true), length(K, 2), A = 1, B = 2, K = [C, D], var(C), var(D), C \== D)).
cq_clause((cq_t_copy_new_later_call :- catch(( cq_copy(L), throw(w(L)) ), w(A), true), cq_copy(K), A = f(1, 2), K = f(C, D), var(C), var(D))).
cq_clause((cq_copy(C) :- copy_term(f(_, _), C))).
cq_clause((cq_t_copy_new_recovery :- catch(( length(L, 1), throw(w(L)) ), w([A]), ( length(K, 1), A = 1 )), K = [C], var(C))).

% What this target gives and SWI-Prolog (9.0.4 and 9.2.9) does not: the bindings of
% the goal are undone before the catcher is unified with the ball.
cq_clause((cq_t_undone_first :- catch(( B = 1, throw(b(2)) ), b(B), true), B == 2)).
cq_clause((cq_t_undone_first_call :- G = ( B = f(_), throw(b(B, g(C))) ), catch(call(G), b(C, B), true), B = g(D), C = f(E), var(D), var(E))).
cq_own(cq_t_undone_first).
cq_own(cq_t_undone_first_call).

% Every ball with every catcher, thrown and caught in several ways. An answer is
% the program's variables, those of the catcher and two new ones, with each
% different variable numbered; the answers are SWI-Prolog's.
cq_part(cq_ball(1, A, _, _, g(A))).
cq_part(cq_ball(2, A, _, _, f(A, A))).
cq_part(cq_ball(3, A, B, _, f(A, B))).
cq_part(cq_ball(4, A, _, N, f(N, A))).
cq_part(cq_ball(5, _, _, N, f(N, N))).
cq_part(cq_ball(6, A, B, _, f([A|B], g(A)))).
cq_part(cq_ball(7, A, B, N, f(g(B), [A, N, B]))).
cq_part(cq_ball(8, A, _, N, f([1, N|A], [N]))).
cq_part(cq_catcher(1, _, _, C, _, C)).
cq_part(cq_catcher(2, _, _, C, D, f(C, D))).
cq_part(cq_catcher(3, _, _, C, _, f(C, C))).
cq_part(cq_catcher(4, A, _, C, _, f(A, C))).
cq_part(cq_catcher(5, A, B, _, _, f(B, A))).
cq_part(cq_catcher(6, _, _, C, D, f([C|D], _))).
cq_part(cq_catcher(7, _, B, C, _, f(g(C), B))).
cq_part(cq_catcher(8, _, B, C, D, f([_, B|C], D))).
cq_part((cq_go(plain, I, A, B) :- cq_ball(I, A, B, _, X), throw(X))).
cq_part((cq_go(bound, I, A, B) :- B = h(_), cq_ball(I, A, B, _, X), throw(X))).
cq_part((cq_go(passed, I, A, B) :- catch(cq_go(plain, I, A, B), nope, true))).
cq_part((cq_go(again, I, A, B) :- catch(cq_go(plain, I, A, B), E, throw(E)))).
cq_part((cq_go(call, I, A, B) :- cq_ball(I, A, B, _, X), G = throw(X), call(G))).
cq_part((cq_go(made, I, _, B) :- length(L, 1), L = [A], cq_ball(I, A, B, _, X), throw(X))).
cq_part((cq_caught(How, I, J, R) :-
    cq_catcher(J, A, B, C, D, K),
    catch(catch(cq_go(How, I, A, B), K, true), _, C = out),
    length(New, 2),
    R = r(A, B, C, D, New),
    term_variables(R, Vs),
    cq_number(Vs, 1))).
cq_part(cq_number([], _)).
cq_part((cq_number([v(N)|Vs], N) :- N1 is N + 1, cq_number(Vs, N1))).
cq_clause(C) :- cq_part(C).
% One fact for each answer: a clause with all of them has too many registers for
% the cell machine.
cq_clause(cq_want(How, J, I, R)) :-
    cq_grid_query(How, J),
    cq_part(cq_ball(I, _, _, _, _)),
    cq_swi_caught(How, I, J, R).
cq_clause((cq_same(How, J, I, W) :- cq_caught(How, I, J, R), R == W)).
cq_clause((cq_differs(How, J) :- cq_want(How, J, I, W), \+ cq_same(How, J, I, W))).
cq_clause((Head :- \+ cq_differs(How, J), findall(I, cq_want(How, J, I, _), L), L == [1, 2, 3, 4, 5, 6, 7, 8])) :-
    cq_grid_query(How, J),
    atomic_list_concat([cq_t_copy_grid, How, J], '_', Head).
% `bound` has the program's second variable bound in the goal. SWI-Prolog unifies
% the catcher before it undoes that, this target after it: not with a catcher
% that holds this variable. See cq_own/1.
cq_grid_query(How, J) :-
    member(How, [plain, bound, passed, again, call, made]),
    cq_part(cq_catcher(J, _, B, _, _, K)),
    \+ ( How == bound, term_variables(K, Vs), member(V, Vs), V == B ).

%% cq_swi_caught(+How, +Ball, +Catcher, -Answer): the same clauses in SWI-Prolog.
cq_swi_caught(How, I, J, R) :-
    (   current_predicate(cq_grid_module:cq_caught/4)
    ->  true
    ;   forall(cq_part(C), assertz(cq_grid_module:C))
    ),
    once(cq_grid_module:cq_caught(How, I, J, R)).

% Filled by the queries, so not compiled.
cq_dynamic(cq_d/1).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

cq_preds(Ps) :-
    findall(user:N/A, ( cq_clause(C), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps1),
    exclude([user:P]>>cq_dynamic(P), Ps1, Ps).

cq_queries(Qs) :-
    cq_preds(Ps),
    findall(N, ( member(user:N/0, Ps), sub_atom(N, 0, _, _, cq_t_) ), Qs).

cq_install :-
    cq_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    forall(cq_dynamic(N/A), ( dynamic(user:N/A), functor(H, N, A), retractall(user:H) )),
    forall(cq_clause(C), assertz(user:C)).

cq_machine(value, []).
cq_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

cq_dir('output/test_wam_rust_call_catch_answers').

cq_main("use std::env;
use uw_cq::state::WamState;
use uw_cq::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch. The test runs one query
// to a process, as a panic ends the process.
fn main() {
    let cells = uw_cq::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&format!(\"{}/0\", key)).expect(\"unknown query\");
        let ok = vm.run();
        // Success, a failure and a ball in flight (by its name) are three
        // different ends.
        let ball = vm.thrown_ball.as_ref().map(|b| match b {
            uw_cq::value::Value::Str(f, _) => f.split('/').next().unwrap_or(\"\").to_string(),
            b => b.to_string(),
        });
        assert!(vm.step_count < vm.step_limit, \"step limit\");
        println!(\"{}={}\", key, match (ok, ball) {
            (true, None) => \"true\".to_string(),
            (false, None) => \"fail\".to_string(),
            (ok, Some(b)) => format!(\"{}ball {}\", if ok { \"true and \" } else { \"\" }, b),
        });
    }
}
").

cq_build :-
    cq_dir(Dir),
    cq_clean,
    cq_preds(Ps),
    once(write_wam_rust_project(Ps, [module_name(uw_cq), no_kernels(true)], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    cq_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    cq_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Status, Err))
    ).

cq_clean :-
    cq_dir(Dir),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

cq_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    (   Exe == cargo
    ->  Prog = path(cargo)
    ;   atomic_list_concat([Dir, Exe], /, Rel),
        absolute_file_name(Rel, Prog)
    ),
    tmp_file(cq_err, ErrFile),
    setup_call_cleanup(
        open(ErrFile, write, ES),
        ( process_create(Prog, Args,
                         [cwd(Dir), environment(Env), stdout(pipe(OS)),
                          stderr(stream(ES)), process(Pid)]),
          call_cleanup(read_string(OS, _, Out), close(OS)),
          process_wait(Pid, Status) ),
        close(ES)),
    read_file_to_string(ErrFile, Err, []),
    delete_file(ErrFile).

%% cq_answer(+Machine, +Query, -Answer)
cq_answer(Machine, Q, Answer) :-
    cq_machine(Machine, Env),
    cq_dir(Dir),
    cq_process('target/debug/bench', [Q], Dir, Env, Out, Err, Status),
    split_string(Out, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Status == exit(0), Lines = [Engine, Line]
    ->  Answer = Line
    ;   string_concat(Out, Err, Answer)
    ).

%% cq_swi(+Query, -End)
%  How the query ends in SWI-Prolog, as the driver writes it.
cq_swi(Q, End) :-
    (   catch(user:Q, Ball, true)
    ->  (   var(Ball)
        ->  End = true
        ;   functor(Ball, Name, _),
            format(string(End), "ball ~w", [Name])
        )
    ;   End = fail
    ).

test_wam_rust_call_catch_answers :-
    run_tests(wam_rust_call_catch_answers).

% A build that fails is reported here and fails every test: an error of the setup
% itself would leave the exit status of run_tests at 0.
:- begin_tests(wam_rust_call_catch_answers,
               [ condition(cargo_available),
                 setup(( cq_install, catch(cq_build, E, print_message(error, E)) )),
                 cleanup(cq_clean) ]).

test(answers_as_swi, [forall(( cq_machine(Machine, _), cq_queries(Qs), member(Q, Qs) )),
                      true(Got == Expected)]) :-
    ( cq_own(Q) -> Swi = true ; cq_swi(Q, Swi) ),
    format(string(Expected), "~w=~w", [Q, Swi]),
    cq_answer(Machine, Q, Got).

:- end_tests(wam_rust_call_catch_answers).

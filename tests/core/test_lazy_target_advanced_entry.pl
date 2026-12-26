:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Fresh-process pins: advanced public entry points ensure their target
% without an eager import of target modules.
%
% Run from repo root:
%   swipl -q -g "consult('tests/core/test_lazy_target_advanced_entry'),
%                (test_lazy_target_advanced_entry -> halt(0) ; halt(1))" -t "halt(1)"

:- module(test_lazy_target_advanced_entry, [test_lazy_target_advanced_entry/0]).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil)).

test_lazy_target_advanced_entry :-
    run_tests([lazy_target_advanced_entry]).

run_fresh(Label, GoalPred) :-
    format(atom(G),
           'consult(\'tests/core/lazy_target_advanced_goals\'), lazy_target_advanced_goals:~w',
           [GoalPred]),
    process_create(path(swipl),
        ['-q', '-g', G, '-t', 'halt(1)'],
        [process(PID), stdout(pipe(Out)), stderr(pipe(Err))]),
    read_stream_to_codes(Out, OutCodes),
    read_stream_to_codes(Err, ErrCodes),
    close(Out),
    close(Err),
    process_wait(PID, Status),
    (   Status == exit(0)
    ->  true
    ;   atom_codes(OA, OutCodes),
        atom_codes(EA, ErrCodes),
        format(user_error, 'FRESH FAIL ~w status=~w~nstdout=~w~nstderr=~w~n',
               [Label, Status, OA, EA]),
        fail
    ).

:- begin_tests(lazy_target_advanced_entry).

test(fresh_compile_advanced_recursive_go) :-
    run_fresh(compile_advanced_recursive_go, goal_advanced_recursive_go).

test(fresh_compile_predicate_group_go) :-
    run_fresh(compile_predicate_group_go, goal_predicate_group_go).

test(fresh_compile_linear_recursion_python) :-
    run_fresh(compile_linear_recursion_python, goal_linear_python).

test(fresh_compile_tail_recursion_lua) :-
    run_fresh(compile_tail_recursion_lua, goal_tail_lua).

test(fresh_compile_tree_recursion_java) :-
    run_fresh(compile_tree_recursion_java, goal_tree_java).

test(fresh_compile_mutual_recursion_r) :-
    run_fresh(compile_mutual_recursion_r, goal_mutual_r).

test(fresh_compile_multicall_linear_rust) :-
    run_fresh(compile_multicall_linear_rust, goal_multicall_rust).

test(fresh_compile_direct_multi_call_go) :-
    run_fresh(compile_direct_multi_call_go, goal_direct_go).

:- end_tests(lazy_target_advanced_entry).

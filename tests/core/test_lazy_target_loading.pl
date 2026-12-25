:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Regression tests for lazy target module loading (Dot review round 1).
%
% Run from repo root:
%   swipl -q -g "consult('tests/core/test_lazy_target_loading'),
%                (test_lazy_target_loading -> halt(0) ; halt(1))" -t "halt(1)"

:- module(test_lazy_target_loading, [test_lazy_target_loading/0]).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('lazy_target_fixtures').

test_lazy_target_loading :-
    run_tests([lazy_target_loading]).

setup_person_fact :-
    retractall(user:person(_)),
    assertz(user:person(alice)).

cleanup_person_fact :-
    retractall(user:person(_)).

catch_error(Goal, Error) :-
    catch(Goal, Error, true),
    nonvar(Error).

:- begin_tests(lazy_target_loading).

% (a) compiler_driver + bash must not load other targets from disk.
test(bash_does_not_load_other_targets, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    \+ module_loaded_from_file(go_target),
    \+ module_loaded_from_file(rust_target),
    \+ module_loaded_from_file(python_target),
    \+ module_loaded_from_file(awk_target),
    \+ module_loaded_from_file(csharp_target),
    \+ module_loaded_from_file(wat_target),
    \+ module_loaded_from_file(llvm_target),
    once(recursive_compiler:compile_recursive(person/1, [target(bash)], BashCode)),
    code_matches_expected(bash, BashCode),
    \+ module_loaded_from_file(go_target),
    \+ target_registry:verified_target_module(go_target).

% (b) go / csharp / wat on demand with meaningful output.
test(go_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(go)], GoCode)),
    target_registry:verified_target_module(go_target),
    code_matches_expected(go, GoCode).

test(csharp_chain_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(csharp)], CsCode)),
    target_registry:verified_target_module(csharp_target),
    target_registry:verified_target_module(csharp_native_target),
    code_matches_expected(csharp, CsCode).

test(wat_chain_loads_llvm, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(wat)], WatCode)),
    target_registry:verified_target_module(wat_target),
    target_registry:verified_target_module(llvm_target),
    code_matches_expected(wat, WatCode).

% (c) ONE process: omitted go + omitted llvm via temp tree; bash still works.
test(one_process_omitted_go_and_llvm_then_bash, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    with_omitted_targets(['go_target.pl', 'llvm_target.pl'],
        (   catch_error(
                recursive_compiler:compile_recursive(person/1, [target(go)], _),
                EGo),
            EGo = error(target_unavailable(go), _),
            catch_error(
                recursive_compiler:compile_recursive(person/1, [target(wat)], _),
                EWat),
            EWat = error(target_unavailable(wat), _),
            once(recursive_compiler:compile_recursive(person/1, [target(bash)], BashCode)),
            code_matches_expected(bash, BashCode),
            \+ target_registry:verified_target_module(go_target),
            \+ target_registry:verified_target_module(wat_target),
            \+ target_registry:verified_target_module(llvm_target)
        )).

% Broken target → target_load_failed in a fresh process (no prior go load);
% retry with a good tree in a second fresh process succeeds.
test(broken_target_then_retry, []) :-
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_broken_go',
         '-t', 'halt(1)'],
        [process(P1), stdout(null), stderr(pipe(E1))]),
    process_wait(P1, S1),
    close(E1),
    assertion(S1 == exit(0)),
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_retry_go',
         '-t', 'halt(1)'],
        [process(P2), stdout(null), stderr(pipe(E2))]),
    process_wait(P2, S2),
    close(E2),
    assertion(S2 == exit(0)).

% Extension contract: unregistered target with registered hooks still works.
test(extension_hooks_without_registry, []) :-
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_extension_hooks',
         '-t', 'halt(1)'],
        [process(PID), stdout(null), stderr(pipe(Err))]),
    process_wait(PID, Status),
    close(Err),
    assertion(Status == exit(0)).

% load_all_compiler_targets makes hooks callable (not just modules present).
test(load_all_compiler_targets_hooks_callable, []) :-
    use_module('src/unifyweaver/core/target_registry'),
    target_registry:load_all_compiler_targets,
    assertion(target_registry:verified_target_module(go_target)),
    assertion(target_registry:verified_target_module(awk_target)),
    % Require at least one render or advanced hook clause per target.
    assertion((
        clause(clause_body_analysis:render_guard_condition(go, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(go, _, _, _, _, _), _)
    ;   clause(linear_recursion:compile_linear_pattern(go, _, _, _, _, _, _, _), _)
    ;   clause(tail_recursion:compile_tail_pattern(go, _, _, _, _, _, _, _, _), _)
    )),
    assertion((
        clause(clause_body_analysis:render_guard_condition(awk, _, _, _), _)
    ;   clause(clause_body_analysis:render_output_goal(awk, _, _, _, _, _), _)
    )).

% Hook precedence: different first-load orders keep target-specific hooks.
test(hook_precedence_load_orders, []) :-
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_hooks_order_go_awk',
         '-t', 'halt(1)'],
        [process(P1), stdout(null), stderr(pipe(E1))]),
    process_wait(P1, S1),
    close(E1),
    assertion(S1 == exit(0)),
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_hooks_order_awk_go',
         '-t', 'halt(1)'],
        [process(P2), stdout(null), stderr(pipe(E2))]),
    process_wait(P2, S2),
    close(E2),
    assertion(S2 == exit(0)).

% csharp_query is not advertised for compile_to_target/4.
test(csharp_query_not_compile_to_target, []) :-
    use_module('src/unifyweaver/core/target_registry'),
    \+ target_registry:target_module(csharp_query, _).

% Full-install with compatibility helper (fresh process).
test(full_install_load_order_compat_helper, []) :-
    process_create(path(swipl),
        ['-q', '-g',
         'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:goal_compat_helper',
         '-t', 'halt(1)'],
        [process(PID), stdout(null), stderr(pipe(Err))]),
    read_stream_to_codes(Err, Codes),
    close(Err),
    process_wait(PID, Status),
    (   Status == exit(0)
    ->  true
    ;   atom_codes(A, Codes),
        format(user_error, 'compat helper process failed: ~w~n~w~n', [Status, A]),
        fail
    ).

:- end_tests(lazy_target_loading).

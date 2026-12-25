:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Regression tests for lazy target module loading (Dot review rounds 1–2).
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

run_fresh(Label, GoalPred) :-
    format(atom(G),
           'consult(\'tests/core/lazy_target_subprocess_goals\'), lazy_target_subprocess_goals:~w',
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

:- begin_tests(lazy_target_loading).

% compiler_driver + bash must not load other targets; output matches main baseline.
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
    code_matches_baseline(bash, BashCode),
    \+ module_loaded_from_file(go_target),
    \+ target_registry:verified_target_module(go_target).

% On-demand loads with pinned baselines from main @ 646fef85.
test(go_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(go)], GoCode)),
    target_registry:verified_target_module(go_target),
    code_matches_baseline(go, GoCode).

test(csharp_chain_loads_on_demand, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(csharp)], CsCode)),
    target_registry:verified_target_module(csharp_target),
    target_registry:verified_target_module(csharp_native_target),
    code_matches_baseline(csharp, CsCode).

test(wat_chain_loads_llvm, [
    setup(setup_person_fact),
    cleanup(cleanup_person_fact)
]) :-
    use_module('src/unifyweaver/core/compiler_driver'),
    once(recursive_compiler:compile_recursive(person/1, [target(wat)], WatCode)),
    target_registry:verified_target_module(wat_target),
    target_registry:verified_target_module(llvm_target),
    code_matches_baseline(wat, WatCode).

% Fresh process, staged layout: omit go+llvm → unavailable; bash baseline ok.
test(one_process_omitted_go_and_llvm_then_bash, []) :-
    run_fresh(omitted_go_llvm_bash, goal_omitted_go_llvm_bash).

% Same-process double reject: syntax error (exports present).
test(broken_go_syntax_twice_same_process, []) :-
    run_fresh(broken_syntax_twice, goal_broken_go_syntax_twice).

% Same-process double reject: :- fail. directive (warning path on SWI 9.0.4).
test(broken_go_fail_directive_twice_same_process, []) :-
    run_fresh(broken_fail_twice, goal_broken_go_fail_directive_twice).

% Fresh intact process retry after a prior broken-tree process.
test(broken_target_then_retry_fresh, []) :-
    run_fresh(retry_go_fresh, goal_retry_go_fresh).

% Missing HELPER of a peer dependency (typr→r's type_declarations); no poison.
test(missing_peer_helper_typr, []) :-
    run_fresh(missing_peer_helper, goal_missing_peer_helper_typr).

% Shared helper fails via lua → python process_poisoned; bash still works.
test(shared_helper_poison_then_bash, []) :-
    run_fresh(shared_helper_poison, goal_shared_helper_poison_then_bash).

% Missing-file omission does not poison; another target still loads.
test(omit_does_not_poison, []) :-
    run_fresh(omit_no_poison, goal_omit_does_not_poison).

% Silent use_module failure (no diagnostic) rejected + poisons process.
test(silent_use_module_fail, []) :-
    run_fresh(silent_use_module, goal_silent_use_module_fail).

% Undeclared helper missing during load → missing_dependency + poison; bash ok.
test(undeclared_helper_missing_at_load, []) :-
    run_fresh(undeclared_helper_load, goal_undeclared_helper_missing_at_load).

% Extension: compile_expression through specific custom hook; registered
% targets still require verified load.
test(extension_hooks_compile_expression, []) :-
    run_fresh(extension_compile, goal_extension_compile_expression).

% load_all then actually invoke hooks; check distinctive go vs awk output.
test(load_all_compiler_targets_invoke_hooks, []) :-
    run_fresh(load_all_hooks, goal_load_all_invoke_hooks).

% Hook precedence across first-load orders (selected output, not clause/2).
test(hook_precedence_load_orders, []) :-
    run_fresh(hooks_go_awk, goal_hooks_order_go_awk),
    run_fresh(hooks_awk_go, goal_hooks_order_awk_go).

% Normalized baselines in both first-load orders.
test(baselines_both_load_orders, []) :-
    run_fresh(baseline_bash_go, goal_baseline_order_bash_go),
    run_fresh(baseline_go_bash, goal_baseline_order_go_bash).

% csharp_query is not advertised for compile_to_target/4.
test(csharp_query_not_compile_to_target, []) :-
    use_module('src/unifyweaver/core/target_registry'),
    \+ target_registry:target_module(csharp_query, _).

% Compatibility helper + hook exercise + baselines.
test(full_install_load_order_compat_helper, []) :-
    run_fresh(compat_helper, goal_compat_helper_hooks).

:- end_tests(lazy_target_loading).

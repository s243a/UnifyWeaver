:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Registry dispatch for the wam_circuit target in a fresh process: this
% file loads ONLY the target registry (not wam_circuit_target, not
% r_target), so it checks that compile_to_target/4 can load target modules
% by itself, including two targets that export the same predicate.
% Keep it a separate file so CI runs it in its own swipl process.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_registry_dispatch.pl

:- use_module('../src/unifyweaver/core/target_registry').
:- use_module(library(plunit)).

:- dynamic user:wcrd_color/1.
user:wcrd_color(red).

:- begin_tests(wam_circuit_registry_dispatch).

test(target_module_not_loaded_beforehand) :-
    \+ module_property(wam_circuit_target, file(_)).

%% Two targets that both export compile_predicate/3 (r and wam_circuit),
%% dispatched in the same process: the registry must load each without
%% importing anything, so neither load reports an error.
test(two_targets_with_same_exports_in_one_process) :-
    \+ module_property(r_target, file(_)),
    with_load_errors_captured(
        ( compile_to_target(r, wcrd_color/1, [], RCode),
          compile_to_target(wam_circuit, wcrd_color/1, [], C),
          compile_to_target(r, wcrd_color/1, [], _)
        ),
        Errors),
    Errors == [],
    nonvar(RCode),
    C.pred == wcrd_color/1,
    module_property(r_target, file(_)),
    module_property(wam_circuit_target, file(_)),
    \+ predicate_property(target_registry:compile_predicate(_, _, _),
                          imported_from(_)).

test(dispatch_loads_and_compiles) :-
    compile_to_target(wam_circuit, wcrd_color/1, [], C),
    module_property(wam_circuit_target, file(_)),
    C.pred == wcrd_color/1,
    % Resolve the module at run time, so this file never names it at
    % compile time (which would create an empty module of that name).
    Module = wam_circuit_target,
    call(Module:wam_circuit_run(C, [X], Status, [A])),
    Status == ok, var(X), A == red.

:- end_tests(wam_circuit_registry_dispatch).

%% with_load_errors_captured(:Goal, -Errors)
%  Run Goal, collecting error messages printed while it runs (an import
%  collision is printed as an error message, not raised).
:- dynamic captured_error/1.
:- multifile user:message_hook/3.
user:message_hook(Term, error, _) :-
    nb_current(wcrd_capturing, true),
    assertz(captured_error(Term)),
    fail.

with_load_errors_captured(Goal, Errors) :-
    retractall(captured_error(_)),
    setup_call_cleanup(
        nb_setval(wcrd_capturing, true),
        once(Goal),
        nb_setval(wcrd_capturing, false)),
    findall(E, captured_error(E), Errors).

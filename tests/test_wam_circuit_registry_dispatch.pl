:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Registry dispatch for the wam_circuit target in a fresh process: this
% file loads ONLY the target registry (not wam_circuit_target), so it
% checks that compile_to_target/4 can load the target module by itself.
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

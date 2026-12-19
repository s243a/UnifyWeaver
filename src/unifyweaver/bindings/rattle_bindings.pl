:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% rattle_bindings.pl - Rattle-specific bindings (Stage 1: one binding)

:- module(rattle_bindings, [init_rattle_bindings/0]).

:- use_module('../core/binding_registry').

%% init_rattle_bindings: declare the Rattle bindings (idempotent)
init_rattle_bindings :-
    % length/2: slice/Vec length as i64 (len() returns usize)
    declare_binding(rattle, length/2, '.len() as i64',
        [collection], [int],
        [pure, deterministic, total, pattern(method_call)]).

:- initialization(init_rattle_bindings, now).

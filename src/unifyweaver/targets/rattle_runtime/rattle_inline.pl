:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% rattle_inline.pl - in-memory component: wraps an inline Rattle expression
% in a function. No Cargo, no crates, no files.

:- module(rattle_inline, [
    type_info/1,
    validate_config/1,
    init_component/2,
    invoke_component/4,
    compile_component/4
]).

:- use_module('../../core/component_registry', [register_component_type/4]).

type_info(info(
    name('Rattle Inline Component'),
    version('1.0.0'),
    description('Wraps an inline i64 expression of `input` as a Rattle function')
)).

validate_config(Config) :-
    (   member(code(Code), Config), string(Code)
    ->  true
    ;   throw(error(missing_or_invalid_code_option))
    ).

init_component(_Name, _Config).

invoke_component(_Name, _Config, _Input, _Output) :-
    throw(error(runtime_invocation_not_supported(rattle_inline))).

compile_component(Name, Config, _Options, Code) :-
    member(code(Body), Config),
    atom_string(Name, NameStr),
    format(string(Code),
"// Inline component: ~w\npub fn component_~w(input: i64) -> i64 {\n    ~w\n}\n",
        [NameStr, NameStr, Body]).

:- initialization((
    register_component_type(source, rattle_inline, rattle_inline, [
        description("Inline Rattle expression")
    ])
), now).

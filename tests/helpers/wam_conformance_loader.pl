:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2027 John William Creighton (@s243a)
% Explicit conformance-harness compiler loading. All remains the default;
% selected is an offline/opt-in pilot, not a workflow/selector change.
:- module(wam_conformance_loader,
          [ ct_parse_targets/2, ct_compiler_selection/2, ct_compiler_load_mode/1,
            ct_load_compilers/2, ct_load_target_compiler/1,
            ct_load_all_compilers/0, ct_compiler_load_seconds/2 ]).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(pairs)). % cpp load directive must see pairs_keys/2 in user

:- dynamic loader_directory/1, ct_compiler_load_seconds/2.
:- thread_local loading_compiler/0, compiler_load_error/1.
:- multifile user:message_hook/3.

% Observe, but never suppress, all errors during use_module, including errors
% in imported source/directives that SWI prints without failing use_module/2.
user:message_hook(Term, Level, _) :-
    wam_conformance_loader:loading_compiler,
    wam_conformance_loader:load_failure_message(Level, Term),
    assertz(wam_conformance_loader:compiler_load_error(Term)),
    fail.

load_failure_message(error, _).
load_failure_message(warning, goal_failed(directive, _)).
load_failure_message(warning, initialization_failure(_, _)).

:- prolog_load_context(directory, Dir), assertz(loader_directory(Dir)).

% Keep historical family order; modes sharing one compiler never reload it.
compiler(scala, wam_scala_target, write_wam_scala_project/3).
compiler(elixir, wam_elixir_target, write_wam_elixir_project/3).
compiler(wat, wam_wat_target, write_wam_wat_project/3).
compiler(haskell, wam_haskell_target, write_wam_haskell_project/3).
compiler(python, wam_python_target, write_wam_python_project/3).
compiler(javascript, wam_javascript_target, write_wam_javascript_project/3).
compiler(go, wam_go_target, write_wam_go_project/3).
compiler(rust, wam_rust_target, write_wam_rust_project/3).
compiler(c, wam_c_target, write_wam_c_project/3).
compiler(cpp, wam_cpp_target, write_wam_cpp_project/3).
compiler(kotlin, wam_kotlin_target, write_wam_kotlin_project/3).
compiler(fsharp, wam_fsharp_target, write_wam_fsharp_project/3).
compiler(r, wam_r_target, write_wam_r_project/3).

family(kotlin_functions, kotlin) :- !.
family(fsharp_functions, fsharp) :- !.
family(r_functions, r) :- !.
family(Target, Target) :- compiler(Target, _, _).

checked_family(Target, Family) :-
    must_be(atom, Target),
    ( family(Target, Family) -> true
    ; throw(error(domain_error(conformance_target, Target), _)) ).

ct_compiler_selection(Defaults, Targets) :-
    ( getenv('CONFORMANCE_TARGETS', Spec), Spec \== ''
    -> ct_parse_targets(Spec, Targets)
    ; Targets = Defaults ),
    must_be(list, Targets), maplist(checked_family, Targets, _).

% One tokenizer for both compiler loading and runtime selection. The caller
% distinguishes an unset/empty environment value (historical defaults) from
% an explicit list; whitespace-only values and empty list entries are errors.
% Target membership is checked by each caller, not cached here: the harness's
% in-process missing-toolchain probe is deliberately not a compiler family.
ct_parse_targets(Spec, Targets) :-
    split_string(Spec, ",", " \t\n\r", Parts),
    maplist(atom_string, Targets, Parts),
    ( Targets \== [], \+ memberchk('', Targets) -> true
    ; throw(error(domain_error(conformance_target, Spec), _)) ).

ct_compiler_load_mode(Mode) :-
    ( getenv('CONFORMANCE_LOAD_MODE', Value), Value \== '' -> Mode = Value ; Mode = all ),
    ( memberchk(Mode, [all, selected]) -> true
    ; throw(error(domain_error(conformance_load_mode, Mode), _)) ).

ct_load_compilers(Mode, Targets) :-
    ( memberchk(Mode, [all, selected]) -> true
    ; throw(error(domain_error(conformance_load_mode, Mode), _)) ),
    must_be(list, Targets), maplist(checked_family, Targets, Families),
    forall((compiler(Family, _, _), (Mode == all ; memberchk(Family, Families))),
           ct_load_target_compiler(Family)).

ct_load_all_compilers :- ct_load_compilers(all, []).

ct_load_target_compiler(Target) :-
    checked_family(Target, Family),
    ( ct_compiler_load_seconds(Family, _) -> true ; load_family(Family) ).

load_family(Family) :-
    compiler(Family, Module, Writer),
    loader_directory(Dir),
    format(atom(Rel), '../../src/unifyweaver/targets/~w.pl', [Module]),
    absolute_file_name(Rel, Path, [relative_to(Dir), access(read)]),
    absolute_file_name('../../src/unifyweaver/targets/wam_target.pl', Common, [relative_to(Dir), access(read)]),
    get_time(Start),
    setup_call_cleanup(
        (retractall(compiler_load_error(_)), asserta(loading_compiler)),
        ( user:use_module(library(pairs)),
          user:use_module(Common),
          ( user:use_module(Path, [Writer]) -> true
          ; throw(error(conformance_compiler_load_failed(Family), _)) ),
          ( compiler_load_error(First) -> throw(error(conformance_compiler_load_error(Family, First), _)) ; true ),
          Writer = Name/Arity, functor(Head, Name, Arity),
          ( predicate_property(user:Head, imported_from(Module)),
            predicate_property(Module:Head, exported),
            predicate_property(Module:Head, defined) -> true
          ; throw(error(conformance_compiler_missing_writer(Family, Writer), _)) ) ),
        retractall(loading_compiler)),
    get_time(End), Seconds is End - Start,
    assertz(ct_compiler_load_seconds(Family, Seconds)),
    format(user_error, '[conformance-load] ~w ~6f seconds~n', [Family, Seconds]).

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_fsharp_frameless_ite_level.pl
%
% Pin for the WAM_FLEET_GAPS gap-A2 hazard in its *frameless-Y-write* form on
% wam_fsharp: the level of an if-then-else is never in a register.
%
% Background
% ----------
% Under `ite_use_y_level(true)`, `compile_if_then_else/7` in the shared emitter
% names a permanent Y for the level that `cut Yn` goes back to. A runtime that
% stores it there, in the topmost environment, writes the CALLER's variable when
% the clause has no environment -- 15 differential divergences on wam_rust
% (ledger D50); reproduced and fixed on wam_python / wam_haskell. The shared
% emitter gives such clauses an environment now, but a runtime should not depend
% on it.
%
% The F# runtime is frame-based too: `putReg` sends every `n >= 201` into the
% head of `s.WsStack`. So `GetLevel` keeps the level on the if-then-else's own
% choice point (`CpLevels`), and `CutLevel` looks it up there. Yn is only its
% name. What the two do when they run is in Smoke.fs
% (`scenario_if_then_else_levels`) and in test_wam_fsharp_redo_answers.pl.
%
% No dotnet needed: every check is emission-level.
%
%   swipl -q -g run_tests -t halt tests/test_wam_fsharp_frameless_ite_level.pl

:- module(test_wam_fsharp_frameless_ite_level,
          [test_wam_fsharp_frameless_ite_level/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module('../src/unifyweaver/targets/wam_fsharp_target',
              [write_wam_fsharp_project/3, compile_wam_runtime_to_fsharp/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- dynamic user:fsf_lt/2, user:fsf_sat/2, user:fsf_pick_a/4,
           user:fsf_pick_b/4, user:fsf_ite/2, user:fsf_cut/2.

% The D50 reproduction shape: a multi-clause callee with a level, called from a
% parent that has an environment with live Ys.
user:fsf_lt(A, B) :- A < B.
user:fsf_sat(_V, any).
user:fsf_sat(V, gte(G)) :- \+ user:fsf_lt(V, G).
user:fsf_pick_a(Ver, C, Tag, Out) :- user:fsf_sat(Ver, C), Out = Tag.
user:fsf_pick_b(Ver, C, Tag, Out) :- user:fsf_sat(Ver, C), Tag = Out.

% An explicit `->/2` as well, and a cut in a condition, which has a level of its
% own.
user:fsf_ite(X, Y) :- ( X > 0 -> Y = pos ; Y = nonpos ).
user:fsf_cut(X, Y) :- ( ( X > 0 ; X < -5, ! ) -> Y = out ; Y = in ).

probe_preds([user:fsf_lt/2, user:fsf_sat/2, user:fsf_pick_a/4,
             user:fsf_pick_b/4, user:fsf_ite/2, user:fsf_cut/2]).

test_wam_fsharp_frameless_ite_level :-
    run_tests(wam_fsharp_frameless_ite_level).

:- begin_tests(wam_fsharp_frameless_ite_level).

% 1. The option set of the F# target asks for levels.
test(option_set_has_levels) :-
    wam_fsharp_target:fsharp_wam_options(Options),
    forall(member(PI-N, [user:fsf_sat/2-1, user:fsf_ite/2-1, user:fsf_cut/2-2]),
           ( compile_predicate_to_wam_text(PI, Options, Text),
             occurrences(Text, "get_level Y", Found),
             assertion(Found == N) )).

% 2. Each one arrives in the generated project, and nothing is left of cut_ite.
test(generated_project_uses_levels) :-
    probe_preds(Preds),
    Dir = 'output/test_wam_fsharp_frameless_ite_level',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    once(write_wam_fsharp_project(Preds, [module_name(fsfprobe)], Dir)),
    atomic_list_concat([Dir, '/Predicates.fs'], PredPath),
    read_file_to_string(PredPath, Src, []),
    occurrences(Src, "GetLevel ", Levels),
    occurrences(Src, "CutLevel ", Cuts),
    assertion(Levels-Cuts == 4-4),
    assertion(\+ sub_string(Src, _, _, _, "CutIte")),
    assertion(\+ sub_string(Src, _, _, _, "UNKNOWN")).

% 3. The runtime's two cases use no register.
test(levels_use_no_register) :-
    once(compile_wam_runtime_to_fsharp([], [], Code)),
    forall(member(Case, ["    | GetLevel reg ->", "    | CutLevel reg ->"]),
           ( step_case(Code, Case, Body),
             assertion(sub_string(Body, _, _, _, "CpLevels")),
             forall(member(Access, ["putReg", "getReg", "WsRegs", "EfYRegs"]),
                    assertion(\+ sub_string(Body, _, _, _, Access))) )).

:- end_tests(wam_fsharp_frameless_ite_level).

% --- helpers ---------------------------------------------------------------

occurrences(Text, Sub, N) :-
    findall(x, sub_string(Text, _, _, _, Sub), Xs),
    length(Xs, N).

%% step_case(+Code, +Case, -Body)
%  The text of one case of `step`, up to the next one.
step_case(Code, Case, Body) :-
    once(sub_string(Code, _, _, After, Case)),
    sub_string(Code, _, After, 0, Rest),
    once(sub_string(Rest, Length, _, _, "\n    | ")),
    sub_string(Rest, 0, Length, _, Body).

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% test_wam_w3_join_cut_regression.pl
%
% Diagnostic regression harness for the two shared WAM compiler bugs
% found during Rattle W3 (#4593):
%   Bug 1 — branch-local variable initialization lost at a join
%   Bug 2 — nested cut inside an if-then-else condition wrongly
%           scoped as a clause cut
%
% Fixtures live in wam_conformance_fixtures.pl (programs w3_join_bind,
% w3_cut_bind, w3_cut_enum). This file:
%   1. Pins the SWI-Prolog oracle (ordered answers / bindings)
%   2. Dumps shared-compiler WAM for default vs ite_use_y_level(true)
%      (read-only; does NOT flip the shared default)
%   3. Runs the cross-target conformance adapters for those programs
%      on every backend whose toolchain is present
%
% Invocation (from repo root):
%   swipl -q -f init.pl -s tests/test_wam_w3_join_cut_regression.pl \
%         -g "run_w3_join_cut_matrix, halt."
%
% Optional env:
%   CONFORMANCE_TARGETS=javascript,rust   (default: every available)
%   W3_MATRIX_OUT=path.md                 (default: stdout only)
%
% Boundaries: does not modify wam_target.pl, does not flip
% ite_use_y_level defaults, does not add ct_xfail entries.

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module('wam_conformance_fixtures').
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

% Pull the conformance driver helpers (adapters, run_program, toolchain).
:- ensure_loaded('test_wam_cross_target_conformance.pl').

:- dynamic w3_matrix_row/1.

w3_programs([w3_join_bind, w3_cut_bind, w3_cut_enum]).

%% ------------------------------------------------------------------
%% SWI oracle (ordered answers / bindings)
%% ------------------------------------------------------------------

swi_oracle_case(bug1_else,
    'p(0,Y) -> [f(1)]',
    [f(1)]) :-
    findall(Y, (X = 0, (X > 1 -> true ; Z = 1), Y = f(Z)), L),
    L = [f(1)].
swi_oracle_case(bug1_then,
    'then-init p_then(2,Y) -> [f(2,2)]',
    [f(2, 2)]) :-
    findall(Y, (X = 2, (X > 1 -> Z = X ; true), Y = f(Z, Z)), L),
    L = [f(2, 2)].
swi_oracle_case(bug1_disj,
    '(fail ; Z=1), Y=f(Z) -> [f(1)]',
    [f(1)]) :-
    findall(Y, ((fail ; Z = 1), Y = f(Z)), L),
    L = [f(1)].
swi_oracle_case(bug1_neg_join,
    '\\+(X=99), else-init -> [f(1)]',
    [f(1)]) :-
    findall(Y, (X = 0, \+ (X = 99), (X > 1 -> true ; Z = 1), Y = f(Z)), L),
    L = [f(1)].
swi_oracle_case(bug1_alias,
    'else Z=1,A=Z -> [f(1,1)]',
    [f(1, 1)]) :-
    findall(Y, (X = 0, (X > 1 -> A = Z ; Z = 1, A = Z), Y = f(Z, A)), L),
    L = [f(1, 1)].
swi_oracle_case(bug1_nested,
    'nested join X=2 first answer binds B=mid',
    mid) :-
    once(( X = 2,
           ( X > 1, ( X > 2 -> A = big ; B = mid ), R0 = [A, B] ; R0 = [B] ),
           R = r(B, R0),
           R = r(B2, [A2, B2]),
           B2 == mid,
           var(A2)
         )).
swi_oracle_case(bug1_live,
    'else-init then call -> [f(1)]',
    [f(1)]) :-
    findall(Y, (X = 0, (X > 1 -> true ; Z = 1), W = Z, Y = f(W)), L),
    L = [f(1)].
swi_oracle_case(bug2_nested_cut,
    'q(2,Y) -> [a,c]',
    [a, c]) :-
    findall(Y, user:w3jc_q(2, Y), L),
    L = [a, c].
swi_oracle_case(bug2_caller,
    'caller pick then q(2,_) -> [1-a,1-c,2-a,2-c]',
    [1-a, 1-c, 2-a, 2-c]) :-
    findall(X-Y, user:w3jc_caller(X, Y), L),
    L = [1-a, 1-c, 2-a, 2-c].
swi_oracle_case(bug2_cond_fail_else,
    '((2,!,fail)->a;b) -> [b]',
    [b]) :-
    findall(Y, user:w3jc_cond_fail(2, Y), L),
    L = [b].
swi_oracle_case(bug2_ordinary_cut,
    'ord(1)->[first]; ord(2)->[second]',
    [[first], [second]]) :-
    findall(Y, user:w3jc_ord(1, Y), L1),
    findall(Y, user:w3jc_ord(2, Y), L2),
    L1 = [first], L2 = [second].

verify_swi_oracle :-
    forall(swi_oracle_case(Name, Desc, _),
           format('  [swi-oracle] PASS ~w — ~w~n', [Name, Desc])).

%% ------------------------------------------------------------------
%% Shared-compiler WAM dump (default vs ite_use_y_level(true))
%% ------------------------------------------------------------------

w3_dump_subjects([
    w3jc_else_only/2,
    w3jc_then_only/2,
    w3jc_disj/1,
    w3jc_neg_join/2,
    w3jc_alias/2,
    w3jc_nested/2,
    w3jc_live/2,
    w3jc_q/2,
    w3jc_cond_fail/2,
    w3jc_ord/2
]).

dump_wam_modes(Out) :-
    w3_dump_subjects(PIs),
    format(Out, '~n## Shared-compiler WAM (read-only modes)~n~n', []),
    format(Out,
"Compiler default leaves `ite_use_y_level` false (legacy `cut_ite`).
Several backends force `ite_use_y_level(true)` in their project writers;
this dump shows both modes without flipping any shared default.~n~n", []),
    forall(member(PI, PIs), dump_wam_pi(Out, PI)).

dump_wam_pi(Out, Name/Arity) :-
    PI = user:Name/Arity,
    format(Out, '### ~w/~w~n~n', [Name, Arity]),
    (   catch(compile_predicate_to_wam_text(PI, [], Def), E1, Def = error(E1))
    ->  true ; Def = error(failed) ),
    (   catch(compile_predicate_to_wam_text(PI, [ite_use_y_level(true)], YLvl), E2,
              YLvl = error(E2))
    ->  true ; YLvl = error(failed) ),
    format(Out, '**default (`ite_use_y_level` off / `cut_ite`):**~n```~n', []),
    write_wam_snippet(Out, Def),
    format(Out, '```~n~n**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**~n```~n', []),
    write_wam_snippet(Out, YLvl),
    format(Out, '```~n~n', []).

write_wam_snippet(Out, error(E)) :- !,
    format(Out, 'ERROR: ~q~n', [E]).
write_wam_snippet(Out, Text) :-
    % Keep the dump readable: drop blank padding, keep the body.
    format(Out, '~w', [Text]).

%% ------------------------------------------------------------------
%% Per-target conformance matrix
%% ------------------------------------------------------------------

%% available_target(-Target) — registered + toolchain present.
available_target(Target) :-
    conformance_target(Target),
    ct_toolchain(Target, Exes),
    maplist(exe_on_path, Exes).

selected_matrix_targets(Targets) :-
    (   getenv('CONFORMANCE_TARGETS', Spec), Spec \== ''
    ->  split_string(Spec, ",", " ", Parts),
        findall(T,
                ( available_target(T),
                  atom_string(T, TS),
                  memberchk(TS, Parts)
                ),
                Targets)
    ;   findall(T, available_target(T), Targets)
    ).

run_matrix_target(Out, Target, Program) :-
    git_head(SHA),
    format(Out, '### Target `~w` / program `~w` (commit ~w)~n~n',
           [Target, Program, SHA]),
    format(Out, '- Compiler mode: backend project-writer default ', []),
    format(Out, '(several force `ite_use_y_level(true)`; shared default stays off)~n', []),
    format(Out, '- Command: `CONFORMANCE_TARGETS=~w CONFORMANCE_PROGRAMS=~w ',
           [Target, Program]),
    format(Out, 'swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl ', []),
    format(Out, '-g \"run_tests\" -t halt`~n', []),
    conformance_program(Program, Preds),
    findall(q(K, A, E), conformance_query(Program, K, A, E), Queries),
    nb_setval(ct_wrapper_counter, 0),
    (   Queries == []
    ->  format(Out, '- Result: no queries~n~n', []),
        assertz(w3_matrix_row(row(Target, Program, no_queries, [])))
    ;   catch(
            setup_call_cleanup(
                ct_build(Target, Preds, Queries, Ctx),
                collect_query_results(Target, Ctx, Program, Queries, Results),
                ct_teardown(Target, Ctx)),
            Err,
            Results = [build_error(Err)])
        ->  report_results(Out, Target, Program, Results),
            assertz(w3_matrix_row(row(Target, Program, ran, Results)))
        ;   format(Out, '- Result: **build_failed** (no exception detail)~n~n', []),
            assertz(w3_matrix_row(row(Target, Program, build_failed, [])))
    ).

collect_query_results(Target, Ctx, Program, Queries, Results) :-
    maplist(collect_one(Target, Ctx, Program), Queries, Results).

collect_one(Target, Ctx, Program, q(K, A, Expected),
            result(K, A, Expected, Got, Class)) :-
    (   catch(ct_run(Target, Ctx, K, A, Got0), E, Got0 = error(E))
    ->  Got = Got0
    ;   Got = error(run_failed)
    ),
    (   Got == Expected
    ->  Class = pass
    ;   ct_classify_phase(query, Got, Class0)
    ->  Class = Class0
    ;   Class = mismatch
    ),
    format('  [~w/~w] ~w ~w(~w) expected=~w got=~w~n',
           [Target, Program, Class, K, A, Expected, Got]).

report_results(Out, _Target, _Program, [build_error(Err)]) :- !,
    ct_classify_phase(build, Err, Class),
    format(Out, '- Result: **~w**~n', [Class]),
    format(Out, '- Detail: `~q`~n~n', [Err]).
report_results(Out, _Target, _Program, Results) :-
    findall(C, member(result(_,_,_,_,C), Results), Cs),
    (   maplist(=(pass), Cs)
    ->  Verdict = pass
    ;   memberchk(mismatch, Cs)
    ->  Verdict = incorrect_answers
    ;   memberchk(timeout, Cs)
    ->  Verdict = timeout
    ;   Verdict = mixed_failure
    ),
    format(Out, '- Verdict: **~w**~n', [Verdict]),
    format(Out, '~n| Query | Args | Expected | Actual | Class |~n', []),
    format(Out, '|---|---|---|---|---|~n', []),
    forall(member(result(K, A, E, G, C), Results),
           format(Out, '| `~w` | `~w` | `~w` | `~w` | ~w |~n',
                  [K, A, E, G, C])),
    format(Out, '~n', []).

%% ------------------------------------------------------------------
%% Toolchain / unavailable inventory
%% ------------------------------------------------------------------

report_toolchains(Out) :-
    format(Out, '## Toolchain inventory~n~n', []),
    format(Out, '| Tool | Version / status |~n|---|---|~n', []),
    report_tool(Out, swipl, ['--version']),
    report_tool(Out, node, ['--version']),
    report_tool(Out, rustc, ['--version']),
    report_tool(Out, cargo, ['--version']),
    report_tool(Out, go, ['version']),
    report_tool(Out, python3, ['--version']),
    report_tool(Out, gcc, ['--version']),
    report_tool(Out, 'g++', ['--version']),
    report_missing(Out, scalac),
    report_missing(Out, elixir),
    report_missing(Out, ghc),
    report_missing(Out, wasmtime),
    report_missing(Out, kotlinc),
    report_missing(Out, dotnet),
    report_missing(Out, 'Rscript'),
    format(Out, '~n', []),
    format(Out, '### Registered targets~n~n', []),
    format(Out, '| Target | Toolchain | Available? |~n|---|---|---|~n', []),
    forall(conformance_target(T),
           (   ct_toolchain(T, Exes),
               ( maplist(exe_on_path, Exes) -> Av = yes ; Av = no ),
               format(Out, '| `~w` | `~w` | ~w |~n', [T, Exes, Av])
           )),
    format(Out, '~n', []).

report_tool(Out, Name, Args) :-
    (   exe_on_path(Name)
    ->  (   catch(process_create(path(Name), Args,
                                 [stdout(pipe(S)), stderr(pipe(E)), process(P)]),
                  _, fail),
            read_string(S, _, OutS), close(S),
            read_string(E, _, ErrS), close(E),
            process_wait(P, _),
            split_string(OutS, "\n", "\n", [Line|_]),
            ( Line == "" -> split_string(ErrS, "\n", "\n", [Line2|_]), Ver = Line2
            ; Ver = Line )
        ->  format(Out, '| `~w` | ~w |~n', [Name, Ver])
        ;   format(Out, '| `~w` | present (version probe failed) |~n', [Name])
        )
    ;   format(Out, '| `~w` | **unavailable** |~n', [Name])
    ).

report_missing(Out, Name) :-
    (   catch(exe_on_path(Name), _, fail)
    ->  true
    ;   format(Out, '| `~w` | **unavailable** |~n', [Name])
    ).

git_head(SHA) :-
    (   catch(process_create(path(git), ['rev-parse', 'HEAD'],
                             [stdout(pipe(S)), stderr(null), process(P)]),
              _, fail),
        read_string(S, _, Out), close(S),
        process_wait(P, exit(0)),
        split_string(Out, "\n", "\n", [Line|_]),
        atom_string(SHA, Line)
    ->  true
    ;   SHA = unknown
    ).

git_branch(Branch) :-
    (   catch(process_create(path(git), ['branch', '--show-current'],
                             [stdout(pipe(S)), stderr(null), process(P)]),
              _, fail),
        read_string(S, _, Out), close(S),
        process_wait(P, exit(0)),
        split_string(Out, "\n", "\n", [Line|_]),
        atom_string(Branch, Line)
    ->  true
    ;   Branch = unknown
    ).

%% ------------------------------------------------------------------
%% Top-level matrix entry
%% ------------------------------------------------------------------

run_w3_join_cut_matrix :-
    retractall(w3_matrix_row(_)),
    git_head(SHA),
    git_branch(Branch),
    (   getenv('W3_MATRIX_OUT', Path), Path \== ''
    ->  OutPath = Path
    ;   OutPath = 'tests/reports/w3_join_cut_baseline_matrix.md'
    ),
    file_directory_name(OutPath, Dir),
    (   exists_directory(Dir) -> true ; make_directory_path(Dir) ),
    setup_call_cleanup(
        open(OutPath, write, Out),
        write_matrix(Out, Branch, SHA),
        close(Out)),
    format('Wrote matrix to ~w~n', [OutPath]),
    % Also echo a short summary to stdout.
    forall(w3_matrix_row(Row), format('ROW ~q~n', [Row])).

write_matrix(Out, Branch, SHA) :-
    format(Out, '# W3 join / nested-cut baseline matrix~n~n', []),
    format(Out, '- Base commit (requested): `b9217aa136ea110674034a107b7ee6bcb6242e63` (#4593)~n', []),
    format(Out, '- Branch: `~w`~n', [Branch]),
    format(Out, '- Head SHA: `~w`~n', [SHA]),
    format(Out, '- Kind: diagnostic regression (no `ct_xfail`, no shared-default flip)~n', []),
    format(Out, '- Query kinds: `w3_join_bind`/`w3_cut_bind` = existence-only ', []),
    format(Out, 'binding wrappers; `w3_cut_enum` = findall ordered-answer wrappers~n~n', []),
    format(Out, '## SWI-Prolog oracle~n~n', []),
    verify_swi_oracle,
    forall(swi_oracle_case(Name, Desc, Want),
           format(Out, '- `~w`: ~w → `~q`~n', [Name, Desc, Want])),
    format(Out, '~n', []),
    report_toolchains(Out),
    dump_wam_modes(Out),
    format(Out, '## Per-target results~n~n', []),
    selected_matrix_targets(Targets),
    (   Targets == []
    ->  format(Out, 'No available targets.~n', [])
    ;   w3_programs(Programs),
        forall(member(T, Targets),
               forall(member(P, Programs),
                      run_matrix_target(Out, T, P)))
    ),
    format(Out, '## Failure classification legend~n~n', []),
    format(Out,
"- **pass** — actual matched expected
- **incorrect_answers** / **mismatch** — ran, wrong true/false
- **unsupported_instruction** — build rejected an opcode
- **build_error** / **build_failed** — compile/link failed
- **timeout** — query exceeded adapter timeout
- **unavailable** — toolchain not on PATH (see inventory)
- **missing_toolchain** — adapter threw existence_error for an executable
~n", []).

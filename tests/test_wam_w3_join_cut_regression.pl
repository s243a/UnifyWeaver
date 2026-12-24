:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% test_wam_w3_join_cut_regression.pl
%
% OPT-IN diagnostic harness for the two shared WAM compiler bugs from
% Rattle W3 (#4593). W3 programs are registered only as
% w3_diagnostic_program/2 — they are NOT in conformance_program/2, so
% default local runs and CI CONFORMANCE_PROGRAMS lists never pick them
% up. Green CI alone is NOT evidence that W3 passes.
%
%   Bug 1 — branch-local variable initialization lost at a join
%   Bug 2 — nested cut inside an if-then-else condition wrongly
%           scoped as a clause cut
%
% This file:
%   1. Pins a non-vacuous SWI oracle (fixed case inventory, exactly one
%      verdict per case, ground answers compared with ==/2)
%   2. Dumps shared-compiler WAM for default vs ite_use_y_level(true)
%      (read-only; does NOT flip the shared default)
%   3. Runs cross-target adapters on w3_diagnostic_* programs only
%
% Invocation (from repo root):
%   swipl -q -f init.pl -s tests/test_wam_w3_join_cut_regression.pl \
%         -g "run_w3_join_cut_matrix, halt."
%
% Optional env:
%   CONFORMANCE_TARGETS=javascript,rust
%   W3_MATRIX_OUT=path.md
%
% Boundaries: does not modify wam_target.pl, does not flip
% ite_use_y_level defaults, does not add ct_xfail entries.

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module('wam_conformance_fixtures',
              [ w3_diagnostic_program/2,
                w3_diagnostic_query/4,
                w3_diagnostic_programs/1,
                conformance_program/2,
                conformance_query/4
              ]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- ensure_loaded('test_wam_cross_target_conformance.pl').

:- dynamic w3_matrix_row/1.
:- dynamic w3_oracle_verdict/2.   % Id-pass | Id-fail(Why) | Id-error(E)

%% ------------------------------------------------------------------
%% SWI oracle — fixed inventory, one verdict each, == checks
%% ------------------------------------------------------------------

% Fixed inventory of case IDs (independent of execution).
swi_oracle_inventory([
    bug1_else,
    bug1_then,
    bug1_disj,
    bug1_neg_join,
    bug1_alias,
    bug1_nested,
    bug1_live,
    bug2_q_first,
    bug2_q_enum,
    bug2_q_enum_neg,
    bug2_caller_enum,
    bug2_cond_fail_else,
    bug2_ordinary_cut,
    bug2_probe_first,
    bug2_probe_enum,
    bug2_probe_enum_neg,
    findall_ctrl,
    findall_ctrl_neg,
    edge_cut_then,
    edge_cut_else,
    edge_nest_cond,
    edge_neg_cut,
    edge_dup,
    edge_dup_neg,
    edge_untaken,
    edge_neg_var
]).

% Description + expected ground answer (compared with == after running).
swi_oracle_spec(bug1_else, 'else-init p(0,Y)', [f(1)]).
swi_oracle_spec(bug1_then, 'then-init p_then(2,Y)', [f(2, 2)]).
swi_oracle_spec(bug1_disj, '(fail ; Z=1), Y=f(Z)', [f(1)]).
swi_oracle_spec(bug1_neg_join, '\\+(X=99), else-init', [f(1)]).
swi_oracle_spec(bug1_alias, 'else Z=1,A=Z', [f(1, 1)]).
swi_oracle_spec(bug1_nested, 'nested join first answer B=mid', mid).
swi_oracle_spec(bug1_live, 'else-init then call', [f(1)]).
swi_oracle_spec(bug2_q_first, 'q(2,Y) first binding', a).
swi_oracle_spec(bug2_q_enum, 'q(2,Y) ordered answers', [a, c]).
swi_oracle_spec(bug2_q_enum_neg, 'q enum wrong list must fail', false).
swi_oracle_spec(bug2_caller_enum, 'caller+q ordered', [1-a, 1-c, 2-a, 2-c]).
swi_oracle_spec(bug2_cond_fail_else, '((2,!,fail)->a;b)', [b]).
swi_oracle_spec(bug2_ordinary_cut, 'ord cut/nocut', [[first], [second]]).
swi_oracle_spec(bug2_probe_first, 'probe first binding', else_branch).
swi_oracle_spec(bug2_probe_enum, 'probe ordered', [else_branch, next_clause]).
swi_oracle_spec(bug2_probe_enum_neg, 'probe wrong list must fail', false).
swi_oracle_spec(findall_ctrl, 'cut-free findall [a,b,a]', [a, b, a]).
swi_oracle_spec(findall_ctrl_neg, 'cut-free wrong list must fail', false).
swi_oracle_spec(edge_cut_then, 'cut in then', [then_cut]).
swi_oracle_spec(edge_cut_else, 'cut in else', [else_cut]).
swi_oracle_spec(edge_nest_cond, 'nested cond+cut', [inner, next]).
swi_oracle_spec(edge_neg_cut, 'negation+cut', true).
swi_oracle_spec(edge_dup, 'duplicate answers', [x, y, x]).
swi_oracle_spec(edge_dup_neg, 'dup wrong list must fail', false).
swi_oracle_spec(edge_untaken, 'untaken then branch', f(else_taken)).
swi_oracle_spec(edge_neg_var, 'var first in negation then else-init', f(1)).

% Runner: produce Got (ground term or boolean for neg controls).
swi_oracle_run(bug1_else, Got) :-
    findall(Y, (X = 0, (X > 1 -> true ; Z = 1), Y = f(Z)), Got).
swi_oracle_run(bug1_then, Got) :-
    findall(Y, (X = 2, (X > 1 -> Z = X ; true), Y = f(Z, Z)), Got).
swi_oracle_run(bug1_disj, Got) :-
    findall(Y, ((fail ; Z = 1), Y = f(Z)), Got).
swi_oracle_run(bug1_neg_join, Got) :-
    findall(Y, (X = 0, \+ (X = 99), (X > 1 -> true ; Z = 1), Y = f(Z)), Got).
swi_oracle_run(bug1_alias, Got) :-
    findall(Y, (X = 0, (X > 1 -> A = Z ; Z = 1, A = Z), Y = f(Z, A)), Got).
swi_oracle_run(bug1_nested, Got) :-
    once(( X = 2,
           ( X > 1, ( X > 2 -> A = big ; B = mid ), R0 = [A, B] ; R0 = [B] ),
           R = r(B, R0),
           R = r(B2, [A2, B2]),
           B2 == mid,
           var(A2),
           Got = mid
         )).
swi_oracle_run(bug1_live, Got) :-
    findall(Y, (X = 0, (X > 1 -> true ; Z = 1), W = Z, Y = f(W)), Got).
swi_oracle_run(bug2_q_first, Got) :-
    user:w3jc_q(2, Y), Y == a, Got = a.
swi_oracle_run(bug2_q_enum, Got) :-
    findall(Y, user:w3jc_q(2, Y), Got).
swi_oracle_run(bug2_q_enum_neg, Got) :-
    (   user:w3jc_q_enum_neg(ok) -> Got = true ; Got = false ).
swi_oracle_run(bug2_caller_enum, Got) :-
    findall(X-Y, user:w3jc_caller(X, Y), Got).
swi_oracle_run(bug2_cond_fail_else, Got) :-
    findall(Y, user:w3jc_cond_fail(2, Y), Got).
swi_oracle_run(bug2_ordinary_cut, Got) :-
    findall(Y, user:w3jc_ord(1, Y), L1),
    findall(Y, user:w3jc_ord(2, Y), L2),
    Got = [L1, L2].
swi_oracle_run(bug2_probe_first, Got) :-
    user:w3jc_probe(Y), Y == else_branch, Got = else_branch.
swi_oracle_run(bug2_probe_enum, Got) :-
    findall(Y, user:w3jc_probe(Y), Got).
swi_oracle_run(bug2_probe_enum_neg, Got) :-
    (   user:w3jc_probe_enum_neg(ok) -> Got = true ; Got = false ).
swi_oracle_run(findall_ctrl, Got) :-
    findall(X, user:w3jc_plain(X), Got).
swi_oracle_run(findall_ctrl_neg, Got) :-
    (   user:w3jc_findall_ctrl_neg(ok) -> Got = true ; Got = false ).
swi_oracle_run(edge_cut_then, Got) :-
    findall(Y, user:w3jc_cut_then(1, Y), Got).
swi_oracle_run(edge_cut_else, Got) :-
    findall(Y, user:w3jc_cut_else(0, Y), Got).
swi_oracle_run(edge_nest_cond, Got) :-
    findall(Y, user:w3jc_nest_cond(2, Y), Got).
swi_oracle_run(edge_neg_cut, Got) :-
    (   user:w3jc_neg_cut_ok(ok) -> Got = true ; Got = false ).
swi_oracle_run(edge_dup, Got) :-
    findall(A, user:w3jc_dup(A), Got).
swi_oracle_run(edge_dup_neg, Got) :-
    (   user:w3jc_dup_enum_neg(ok) -> Got = true ; Got = false ).
swi_oracle_run(edge_untaken, Got) :-
    user:w3jc_untaken(0, Y), Y == f(else_taken), Got = Y.
swi_oracle_run(edge_neg_var, Got) :-
    user:w3jc_neg_var(0, Y), Y == f(1), Got = Y.

%% verify_swi_oracle(-Verdicts, -Ok)
%  Enumerate the fixed inventory. Exactly one verdict per case.
%  Compare Got == Want (identity). Failures and errors are recorded,
%  never silently skipped.
verify_swi_oracle(Verdicts, Ok) :-
    retractall(w3_oracle_verdict(_, _)),
    swi_oracle_inventory(Ids),
    maplist(judge_oracle_case, Ids, Verdicts),
    findall(Id, w3_oracle_verdict(Id, _), Judged),
    sort(Ids, SIds), sort(Judged, SJudged),
    findall(Id, (member(Id-fail(_), Verdicts) ; member(Id-error(_), Verdicts)), Bad),
    (   SJudged == SIds, Bad == []
    ->  Ok = true
    ;   Ok = false
    ),
    length(Ids, N), length(Judged, J),
    (   SJudged == SIds
    ->  format('  [swi-oracle] inventory ~w cases, ~w verdicts (exact cover)~n', [N, J])
    ;   subtract(SIds, SJudged, Missing),
        subtract(SJudged, SIds, Extra),
        format('  [swi-oracle] COVER FAIL missing=~w extra=~w~n', [Missing, Extra])
    ),
    forall(member(V, Verdicts), format_oracle_verdict(V)).

judge_oracle_case(Id, Id-Result) :-
    swi_oracle_spec(Id, _Desc, Want),
    (   catch(swi_oracle_run(Id, Got), E, Got = error(E))
    ->  true
    ;   Got = error(run_failed)
    ),
    (   Got = error(E2)
    ->  Result = error(E2),
        assertz(w3_oracle_verdict(Id, error(E2)))
    ;   Got == Want
    ->  Result = pass,
        assertz(w3_oracle_verdict(Id, pass))
    ;   Result = fail(got(Got)-want(Want)),
        assertz(w3_oracle_verdict(Id, fail(Got)))
    ).

format_oracle_verdict(Id-pass) :-
    swi_oracle_spec(Id, Desc, Want),
    format('  [swi-oracle] PASS ~w — ~w → ~q~n', [Id, Desc, Want]).
format_oracle_verdict(Id-fail(Why)) :-
    swi_oracle_spec(Id, Desc, Want),
    format('  [swi-oracle] FAIL ~w — ~w want=~q (~q)~n', [Id, Desc, Want, Why]).
format_oracle_verdict(Id-error(E)) :-
    swi_oracle_spec(Id, Desc, _),
    format('  [swi-oracle] ERROR ~w — ~w: ~q~n', [Id, Desc, E]).

%% ------------------------------------------------------------------
%% Shared-compiler WAM dump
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
    w3jc_ord/2,
    w3jc_probe/1,
    w3jc_cut_then/2,
    w3jc_cut_else/2,
    w3jc_nest_cond/2,
    w3jc_neg_var/2,
    w3jc_plain/1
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
    format(Out, '~w', [Text]).

%% ------------------------------------------------------------------
%% Per-target matrix (w3_diagnostic_* only)
%% ------------------------------------------------------------------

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
    format(Out, '### Target `~w` / program `~w` (fixture head ~w)~n~n',
           [Target, Program, SHA]),
    format(Out, '- Compiler mode: backend project-writer default ', []),
    format(Out, '(several force `ite_use_y_level(true)`; shared default stays off)~n', []),
    format(Out, '- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)~n', []),
    format(Out, '- Command: diagnostic matrix runner with ', []),
    format(Out, '`CONFORMANCE_TARGETS=~w` program=`~w`~n', [Target, Program]),
    w3_diagnostic_program(Program, Preds),
    findall(q(K, A, E), w3_diagnostic_query(Program, K, A, E), Queries),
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
    ;   memberchk(runner_crash, Cs)
    ->  Verdict = runner_crash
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
%% Toolchain / SHA receipts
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
    git_rev_parse(['rev-parse', 'HEAD'], SHA).

git_branch(Branch) :-
    git_rev_parse(['branch', '--show-current'], Branch).

%% Blob SHAs: compiler (wam_target.pl) vs fixtures, recorded separately.
git_blob_sha(Path, SHA) :-
    atom_concat('HEAD:', Path, Spec),
    git_rev_parse(['rev-parse', Spec], SHA).

git_rev_parse(Args, OutAtom) :-
    (   catch(process_create(path(git), Args,
                             [stdout(pipe(S)), stderr(null), process(P)]),
              _, fail),
        read_string(S, _, Out), close(S),
        process_wait(P, exit(0)),
        split_string(Out, "\n", "\n", [Line|_]),
        atom_string(OutAtom, Line)
    ->  true
    ;   OutAtom = unknown
    ).

report_opt_in_scope(Out) :-
    format(Out, '## Default / CI vs opt-in W3 scope~n~n', []),
    format(Out,
"**Green CI alone is NOT evidence that W3 passes.**

| Mode | What runs | W3 diagnostics |
|---|---|---|
| Default local `run_tests` on `test_wam_cross_target_conformance.pl` | `conformance_program/2` only | **not registered** — skipped |
| CI `wam_conformance_smoke` | explicit `CONFORMANCE_PROGRAMS=member,append,...` (no `w3_*`) | **not listed** — skipped |
| CI `wam_r_conformance` | explicit R program list (no `w3_*`) | **not listed** — skipped |
| This diagnostic runner (`run_w3_join_cut_matrix`) | `w3_diagnostic_program/2` only | **opt-in — this is the W3 run** |

~n", []),
    findall(P, conformance_program(P, _), CPs0), sort(CPs0, CPs),
    w3_diagnostic_programs(W3s),
    format(Out, '- `conformance_program/2` count: ~w~n', [CPs]),
    format(Out, '- `w3_diagnostic_program/2` list: `~w`~n', [W3s]),
    (   intersection(CPs, W3s, [])
    ->  format(Out, '- Overlap conformance ∩ w3: **none** (opt-in intact)~n~n', [])
    ;   intersection(CPs, W3s, Over),
        format(Out, '- Overlap conformance ∩ w3: `~w` (**REGRESSION — not opt-in**)~n~n', [Over])
    ).

%% ------------------------------------------------------------------
%% Top-level matrix entry
%% ------------------------------------------------------------------

run_w3_join_cut_matrix :-
    retractall(w3_matrix_row(_)),
    git_head(SHA),
    git_branch(Branch),
    git_blob_sha('src/unifyweaver/targets/wam_target.pl', CompilerBlob),
    git_blob_sha('tests/wam_conformance_fixtures.pl', FixtureBlob),
    (   getenv('W3_MATRIX_OUT', Path), Path \== ''
    ->  OutPath = Path
    ;   OutPath = 'tests/reports/w3_join_cut_baseline_matrix.md'
    ),
    file_directory_name(OutPath, Dir),
    (   exists_directory(Dir) -> true ; make_directory_path(Dir) ),
    setup_call_cleanup(
        open(OutPath, write, Out),
        write_matrix(Out, Branch, SHA, CompilerBlob, FixtureBlob),
        close(Out)),
    format('Wrote matrix to ~w~n', [OutPath]),
    format('Receipts: head=~w compiler_blob=~w fixture_blob=~w~n',
           [SHA, CompilerBlob, FixtureBlob]),
    forall(w3_matrix_row(Row), format('ROW ~q~n', [Row])).

write_matrix(Out, Branch, SHA, CompilerBlob, FixtureBlob) :-
    format(Out, '# W3 join / nested-cut baseline matrix (hardened)~n~n', []),
    format(Out, '- Base commit (requested): `b9217aa136ea110674034a107b7ee6bcb6242e63` (#4593)~n', []),
    format(Out, '- Branch: `~w`~n', [Branch]),
    format(Out, '- **Fixture / harness head SHA:** `~w`~n', [SHA]),
    format(Out, '- **Compiler blob SHA** (`wam_target.pl` at HEAD): `~w`~n', [CompilerBlob]),
    format(Out, '- **Fixture blob SHA** (`wam_conformance_fixtures.pl` at HEAD): `~w`~n', [FixtureBlob]),
    format(Out, '- Overlay: none (fixtures/harness only; `wam_target.pl` untouched)~n', []),
    format(Out, '- Kind: opt-in diagnostic (no `ct_xfail`, no shared-default flip)~n', []),
    format(Out, '- findall: fresh `Actual` then `Actual == Expected` (identity); ', []),
    format(Out, 'negative controls expect false; cut-free control in `w3_findall_ctrl`~n~n', []),
    report_opt_in_scope(Out),
    format(Out, '## SWI-Prolog oracle~n~n', []),
    verify_swi_oracle(Verdicts, OracleOk),
    (   OracleOk == true
    ->  format(Out, 'Oracle status: **PASS** (exact inventory cover, all ==)~n~n', [])
    ;   format(Out, 'Oracle status: **FAIL**~n~n', [])
    ),
    forall(member(Id-Result, Verdicts),
           (   swi_oracle_spec(Id, Desc, Want),
               format(Out, '- `~w` (~w): want `~q` → ~w~n', [Id, Desc, Want, Result])
           )),
    format(Out, '~n', []),
    report_toolchains(Out),
    dump_wam_modes(Out),
    format(Out, '## Per-target results~n~n', []),
    selected_matrix_targets(Targets),
    (   Targets == []
    ->  format(Out, 'No available targets.~n', [])
    ;   w3_diagnostic_programs(Programs),
        forall(member(T, Targets),
               forall(member(P, Programs),
                      run_matrix_target(Out, T, P)))
    ),
    format(Out, '## Failure classification legend~n~n', []),
    format(Out,
"- **pass** — actual matched expected (`==`)
- **incorrect_answers** / **mismatch** — ran, wrong true/false
- **unsupported_instruction** — build rejected an opcode
- **build_error** / **build_failed** — compile/link failed
- **timeout** — query exceeded adapter timeout
- **runner_crash** — process died / non-contract stdout
- **unavailable** — toolchain not on PATH
~n", []).

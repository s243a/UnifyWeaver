:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_failed_goal.pl
%
% A goal that fails inside ignore/1, \+, a condition, a disjunction or a list
% filter is undone, and the program goes on. On the heap-cell machine of the Rust
% WAM target the argument registers still pointed to the cells that were gone,
% and the program ended with a panic. See docs/reports/wam_rust_failed_goal.md.
%
% Every query fg_t_<Name>/0 runs on both machines: `value` (WamState) and
% `cells` (UW_WAM_CELLS=1: the heap-cell machine, CellWam), and is compared with
% SWI-Prolog running the SAME clauses in this process.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_failed_goal.pl

:- module(test_wam_rust_failed_goal, [test_wam_rust_failed_goal/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Programs.
% ---------------------------------------------------------------------

% The list [_, 7|_] is no answer of fg_c/1. That shows only after a choice point
% was made, whose first four arguments are variables above the goal's heap mark.
fg_clause(fg_k(_, _, _, _, 1)).
fg_clause(fg_k(_, _, _, _, 2)).
fg_clause((fg_c(L) :- fg_k(_, _, _, _, _), L = [_, 8|_])).
fg_clause((fg_l([_, 7|_]))).
fg_clause((fg_q(_) :- fg_l(L), fg_c(L))).
fg_clause((fg_even(X) :- fg_l(L), ( X = 2 -> true ; fg_c(L) ))).
% What comes after the failed goal writes over the heap that it left.
fg_clause((fg_after(R) :- fg_u(f(h(1), h(2), g(3), h(4)), X), X = f(_, _, _, R))).
fg_clause(fg_u(X, X)).

% ignore/1, as a goal and through call/1.
fg_clause((fg_t_ignore :- fg_l(L), ignore(fg_c(L)))).
fg_clause((fg_t_ignore_after :- fg_l(L), ignore(fg_c(L)), fg_after(h(4)))).
fg_clause((fg_t_ignore_build :- fg_l(L), ignore(fg_c(L)), X = f(h(1), h(2), g(3), h(4)), X = f(_, _, _, _))).
fg_clause((fg_t_ignore_list :- fg_l(L), ignore(fg_c(L)), length(X, 12), X = [_|_])).
fg_clause((fg_t_ignore_univ :- fg_l(L), ignore(fg_c(L)), X =.. [f, g(1), g(2), g(3), h(4, 5)], X = f(_, _, _, _))).
fg_clause((fg_t_ignore_undone :- L = [A, 7|T], ignore(fg_c(L)), var(A), var(T))).
fg_clause((fg_t_ignore_twice :- fg_l(L), ignore(fg_c(L)), ignore(fg_c(L)))).
fg_clause((fg_t_ignore_true :- ignore(( L = [1|_], fg_k(_, _, _, _, _) )), L = [X|_], X == 1)).
fg_clause((fg_t_ignore_var :- fg_l(L), G = fg_c(L), ignore(G))).
fg_clause((fg_t_ignore_call :- fg_l(L), G = ignore(fg_c(L)), call(G))).
fg_clause((fg_t_ignore_nested :- fg_l(L), ignore(( \+ fg_c(L), ignore(fg_c(L)), fg_c(L) )), fg_after(_))).
fg_clause((fg_t_ignore_ball :- fg_l(L), catch(ignore(( fg_c(L) ; throw(b) )), E, true), E == b, fg_after(_))).
fg_clause((fg_t_ignore_fails :- fg_l(L), ignore(fg_c(L)), fg_after(h(5)))).
fg_clause((fg_redo(R) :- fg_l(L), ignore(fg_c(L)), fg_k(_, _, _, _, R))).
fg_clause((fg_t_ignore_redo :- findall(R, fg_redo(R), Rs), Rs == [1, 2])).
fg_clause((fg_t_ignore_before :- fg_k(_, _, _, _, N), fg_l(L), ignore(fg_c(L)), N > 1)).
fg_clause((fg_args(A, B, C, D) :- fg_l(L), ignore(fg_c(L)), A = f(B), C = g(D), D = 3)).
fg_clause((fg_t_ignore_args :- fg_args(A, B, C, D), B = 1, A == f(1), C == g(3), D == 3)).

% A negation, a condition and a disjunction that are met at run time.
fg_clause((fg_t_not :- fg_l(L), \+ fg_c(L), fg_after(_))).
fg_clause((fg_t_not_call :- fg_l(L), G = (\+ fg_c(L)), call(G), fg_after(_))).
fg_clause((fg_t_not_var :- fg_l(L), G = fg_c(L), \+ G, fg_after(_))).
fg_clause((fg_t_not_conj :- fg_l(L), G = ( \+ fg_c(L), fg_after(_) ), call(G))).
fg_clause((fg_t_not_last :- fg_l(L), G = (\+ fg_c(L)), call(G))).
fg_clause((fg_t_not_findall :- fg_l(L), G = (\+ fg_c(L)), findall(x, G, R), R == [x])).
fg_clause((fg_t_ite :- fg_l(L), G = ( fg_c(L) -> fail ; true ), call(G))).
fg_clause((fg_t_ite_after :- fg_l(L), G = ( fg_c(L) -> fail ; fg_after(_) ), call(G))).
fg_clause((fg_t_or :- fg_l(L), G = ( fg_c(L) ; true ), call(G))).
fg_clause((fg_t_or_after :- fg_l(L), G = ( fg_c(L) ; true ), call(G), fg_after(_))).
fg_clause((fg_t_or_fails :- fg_l(L), G = ( fg_c(L) ; fg_c(L) ), call(G))).
fg_clause((fg_t_forall :- fg_l(L), forall(fg_c(L), fail), fg_after(_))).
fg_clause((fg_t_catch :- fg_l(L), ( catch(fg_c(L), _, true) -> fail ; fg_after(_) ))).

% A goal for each item of a list.
fg_clause((fg_t_exclude :- exclude(fg_q, [1, 2], R), R == [1, 2])).
fg_clause((fg_t_exclude_after :- exclude(fg_q, [1, 2], R), fg_after(_), R == [1, 2])).
fg_clause((fg_t_include :- include(fg_q, [1, 2], R), R == [])).
fg_clause((fg_t_include_some :- include(fg_even, [1, 2, 3], R), R == [2])).
fg_clause((fg_t_partition :- partition(fg_q, [1, 2], I, O), I == [], O == [1, 2])).
fg_clause((fg_t_partition_some :- partition(fg_even, [1, 2, 3], I, O), fg_after(_), I == [2], O == [1, 3])).

% The body of a clause that was added at run time.
fg_clause((fg_rule(ignore, L, ignore(fg_c(L))))).
fg_clause((fg_rule(not, L, (\+ fg_c(L))))).
fg_clause((fg_rule(ite, L, ( fg_c(L) -> fail ; true )))).
fg_clause((fg_rule(or, L, ( fg_c(L) ; true )))).
fg_clause((fg_rule(all, L, ( ignore(fg_c(L)), \+ fg_c(L), ( fg_c(L) -> fail ; fg_after(_) ) )))).
fg_clause((fg_add(K) :- fg_rule(K, L, B), assertz((fg_d(K, L) :- B)))).
fg_clause((fg_t_rule_ignore :- fg_add(ignore), fg_l(L), fg_d(ignore, L))).
fg_clause((fg_t_rule_not :- fg_add(not), fg_l(L), fg_d(not, L), fg_after(_))).
fg_clause((fg_t_rule_ite :- fg_add(ite), fg_l(L), fg_d(ite, L))).
fg_clause((fg_t_rule_or :- fg_add(or), fg_l(L), fg_d(or, L), fg_after(_))).
fg_clause((fg_t_rule_all :- fg_add(all), fg_l(L), fg_d(all, L))).

% Filled by the queries, so not compiled.
fg_dynamic(fg_d/2).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

fg_preds(Ps) :-
    findall(user:N/A, ( fg_clause(C), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps1),
    exclude([user:P]>>fg_dynamic(P), Ps1, Ps).

fg_queries(Qs) :-
    fg_preds(Ps),
    findall(N, ( member(user:N/0, Ps), sub_atom(N, 0, _, _, fg_t_) ), Qs).

fg_install :-
    fg_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    forall(fg_dynamic(N/A), ( dynamic(user:N/A), functor(H, N, A), retractall(user:H) )),
    forall(fg_clause(C), assertz(user:C)).

fg_machine(value, []).
fg_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

fg_dir('output/test_wam_rust_failed_goal').

fg_main("use std::env;
use uw_fg::state::WamState;
use uw_fg::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch. The test runs one query
// to a process, as a panic ends the process.
fn main() {
    let cells = uw_fg::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&format!(\"{}/0\", key)).expect(\"unknown query\");
        println!(\"{}={}\", key, vm.run());
    }
}
").

fg_build :-
    fg_dir(Dir),
    fg_clean,
    fg_preds(Ps),
    once(write_wam_rust_project(Ps, [module_name(uw_fg), no_kernels(true)], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    fg_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    fg_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Status, Err))
    ).

fg_clean :-
    fg_dir(Dir),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

fg_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    (   Exe == cargo
    ->  Prog = path(cargo)
    ;   atomic_list_concat([Dir, Exe], /, Rel),
        absolute_file_name(Rel, Prog)
    ),
    tmp_file(fg_err, ErrFile),
    setup_call_cleanup(
        open(ErrFile, write, ES),
        ( process_create(Prog, Args,
                         [cwd(Dir), environment(Env), stdout(pipe(OS)),
                          stderr(stream(ES)), process(Pid)]),
          call_cleanup(read_string(OS, _, Out), close(OS)),
          process_wait(Pid, Status) ),
        close(ES)),
    read_file_to_string(ErrFile, Err, []),
    delete_file(ErrFile).

%% fg_answer(+Machine, +Query, -Answer)
fg_answer(Machine, Q, Answer) :-
    fg_machine(Machine, Env),
    fg_dir(Dir),
    fg_process('target/debug/bench', [Q], Dir, Env, Out, Err, Status),
    split_string(Out, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Status == exit(0), Lines = [Engine, Line]
    ->  Answer = Line
    ;   string_concat(Out, Err, Answer)
    ).

fg_swi(Q, R) :- ( catch(user:Q, _, fail) -> R = true ; R = false ).

test_wam_rust_failed_goal :-
    run_tests(wam_rust_failed_goal).

% A build that fails is reported here and fails every test: an error of the setup
% itself would leave the exit status of run_tests at 0.
:- begin_tests(wam_rust_failed_goal,
               [ condition(cargo_available),
                 setup(( fg_install, catch(fg_build, E, print_message(error, E)) )),
                 cleanup(fg_clean) ]).

test(answers_as_swi, [forall(( fg_machine(Machine, _), fg_queries(Qs), member(Q, Qs) )),
                      true(Got == Expected)]) :-
    fg_swi(Q, Swi),
    format(string(Expected), "~w=~w", [Q, Swi]),
    fg_answer(Machine, Q, Got).

:- end_tests(wam_rust_failed_goal).

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Mixed-mode interpreter/lowered boundary: a T5 clause-chain callee whose
% first clause fails must not resume or steal the interpreted caller.
% Complete ordered answers are compared with SWI-Prolog in interpreter,
% functions, mixed, and both selective-mixed directions.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_mixed_boundary.pl

:- module(test_wam_javascript_mixed_boundary,
          [test_wam_javascript_mixed_boundary/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_lowerable/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- dynamic user:mb_c/2.
:- dynamic user:mb_p/2.
:- dynamic user:mb_print_none/0.
:- dynamic user:mb_print_second/0.
:- dynamic user:mb_print_all/0.
:- dynamic user:mb_print_loop/0.
:- dynamic user:mb_print_cut/0.
:- dynamic user:mb_print_p_bag/0.
:- dynamic user:mb_print_p_loop/0.
:- dynamic user:mb_print_after/0.
:- dynamic user:mb_none_empty/0.
:- dynamic user:mb_second_ok/0.
:- dynamic user:mb_cut_keeps_n/0.
:- dynamic user:mb_ok/1.
:- dynamic user:mb_call_second/0.
:- dynamic user:mb_call_all/0.

user:mb_c(1, one).
user:mb_c(2, two).
user:mb_p(1, a).
user:mb_p(2, x).
user:mb_p(3, x).

user:mb_print_none :-
    findall(X, user:mb_c(X, three), L),
    write(L), nl.
user:mb_print_second :-
    findall(X, user:mb_c(X, two), L),
    write(L), nl.
user:mb_print_all :-
    findall(X, user:mb_c(X, _), L),
    write(L), nl.
user:mb_print_loop :-
    user:mb_c(X, two),
    write(X), nl,
    fail.
user:mb_print_loop.
user:mb_print_cut :-
    user:mb_p(N, x),
    !,
    write(N), nl.
user:mb_print_p_bag :-
    findall(N, user:mb_p(N, x), L),
    write(L), nl.
user:mb_print_p_loop :-
    user:mb_p(N, x),
    write(N), nl,
    fail.
user:mb_print_p_loop.
user:mb_print_after :-
    user:mb_p(N, x),
    user:mb_c(M, one),
    write(N-M), nl,
    fail.
user:mb_print_after.

user:mb_none_empty :-
    findall(X, user:mb_c(X, three), L),
    L == [].
user:mb_second_ok :-
    findall(X, user:mb_c(X, two), L),
    L == [2].
user:mb_cut_keeps_n :-
    user:mb_p(N, x),
    !,
    N == 2.

% Indexed caller: SwitchOnConstant leaves indexed_entry set. A lowered
% T5 callee must clear that flag or Retry/Trust in the alt treats the
% caller's indexed jump as its own.
user:mb_ok(second) :-
    findall(X, user:mb_c(X, two), L),
    L == [2].
user:mb_ok(all) :-
    findall(X, user:mb_c(X, _), L),
    L == [1, 2].
user:mb_ok(none) :-
    findall(X, user:mb_c(X, three), L),
    L == [].
user:mb_call_second :- user:mb_ok(second).
user:mb_call_all :- user:mb_ok(all).

mixed_boundary_preds([
    user:mb_c/2, user:mb_p/2,
    user:mb_print_none/0, user:mb_print_second/0, user:mb_print_all/0,
    user:mb_print_loop/0, user:mb_print_cut/0, user:mb_print_p_bag/0,
    user:mb_print_p_loop/0, user:mb_print_after/0,
    user:mb_none_empty/0, user:mb_second_ok/0, user:mb_cut_keeps_n/0,
    user:mb_ok/1, user:mb_call_second/0, user:mb_call_all/0
]).

emit_modes([
    interpreter,
    functions,
    mixed,
    mixed([mb_c/2, mb_p/2]),
    mixed([mb_print_none/0, mb_print_second/0, mb_print_all/0,
           mb_print_loop/0, mb_print_cut/0, mb_print_p_bag/0,
           mb_print_p_loop/0, mb_print_after/0, mb_none_empty/0,
           mb_second_ok/0, mb_cut_keeps_n/0, mb_ok/1,
           mb_call_second/0, mb_call_all/0])
]).

mode_dir(interpreter, 'output/js_wam_mixed_boundary_interpreter').
mode_dir(functions, 'output/js_wam_mixed_boundary_functions').
mode_dir(mixed, 'output/js_wam_mixed_boundary_mixed').
mode_dir(mixed([mb_c/2, mb_p/2]), 'output/js_wam_mixed_boundary_sel_callee').
mode_dir(mixed([mb_print_none/0, mb_print_second/0, mb_print_all/0,
                mb_print_loop/0, mb_print_cut/0, mb_print_p_bag/0,
                mb_print_p_loop/0, mb_print_after/0, mb_none_empty/0,
                mb_second_ok/0, mb_cut_keeps_n/0, mb_ok/1,
                mb_call_second/0, mb_call_all/0]),
         'output/js_wam_mixed_boundary_sel_caller').

printers([
    mb_print_none, mb_print_second, mb_print_all, mb_print_loop,
    mb_print_cut, mb_print_p_bag, mb_print_p_loop, mb_print_after
]).

bool_queries([mb_none_empty, mb_second_ok, mb_cut_keeps_n,
              mb_call_second, mb_call_all]).

setup_mixed_boundary :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    mixed_boundary_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Key, Exit, Out) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js', Key],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    atomics_to_string([Stdout, Stderr], Out).

answer_lines(Text, Lines) :-
    split_string(Text, "\n", " \t\r", Lines0),
    exclude([L]>>(L == "" ; L == "true" ; L == "false"), Lines0, Lines1),
    exclude(is_reg_dump, Lines1, Lines).

is_reg_dump(Line) :-
    split_string(Line, " ", "", [Reg|_]),
    string_concat("A", _, Reg),
    sub_string(Line, _, _, _, " = ").

swi_printer_stdout(Pred, Stdout) :-
    with_output_to(string(Stdout),
        (   call(user:Pred)
        ->  true
        ;   true
        )).

parse_answer_terms([], []).
parse_answer_terms([Line|Lines], [Term|Terms]) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, []),
    parse_answer_terms(Lines, Terms).

check_printer_mode(Mode, Pred) :-
    swi_printer_stdout(Pred, SwiOut),
    answer_lines(SwiOut, SwiLines),
    parse_answer_terms(SwiLines, SwiTerms),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, KeyStr, Exit, JsOut),
    answer_lines(JsOut, JsLines),
    parse_answer_terms(JsLines, JsTerms),
    assertion(JsTerms == SwiTerms),
    assertion(Exit =:= 0).

check_bool_mode(Mode, Pred) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, KeyStr, Exit, JsOut),
    (   sub_string(JsOut, _, _, _, "true")
    ->  Js = true
    ;   Js = false
    ),
    assertion(Js == Swi),
    (   Swi == true
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1)
    ).

test_wam_javascript_mixed_boundary :-
    run_tests(js_wam_mixed_boundary).

:- begin_tests(js_wam_mixed_boundary).

test(callees_lower_as_clause_chain) :-
    compile_predicate_to_wam_text(user:mb_c/2, [], WamC),
    wam_javascript_lowerable(user:mb_c/2, WamC, ReasonC),
    assertion(ReasonC == clause_chain),
    compile_predicate_to_wam_text(user:mb_p/2, [], WamP),
    wam_javascript_lowerable(user:mb_p/2, WamP, ReasonP),
    assertion(ReasonP == clause_chain).

test(compile_all_modes, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(printers_match_swi, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_wrappers_match_swi, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(swi_expected_answers) :-
    swi_printer_stdout(mb_print_none, NoneOut),
    answer_lines(NoneOut, NoneLines),
    assertion(NoneLines == ["[]"]),
    swi_printer_stdout(mb_print_second, SecondOut),
    answer_lines(SecondOut, SecondLines),
    assertion(SecondLines == ["[2]"]),
    swi_printer_stdout(mb_print_cut, CutOut),
    answer_lines(CutOut, CutLines),
    assertion(CutLines == ["2"]),
    swi_printer_stdout(mb_print_p_bag, BagOut),
    answer_lines(BagOut, BagLines),
    parse_answer_terms(BagLines, BagTerms),
    assertion(BagTerms == [[2, 3]]),
    assertion(mb_none_empty),
    assertion(mb_second_ok),
    assertion(mb_cut_keeps_n),
    assertion(mb_call_second),
    assertion(mb_call_all).

:- end_tests(js_wam_mixed_boundary).

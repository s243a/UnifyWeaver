% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Retry enumeration for the JavaScript WAM: the full ordered solution
% list, including a duplicate, after a nested call and a failing branch.
% Compared with SWI-Prolog.  A boolean wrapper only reports success or
% failure; this test prints every answer in encounter order.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_retry_enum.pl

:- module(test_wam_javascript_retry_enum, [test_wam_javascript_retry_enum/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

% Same clauses are asserted into user: (SWI oracle) and compiled to JS.
%
%   js_retry_item(a). js_retry_item(b). js_retry_item(a).   % duplicate
%   js_retry_keep(a). js_retry_keep(b).
%   js_retry_nested(X) :- js_retry_item(X), js_retry_keep(X).
%   js_retry_fail_branch(X) :- js_retry_nested(X), fail.
%   js_retry_enum(X) :- js_retry_fail_branch(X).
%   js_retry_enum(X) :- js_retry_nested(X).
%
% js_retry_enum/1 must yield a, b, a.  The first clause is a nested call
% whose solutions are discarded by fail; retry then takes the second
% clause and enumerates the nested call again.

:- dynamic user:js_retry_item/1.
:- dynamic user:js_retry_keep/1.
:- dynamic user:js_retry_nested/1.
:- dynamic user:js_retry_fail_branch/1.
:- dynamic user:js_retry_enum/1.
:- dynamic user:js_retry_print/0.

retry_preds([
    user:js_retry_item/1,
    user:js_retry_keep/1,
    user:js_retry_nested/1,
    user:js_retry_fail_branch/1,
    user:js_retry_enum/1,
    user:js_retry_print/0
]).

install_retry_program :-
    retractall(user:js_retry_item(_)),
    retractall(user:js_retry_keep(_)),
    retractall(user:js_retry_nested(_)),
    retractall(user:js_retry_fail_branch(_)),
    retractall(user:js_retry_enum(_)),
    retractall(user:js_retry_print),
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_item(b)),
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_keep(a)),
    assertz(user:js_retry_keep(b)),
    assertz((user:js_retry_nested(X) :-
        user:js_retry_item(X),
        user:js_retry_keep(X))),
    assertz((user:js_retry_fail_branch(X) :-
        user:js_retry_nested(X),
        fail)),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_fail_branch(X))),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_nested(X))),
    assertz((user:js_retry_print :-
        user:js_retry_enum(X),
        write(X),
        nl,
        fail)),
    assertz(user:js_retry_print).

swi_retry_stdout(Stdout) :-
    with_output_to(string(Stdout),
        forall(user:js_retry_enum(X),
               (write(X), nl))).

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

test_wam_javascript_retry_enum :-
    run_tests(js_wam_retry_enum).

:- begin_tests(js_wam_retry_enum).

test(ordered_answers_after_nested_fail_and_retry, [setup(install_retry_program)]) :-
    swi_retry_stdout(SwiOut),
    answer_lines(SwiOut, SwiLines),
    assertion(SwiLines == ["a", "b", "a"]),
    Dir = 'output/js_wam_retry_enum',
    make_directory_path(Dir),
    retry_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(interpreter)], Dir),
    run_node(Dir, 'js_retry_print/0', Exit, JsOut),
    answer_lines(JsOut, JsLines),
    assertion(JsLines == SwiLines),
    assertion(JsLines == ["a", "b", "a"]),
    % The printer fails after the last write, then the second clause of
    % js_retry_print/0 succeeds, so Node exits 0 with trailing `true`.
    assertion(Exit =:= 0),
    assertion(sub_string(JsOut, _, _, _, "true")).

:- end_tests(js_wam_retry_enum).

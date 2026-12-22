% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Static is/2 and >/2 coverage for the JavaScript WAM interpreter.
% Ordered answers are compared with SWI-Prolog. A test-only Node probe
% inspects resolved BuiltinCall instructions and the paths actually
% executed: static is/2 and >/2 must use the specialized handlers, and
% runtime-constructed call(G) of is and > must use the generic path.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_static_arith.pl

:- module(test_wam_javascript_static_arith, [test_wam_javascript_static_arith/0]).

:- use_module(library(plunit)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(http/json)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- dynamic user:js_is_bind/1.
:- dynamic user:js_is_mismatch/0.
:- dynamic user:js_gt_item/1.
:- dynamic user:js_gt_backtrack/1.
:- dynamic user:js_static_arith_print/0.
:- dynamic user:js_dyn_is_bind/1.
:- dynamic user:js_dyn_is_mismatch/0.
:- dynamic user:js_dyn_gt_true/0.
:- dynamic user:js_dyn_gt_item/1.
:- dynamic user:js_dyn_gt_backtrack/1.
:- dynamic user:js_dyn_arith_print/0.

arith_preds([
    user:js_is_bind/1,
    user:js_is_mismatch/0,
    user:js_gt_item/1,
    user:js_gt_backtrack/1,
    user:js_static_arith_print/0,
    user:js_dyn_is_bind/1,
    user:js_dyn_is_mismatch/0,
    user:js_dyn_gt_true/0,
    user:js_dyn_gt_item/1,
    user:js_dyn_gt_backtrack/1,
    user:js_dyn_arith_print/0
]).

install_arith_program :-
    retractall(user:js_is_bind(_)),
    retractall(user:js_is_mismatch),
    retractall(user:js_gt_item(_)),
    retractall(user:js_gt_backtrack(_)),
    retractall(user:js_static_arith_print),
    retractall(user:js_dyn_is_bind(_)),
    retractall(user:js_dyn_is_mismatch),
    retractall(user:js_dyn_gt_true),
    retractall(user:js_dyn_gt_item(_)),
    retractall(user:js_dyn_gt_backtrack(_)),
    retractall(user:js_dyn_arith_print),
    % (a) successful is/2 binding
    assertz((user:js_is_bind(R) :-
        R is 2 + 3)),
    % (b) bound-result mismatch on is/2
    assertz((user:js_is_mismatch :-
        4 is 2 + 3)),
    % (c) false >/2 must backtrack to the next item
    assertz(user:js_gt_item(1)),
    assertz(user:js_gt_item(3)),
    assertz(user:js_gt_item(2)),
    assertz((user:js_gt_backtrack(X) :-
        user:js_gt_item(X),
        X > 1)),
    assertz((user:js_static_arith_print :-
        user:js_is_bind(R),
        write('bind-'), write(R), nl,
        fail)),
    assertz((user:js_static_arith_print :-
        user:js_is_mismatch,
        write('mismatch-true'), nl,
        fail)),
    assertz((user:js_static_arith_print :-
        write('mismatch-fail'), nl,
        fail)),
    assertz((user:js_static_arith_print :-
        user:js_gt_backtrack(X),
        write('gt-'), write(X), nl,
        fail)),
    assertz(user:js_static_arith_print),
    % Runtime-constructed call(G) of is and of >.
    assertz((user:js_dyn_is_bind(R) :-
        G =.. [is, R, 2 + 3],
        call(G))),
    assertz((user:js_dyn_is_mismatch :-
        G =.. [is, 4, 2 + 3],
        call(G))),
    assertz((user:js_dyn_gt_true :-
        G =.. ['>', 3, 1],
        call(G))),
    assertz(user:js_dyn_gt_item(1)),
    assertz(user:js_dyn_gt_item(3)),
    assertz(user:js_dyn_gt_item(2)),
    assertz((user:js_dyn_gt_backtrack(X) :-
        user:js_dyn_gt_item(X),
        G =.. ['>', X, 1],
        call(G))),
    assertz((user:js_dyn_arith_print :-
        user:js_dyn_is_bind(R),
        write('dyn-is-bind-'), write(R), nl,
        fail)),
    assertz((user:js_dyn_arith_print :-
        user:js_dyn_is_mismatch,
        write('dyn-is-mismatch-true'), nl,
        fail)),
    assertz((user:js_dyn_arith_print :-
        write('dyn-is-mismatch-fail'), nl,
        fail)),
    assertz((user:js_dyn_arith_print :-
        user:js_dyn_gt_true,
        write('dyn-gt-true'), nl,
        fail)),
    assertz((user:js_dyn_arith_print :-
        user:js_dyn_gt_backtrack(X),
        write('dyn-gt-'), write(X), nl,
        fail)),
    assertz(user:js_dyn_arith_print).

swi_arith_stdout(Stdout) :-
    with_output_to(string(Stdout),
        (   forall(user:js_is_bind(R),
                   (write('bind-'), write(R), nl)),
            (   user:js_is_mismatch
            ->  write('mismatch-true'), nl
            ;   write('mismatch-fail'), nl
            ),
            forall(user:js_gt_backtrack(X),
                   (write('gt-'), write(X), nl))
        )).

swi_dyn_stdout(Stdout) :-
    with_output_to(string(Stdout),
        (   forall(user:js_dyn_is_bind(R),
                   (write('dyn-is-bind-'), write(R), nl)),
            (   user:js_dyn_is_mismatch
            ->  write('dyn-is-mismatch-true'), nl
            ;   write('dyn-is-mismatch-fail'), nl
            ),
            (   user:js_dyn_gt_true
            ->  write('dyn-gt-true'), nl
            ;   true
            ),
            forall(user:js_dyn_gt_backtrack(X),
                   (write('dyn-gt-'), write(X), nl))
        )).

run_node(Dir, Key, Exit, Out) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js', Key],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    atomics_to_string([Stdout, Stderr], Out).

run_probe(Dir, Exit, Out) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node),
        ['tests/js_wam_static_arith_probe.js', JsDir,
         'js_static_arith_print/0', 'js_dyn_arith_print/0'],
        [cwd('.'), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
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

read_generated_js(Dir, Text) :-
    directory_file_path(Dir, 'js', JsDir),
    directory_file_path(JsDir, 'generated_program.js', Path),
    read_file_to_string(Path, Text, []).

json_answers(Json, Key, Answers) :-
    get_dict(Key, Json, Obj),
    get_dict(answers, Obj, Answers).

test_wam_javascript_static_arith :-
    run_tests(js_wam_static_arith).

:- begin_tests(js_wam_static_arith).

test(is_bind_mismatch_and_gt_backtrack, [setup(install_arith_program)]) :-
    swi_arith_stdout(SwiOut),
    answer_lines(SwiOut, SwiLines),
    assertion(SwiLines == ["bind-5", "mismatch-fail", "gt-3", "gt-2"]),
    compile_predicate_to_wam_text(js_is_bind/1,
        [ite_use_y_level(true), inline_bagof_setof(true)], IsWam),
    assertion(sub_string(IsWam, _, _, _, "builtin_call is/2")),
    compile_predicate_to_wam_text(js_is_mismatch/0,
        [ite_use_y_level(true), inline_bagof_setof(true)], MisWam),
    assertion(sub_string(MisWam, _, _, _, "builtin_call is/2")),
    compile_predicate_to_wam_text(js_gt_backtrack/1,
        [ite_use_y_level(true), inline_bagof_setof(true)], GtWam),
    assertion(sub_string(GtWam, _, _, _, "builtin_call >/2")),
    Dir = 'output/js_wam_static_arith',
    make_directory_path(Dir),
    arith_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(interpreter)], Dir),
    read_generated_js(Dir, Code),
    assertion(sub_string(Code, _, _, _, 'I.BuiltinCall("is/2", 2)')),
    assertion(sub_string(Code, _, _, _, 'I.BuiltinCall(">/2", 2)')),
    run_node(Dir, 'js_static_arith_print/0', Exit, JsOut),
    answer_lines(JsOut, JsLines),
    assertion(JsLines == SwiLines),
    assertion(JsLines == ["bind-5", "mismatch-fail", "gt-3", "gt-2"]),
    assertion(Exit =:= 0),
    assertion(sub_string(JsOut, _, _, _, "true")).

test(specialized_path_and_dynamic_call, [setup(install_arith_program)]) :-
    swi_arith_stdout(SwiStaticOut),
    answer_lines(SwiStaticOut, SwiStaticLines),
    swi_dyn_stdout(SwiDynOut),
    answer_lines(SwiDynOut, SwiDynLines),
    assertion(SwiStaticLines == ["bind-5", "mismatch-fail", "gt-3", "gt-2"]),
    assertion(SwiDynLines == ["dyn-is-bind-5", "dyn-is-mismatch-fail",
                              "dyn-gt-true", "dyn-gt-3", "dyn-gt-2"]),
    compile_predicate_to_wam_text(js_dyn_is_bind/1,
        [ite_use_y_level(true), inline_bagof_setof(true)], DynIsWam),
    assertion(sub_string(DynIsWam, _, _, _, "builtin_call =../2")),
    assertion(sub_string(DynIsWam, _, _, _, "call/1")),
    assertion(\+ sub_string(DynIsWam, _, _, _, "builtin_call is/2")),
    compile_predicate_to_wam_text(js_dyn_gt_backtrack/1,
        [ite_use_y_level(true), inline_bagof_setof(true)], DynGtWam),
    assertion(sub_string(DynGtWam, _, _, _, "builtin_call =../2")),
    assertion(sub_string(DynGtWam, _, _, _, "call/1")),
    assertion(\+ sub_string(DynGtWam, _, _, _, "builtin_call >/2")),
    Dir = 'output/js_wam_static_arith_probe',
    make_directory_path(Dir),
    arith_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(interpreter)], Dir),
    run_node(Dir, 'js_dyn_arith_print/0', DynExit, DynOut),
    answer_lines(DynOut, DynLines),
    assertion(DynExit =:= 0),
    assertion(DynLines == SwiDynLines),
    run_probe(Dir, ProbeExit, ProbeOut),
    assertion(ProbeExit =:= 0),
    atom_string(ProbeAtom, ProbeOut),
    atom_json_dict(ProbeAtom, Probe, []),
    json_answers(Probe, static, StaticAnswers),
    json_answers(Probe, dynamic, DynAnswers),
    assertion(StaticAnswers == SwiStaticLines),
    assertion(DynAnswers == SwiDynLines),
    get_dict(inspect, Probe, Inspect),
    assertion(Inspect.specialized_is2 >= 1),
    assertion(Inspect.specialized_gt2 >= 1),
    assertion(Inspect.unspecialized_is2 =:= 0),
    assertion(Inspect.unspecialized_gt2 =:= 0),
    get_dict(static, Probe, StaticObj),
    get_dict(counts, StaticObj, StaticCounts),
    assertion(StaticCounts.specialized_is2 >= 1),
    assertion(StaticCounts.specialized_gt2 >= 1),
    assertion(StaticCounts.generic_is2 =:= 0),
    assertion(StaticCounts.generic_gt2 =:= 0),
    get_dict(dynamic, Probe, DynObj),
    get_dict(counts, DynObj, DynCounts),
    assertion(DynCounts.specialized_is2 =:= 0),
    assertion(DynCounts.specialized_gt2 =:= 0),
    assertion(DynCounts.generic_is2 >= 1),
    assertion(DynCounts.generic_gt2 >= 1),
    assertion(DynCounts.generic_call1 >= 1).

:- end_tests(js_wam_static_arith).

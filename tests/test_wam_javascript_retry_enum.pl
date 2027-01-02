% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Retry enumeration for the JavaScript WAM: the full ordered solution
% list, including a duplicate, after a nested call and a failing branch.
% Compared with SWI-Prolog.  A boolean wrapper only reports success or
% failure; this test prints every answer in encounter order.
%
% Mixed-dispatch coverage compiles the same retry shape with
% emit_mode(mixed([helper...])): the caller stays interpreted, a Y
% value stays live across a lowered helper and a retry, and the
% generated program must contain the helper's lowered function.
%
% Direct choice-point coverage saves a Y slot, a failing helper
% overwrites that slot, then backtracking restores Y. The helper fails
% before proceed, so Call y_save is not popped. The mixed-dispatch case
% can hide a missing choice-point Y restore because Call y_save still
% restores the caller Y after a successful helper return.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_retry_enum.pl

:- module(test_wam_javascript_retry_enum, [test_wam_javascript_retry_enum/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_explain_lower/3]).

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

% Mixed dispatch: interpreted caller keeps Marker in Y across a retrying
% enum and a lowered helper.  js_mix_item/1 yields a, b, a.
:- dynamic user:js_mix_tag/1.
:- dynamic user:js_mix_helper/1.
:- dynamic user:js_mix_item/1.
:- dynamic user:js_mix_fail_branch/1.
:- dynamic user:js_mix_enum/1.
:- dynamic user:js_mix_print/0.

mix_preds([
    user:js_mix_tag/1,
    user:js_mix_helper/1,
    user:js_mix_item/1,
    user:js_mix_fail_branch/1,
    user:js_mix_enum/1,
    user:js_mix_print/0
]).

install_mix_program :-
    retractall(user:js_mix_tag(_)),
    retractall(user:js_mix_helper(_)),
    retractall(user:js_mix_item(_)),
    retractall(user:js_mix_fail_branch(_)),
    retractall(user:js_mix_enum(_)),
    retractall(user:js_mix_print),
    assertz(user:js_mix_tag(kept)),
    % Helper writes its own Y (Scratch) so a missing Y restore clobbers
    % the caller's live Marker.
    assertz((user:js_mix_helper(M) :-
        Scratch = overwritten,
        user:js_mix_tag(M),
        Scratch == overwritten)),
    assertz(user:js_mix_item(a)),
    assertz(user:js_mix_item(b)),
    assertz(user:js_mix_item(a)),
    assertz((user:js_mix_fail_branch(_X) :-
        user:js_mix_item(_),
        fail)),
    assertz((user:js_mix_enum(X) :-
        user:js_mix_fail_branch(X))),
    assertz((user:js_mix_enum(X) :-
        user:js_mix_item(X))),
    assertz((user:js_mix_print :-
        Marker = kept,
        user:js_mix_enum(X),
        user:js_mix_helper(Marker),
        write(X), write('-'), write(Marker), nl,
        fail)),
    assertz(user:js_mix_print).

swi_mix_stdout(Stdout) :-
    with_output_to(string(Stdout),
        forall(user:js_mix_enum(X),
               ( Marker = kept,
                 user:js_mix_helper(Marker),
                 write(X), write('-'), write(Marker), nl ))).

read_generated_js(Dir, Text) :-
    directory_file_path(Dir, 'js', JsDir),
    directory_file_path(JsDir, 'generated_program.js', Path),
    read_file_to_string(Path, Text, []).

test(mixed_dispatch_live_y_across_lowered_helper_and_retry,
     [setup(install_mix_program)]) :-
    swi_mix_stdout(SwiOut),
    answer_lines(SwiOut, SwiLines),
    assertion(SwiLines == ["a-kept", "b-kept", "a-kept"]),
    % Caller Y is live across the helper: WAM stores Marker in Y2, then
    % retries js_mix_enum/1, then calls js_mix_helper/1, then reads Y2.
    compile_predicate_to_wam_text(js_mix_print/0,
        [ite_use_y_level(true), inline_bagof_setof(true)], PrintWam),
    assertion(sub_string(PrintWam, _, _, _, "put_variable Y2")),
    assertion(sub_string(PrintWam, _, _, _, "call js_mix_enum/1")),
    assertion(sub_string(PrintWam, _, _, _, "call js_mix_helper/1")),
    assertion(sub_string(PrintWam, _, _, _, "put_value Y2")),
    compile_predicate_to_wam_text(js_mix_helper/1,
        [ite_use_y_level(true), inline_bagof_setof(true)], HelperWam),
    wam_javascript_explain_lower(user:js_mix_helper/1, HelperWam, lower(_)),
    assertion(sub_string(HelperWam, _, _, _, "allocate")),
    compile_predicate_to_wam_text(js_mix_print/0,
        [ite_use_y_level(true), inline_bagof_setof(true)], PrintWam2),
    wam_javascript_explain_lower(user:js_mix_print/0, PrintWam2, fallback(_)),
    Dir = 'output/js_wam_retry_mixed',
    make_directory_path(Dir),
    mix_preds(Preds),
    write_wam_javascript_project(
        Preds, [emit_mode(mixed([js_mix_helper/1, js_mix_tag/1]))], Dir),
    read_generated_js(Dir, Code),
    % Observable lowering: the helper is a JS function and is registered
    % on lowered_dispatch.  The enumerating caller stays interpreted.
    assertion(sub_string(Code, _, _, _, "function lowered_js_mix_helper_1")),
    assertion(sub_string(Code, _, _, _,
        "lowered_dispatch[\"js_mix_helper/1\"]")),
    assertion(\+ sub_string(Code, _, _, _, "function lowered_js_mix_print_0")),
    assertion(\+ sub_string(Code, _, _, _, "function lowered_js_mix_enum_1")),
    assertion(\+ sub_string(Code, _, _, _, "function lowered_js_mix_item_1")),
    % Interpreted caller wrapper vs lowered helper wrapper.
    assertion(sub_string(Code, _, _, _,
        "function js_mix_print() {\n  return Runtime.run_predicate(shared_program")),
    directory_file_path(Dir, 'js', MixDir),
    process_create(path(node),
        ['-e', 'const M=require("./generated_program.js"); if (M.js_mix_print() !== true) process.exit(1);'],
        [cwd(MixDir), stdout(pipe(MO)), stderr(pipe(ME)), process(MPid)]),
    read_string(MO, _, _),
    read_string(ME, _, MErr),
    close(MO), close(ME),
    process_wait(MPid, exit(MExit)),
    assertion(MExit =:= 0),
    assertion(MErr == ""),
    run_node(Dir, 'js_mix_print/0', Exit, JsOut),
    answer_lines(JsOut, JsLines),
    assertion(JsLines == SwiLines),
    assertion(JsLines == ["a-kept", "b-kept", "a-kept"]),
    assertion(Exit =:= 0),
    assertion(sub_string(JsOut, _, _, _, "true")).

% Direct choice point: save Marker in Y, call a helper that overwrites
% Y and fails, then backtrack and read Marker. The helper does not
% proceed, so Call y_save is not popped. Ordered answers include a
% duplicate. Mixed dispatch can hide a missing choice-point Y restore
% because Call y_save restores the caller Y after the helper returns.
:- dynamic user:js_cp_y_clobber/0.
:- dynamic user:js_cp_y_print/0.

cp_y_preds([
    user:js_cp_y_clobber/0,
    user:js_cp_y_print/0
]).

install_cp_y_program :-
    retractall(user:js_cp_y_clobber),
    retractall(user:js_cp_y_print),
    assertz((user:js_cp_y_clobber :-
        Scratch = overwritten,
        Scratch == overwritten,
        fail)),
    assertz((user:js_cp_y_print :-
        Marker = kept,
        (   user:js_cp_y_clobber
        ;   write('a-'), write(Marker), nl, fail
        ;   write('b-'), write(Marker), nl, fail
        ;   write('a-'), write(Marker), nl, fail
        ;   true
        ))),
    assertz(user:js_cp_y_print).

swi_cp_y_stdout(Stdout) :-
    with_output_to(string(Stdout),
        (   Marker = kept,
            (   user:js_cp_y_clobber
            ;   write('a-'), write(Marker), nl, fail
            ;   write('b-'), write(Marker), nl, fail
            ;   write('a-'), write(Marker), nl, fail
            ;   true
            )
        )).

test(choice_point_y_save_overwrite_then_backtrack,
     [setup(install_cp_y_program)]) :-
    swi_cp_y_stdout(SwiOut),
    answer_lines(SwiOut, SwiLines),
    assertion(SwiLines == ["a-kept", "b-kept", "a-kept"]),
    compile_predicate_to_wam_text(js_cp_y_print/0,
        [ite_use_y_level(true), inline_bagof_setof(true)], PrintWam),
    assertion(sub_string(PrintWam, _, _, _, "allocate")),
    assertion(sub_string(PrintWam, _, _, _, "put_variable Y")),
    assertion(sub_string(PrintWam, _, _, _, "try_me_else")),
    assertion(sub_string(PrintWam, _, _, _, "call js_cp_y_clobber/0")),
    assertion(sub_string(PrintWam, _, _, _, "put_value Y")),
    compile_predicate_to_wam_text(js_cp_y_clobber/0,
        [ite_use_y_level(true), inline_bagof_setof(true)], ClobberWam),
    assertion(sub_string(ClobberWam, _, _, _, "allocate")),
    assertion(sub_string(ClobberWam, _, _, _, "put_variable Y")),
    assertion(sub_string(ClobberWam, _, _, _, "fail")),
    Dir = 'output/js_wam_retry_cp_y',
    make_directory_path(Dir),
    cp_y_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(interpreter)], Dir),
    run_node(Dir, 'js_cp_y_print/0', Exit, JsOut),
    answer_lines(JsOut, JsLines),
    assertion(JsLines == SwiLines),
    assertion(JsLines == ["a-kept", "b-kept", "a-kept"]),
    assertion(Exit =:= 0),
    assertion(sub_string(JsOut, _, _, _, "true")).

:- end_tests(js_wam_retry_enum).

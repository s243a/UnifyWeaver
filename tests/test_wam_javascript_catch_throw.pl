% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% JavaScript WAM catch/3 and throw/1. throw/1 copies the ball before
% unwind. catch/3 restores the machine, unifies the catcher with that
% copy, and runs the recovery. Checks use ==/2, \==/2, var/1 and
% unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_catch_throw.pl

:- module(test_wam_javascript_catch_throw,
          [test_wam_javascript_catch_throw/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic modes_ready/0.
:- dynamic user:cx_help/1.
:- dynamic user:cx_throw_atom/0.
:- dynamic user:cx_throw_struct/1.
:- dynamic user:cx_hda_thr/1.
:- dynamic user:cx_atom/0.
:- dynamic user:cx_struct/0.
:- dynamic user:cx_nested/0.
:- dynamic user:cx_list/0.
:- dynamic user:cx_bind/0.
:- dynamic user:cx_roll/0.
:- dynamic user:cx_pre/0.
:- dynamic user:cx_share/0.
:- dynamic user:cx_distinct/0.
:- dynamic user:cx_alias/0.
:- dynamic user:cx_alias_bound/0.
:- dynamic user:cx_mismatch/0.
:- dynamic user:cx_rethrow/0.
:- dynamic user:cx_rethrow_inner/0.
:- dynamic user:cx_recfail/0.
:- dynamic user:cx_recfail_bind/0.
:- dynamic user:cx_meta/0.
:- dynamic user:cx_goal_ok/0.
:- dynamic user:cx_goal_fail/0.
:- dynamic user:cx_naf/0.
:- dynamic user:cx_wrap_low/0.
:- dynamic user:cx_cross/0.
:- dynamic user:cx_inh/0.
:- dynamic user:cx_after_fail/1.
:- dynamic user:cx_miss/0.
:- dynamic user:cx_wrong_id/0.
:- dynamic user:cx_redo_first/0.
:- dynamic user:cx_redo_all/0.

user:cx_help(ok).
user:cx_throw_atom :- throw(ball).
user:cx_throw_struct(e(X)) :- X = 1, throw(e(X)).
user:cx_hda_thr(e(X)) :- X = 1, throw(e(X)).

user:cx_atom :- catch(throw(ball), ball, true).
user:cx_struct :- catch(user:cx_throw_struct(_), E, true), E == e(1).
user:cx_nested :- catch(throw(f(g(1), [a, b])), f(g(1), [a, b]), true).
user:cx_list :-
    catch(throw([A, A, _]), [P, Q, R],
          ( P == Q, P \== R, var(P), var(R) )).
user:cx_bind :-
    catch(user:cx_throw_struct(_), E, true),
    E == e(1),
    E \== e(_).
user:cx_roll :-
    catch((Y = made, throw(e(Y))), e(V), true),
    V == made,
    var(Y).
user:cx_pre :-
    Y = kept,
    catch(throw(ball), ball, true),
    Y == kept.
user:cx_share :- catch(throw(e(A, A)), e(P, Q), P == Q).
user:cx_distinct :-
    catch(throw(e(_, _)), e(P, Q), ( P \== Q, var(P), var(Q) )).
user:cx_alias :-
    catch(throw(e(V)), E, true),
    E = e(Inside),
    var(V), var(Inside), V \== Inside,
    V = bound,
    var(Inside),
    Inside = other,
    V == bound.
user:cx_alias_bound :-
    catch(throw(e(bound)), e(Inside), true),
    Inside == bound.
user:cx_mismatch :- catch(catch(throw(outer), inner, fail), outer, true).
user:cx_rethrow :- catch(catch(throw(a), a, throw(b)), b, true).
user:cx_rethrow_inner :-
    catch(( catch(throw(a), C, throw(b)), C == a ), b, var(C)).
user:cx_recfail :- \+ catch(throw(a), a, fail).
user:cx_recfail_bind :-
    \+ catch(throw(a), C, ( C = a, fail )),
    var(C).
user:cx_meta :-
    call(user:cx_help(X)),
    X == ok,
    call(catch(throw(ball), ball, true)),
    call(user:cx_help(Y)),
    Y == ok.
user:cx_goal_ok :- catch(Y = kept, _, fail), Y == kept.
user:cx_after_fail(Y) :- catch((Y = made, fail), _, true).
user:cx_goal_fail :-
    \+ user:cx_after_fail(_),
    \+ user:cx_after_fail(made).
user:cx_naf :-
    catch(throw(ball), ball, true),
    catch((\+ catch(throw(ball), other, true)), ball, true).
user:cx_wrap_low :-
    catch(user:cx_throw_atom, ball, user:cx_help(X)),
    X == ok.
user:cx_cross :-
    catch(user:cx_throw_struct(_), E, user:cx_help(X)),
    E == e(1),
    X == ok.
user:cx_inh :- catch(user:cx_hda_thr(_), E, true), E == e(1).
user:cx_miss :- catch(throw(ball), other, true).
user:cx_wrong_id :- catch(throw(e(1)), E, true), E == e(2).
user:cx_redo_first :-
    findall(X, catch(member(X, [1, 2]), _, true), L),
    L == [1].
user:cx_redo_all :-
    findall(X, catch(member(X, [1, 2]), _, true), L),
    L == [1, 2].

catch_preds([
    user:cx_help/1, user:cx_throw_atom/0, user:cx_throw_struct/1, user:cx_hda_thr/1,
    user:cx_atom/0, user:cx_struct/0, user:cx_nested/0, user:cx_list/0,
    user:cx_bind/0, user:cx_roll/0, user:cx_pre/0, user:cx_share/0,
    user:cx_distinct/0, user:cx_alias/0, user:cx_alias_bound/0,
    user:cx_mismatch/0, user:cx_rethrow/0, user:cx_rethrow_inner/0,
    user:cx_recfail/0, user:cx_recfail_bind/0, user:cx_meta/0,
    user:cx_goal_ok/0, user:cx_goal_fail/0, user:cx_naf/0,
    user:cx_wrap_low/0, user:cx_cross/0, user:cx_inh/0,
    user:cx_after_fail/1, user:cx_miss/0, user:cx_wrong_id/0,
    user:cx_redo_first/0, user:cx_redo_all/0
]).

sel_callee_preds([
    cx_throw_atom/0, cx_throw_struct/1, cx_hda_thr/1, cx_help/1
]).
sel_caller_preds([
    cx_atom/0, cx_struct/0, cx_wrap_low/0, cx_cross/0, cx_inh/0, cx_meta/0
]).

emit_modes([
    interpreter,
    functions,
    mixed,
    mixed(Callees),
    mixed(Callers)
]) :-
    sel_callee_preds(Callees),
    sel_caller_preds(Callers).

mode_dir(interpreter, 'output/js_wam_catch_interpreter').
mode_dir(functions, 'output/js_wam_catch_functions').
mode_dir(mixed, 'output/js_wam_catch_mixed').
mode_dir(mixed(Callees), 'output/js_wam_catch_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_catch_sel_caller') :-
    sel_caller_preds(Callers).

true_queries([
    cx_atom, cx_struct, cx_nested, cx_list, cx_bind, cx_roll, cx_pre,
    cx_share, cx_distinct, cx_alias, cx_alias_bound, cx_mismatch,
    cx_rethrow, cx_rethrow_inner, cx_recfail, cx_recfail_bind, cx_meta,
    cx_goal_ok, cx_goal_fail, cx_naf, cx_wrap_low, cx_cross, cx_inh
]).

false_queries([
    cx_wrong_id
]).

setup_catch_throw :-
    (   modes_ready
    ->  true
    ;   emit_modes(Modes),
        forall(member(Mode, Modes),
               ( mode_dir(Mode, Dir),
                 compile_mode(Mode, Dir)
               )),
        assertz(modes_ready)
    ).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    catch_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Args, Exit, Stdout, Stderr) :-
    run_node_env(Dir, Args, [], Exit, Stdout, Stderr).

run_node_env(Dir, Args, Env, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    (   memberchk('PATH'=_ , Env)
    ->  Env1 = Env
    ;   Env1 = ['PATH'=Path|Env]
    ),
    process_create(path(node), ['generated_program.js'|Args],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(Env1)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)).

stdout_lines(Text, Lines) :-
    split_string(Text, "\n", "", Raw),
    drop_trailing_empty(Raw, Lines).

drop_trailing_empty(Lines, Lines) :-
    (   Lines == []
    ->  true
    ;   last(Lines, Last),
        Last \== ""
    ),
    !.
drop_trailing_empty(Lines0, Lines) :-
    append(Lines, [""], Lines0).

cli_stdout_records(Stdout, Records, Result) :-
    stdout_lines(Stdout, Lines),
    (   append(Body, ["true"], Lines)
    ->  strip_cli_reg_dumps(Body, Records),
        Result = true
    ;   append(Records, ["false"], Lines)
    ->  Result = false
    ;   fail
    ).

strip_cli_reg_dumps(Lines, Records) :-
    reverse(Lines, Rev),
    strip_cli_reg_dumps_rev(Rev, RestRev),
    reverse(RestRev, Records).

strip_cli_reg_dumps_rev([Line|Lines], Rest) :-
    is_cli_reg_dump(Line),
    !,
    strip_cli_reg_dumps_rev(Lines, Rest).
strip_cli_reg_dumps_rev(Lines, Lines).

is_cli_reg_dump(Line) :-
    string_concat("A", Rest, Line),
    string_codes(Rest, Codes),
    take_digits(Codes, Digits, After),
    Digits \== [],
    After = [0' , 0'=, 0'  |_].

take_digits([C|Cs], [C|Ds], Rest) :-
    C >= 0'0, C =< 0'9,
    !,
    take_digits(Cs, Ds, Rest).
take_digits(Rest, [], Rest).

reject_stderr(Stderr) :-
    assertion(Stderr == "").

must_cli_stdout_records(Stdout, Records, Result) :-
    (   cli_stdout_records(Stdout, Records, Result)
    ->  true
    ;   format(atom(Msg), 'CLI stdout did not match the known trailer: ~q', [Stdout]),
        assertion(cli_stdout_trailer(Msg))
    ).

check_bool_mode(Mode, Pred) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, Records, Js),
    assertion(Records == []),
    assertion(Js == Swi),
    (   Swi == true
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ).

generated_program(Mode, Text) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js/generated_program.js', Path),
    read_file_to_string(Path, Text, []).

dispatch_lowered(Text, Key) :-
    format(atom(Needle), 'lowered_dispatch["~w"]', [Key]),
    sub_string(Text, _, _, _, Needle).

dispatch_of(Text, Key, Sel) :-
    (   dispatch_lowered(Text, Key)
    ->  Sel = lowered
    ;   Sel = interpreter
    ).

mode_lowers_thrower(interpreter, false).
mode_lowers_thrower(functions, true).
mode_lowers_thrower(mixed, true).
mode_lowers_thrower(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_thrower(mixed(Callers), false) :-
    sel_caller_preds(Callers).

mode_lowers_catcher(interpreter, false).
mode_lowers_catcher(functions, true).
mode_lowers_catcher(mixed, true).
mode_lowers_catcher(mixed(Callees), false) :-
    sel_callee_preds(Callees).
mode_lowers_catcher(mixed(Callers), true) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    dispatch_of(Text, 'cx_throw_atom/0', ThrowSel),
    dispatch_of(Text, 'cx_throw_struct/1', StructSel),
    dispatch_of(Text, 'cx_hda_thr/1', ThrSel),
    dispatch_of(Text, 'cx_help/1', HelpSel),
    dispatch_of(Text, 'cx_cross/0', CrossSel),
    dispatch_of(Text, 'cx_wrap_low/0', WrapSel),
    dispatch_of(Text, 'cx_meta/0', MetaSel),
    dispatch_of(Text, 'cx_redo_first/0', RedoSel),
    format('catch-throw mode ~w throw_atom=~w throw_struct=~w hda_thr=~w help=~w cross=~w wrap=~w meta=~w redo=~w~n',
           [Mode, ThrowSel, StructSel, ThrSel, HelpSel, CrossSel, WrapSel, MetaSel, RedoSel]),
    assertion(MetaSel == interpreter),
    assertion(RedoSel == interpreter),
    mode_lowers_thrower(Mode, ExpectThrow),
    mode_lowers_catcher(Mode, ExpectCatch),
    (   ExpectThrow == true
    ->  assertion(ThrowSel == lowered),
        assertion(StructSel == lowered),
        assertion(ThrSel == lowered),
        assertion(HelpSel == lowered)
    ;   assertion(ThrowSel == interpreter),
        assertion(StructSel == interpreter),
        assertion(ThrSel == interpreter),
        assertion(HelpSel == interpreter)
    ),
    (   ExpectCatch == true
    ->  assertion(CrossSel == lowered),
        assertion(WrapSel == lowered)
    ;   assertion(CrossSel == interpreter),
        assertion(WrapSel == interpreter)
    ).

profile_json(Stderr, Prof) :-
    split_string(Stderr, "\n", "\n", Lines),
    include(is_json_object_line, Lines, JsonLines),
    JsonLines = [Json|_],
    atom_json_dict(Json, Prof, []).

is_json_object_line(Line) :-
    string_concat("{", _, Line).

profile_calls(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    (   once((member(Row, Prof.predicates),
              row_pred_string(Row.pred, PredStr)))
    ->  Calls = Row.calls,
        (   Row.lowered == true
        ->  Lowered = true
        ;   Lowered = false
        )
    ;   assertion(profile_row_present(Pred))
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

profile_query(Dir, Key, Prof) :-
    profile_query_args(Dir, [Key], true, Prof).

profile_query_args(Dir, Args, Expect, Prof) :-
    run_node_env(Dir, Args, ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    (   Expect == true
    ->  assertion(Exit =:= 0),
        must_cli_stdout_records(Stdout, _Records, true)
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ),
    profile_json(Stderr, Prof).

expect_profile(Prof, Pred, ExpectLowered) :-
    profile_calls(Prof, Pred, Calls, Lowered),
    assertion(Calls > 0),
    (   ExpectLowered == true
    ->  assertion(Lowered == true)
    ;   assertion(Lowered == false)
    ).

:- begin_tests(js_wam_catch_throw).

test(swi_expected_catch_throw) :-
    true_queries(TruePreds),
    forall(member(Pred, TruePreds), assertion(once(user:Pred))),
    false_queries(FalsePreds),
    forall(member(Neg, FalsePreds), assertion(\+ user:Neg)),
    assertion(\+ user:cx_redo_first),
    assertion(once(user:cx_redo_all)),
    catch(( user:cx_miss -> SwiMiss = true ; SwiMiss = false ), Ball, SwiMiss = thrown(Ball)),
    assertion(SwiMiss == thrown(ball)).

test(compile_all_modes, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(boolean_probes_match_swi, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    true_queries(TruePreds),
    false_queries(FalsePreds),
    append(TruePreds, FalsePreds, Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(catch_redo_stays_first_solution, [setup(setup_catch_throw)]) :-
    assertion(once(user:cx_redo_all)),
    assertion(\+ user:cx_redo_first),
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node(Dir, ['cx_redo_first/0'], FirstExit, FirstOut, FirstErr),
             reject_stderr(FirstErr),
             assertion(FirstExit =:= 0),
             must_cli_stdout_records(FirstOut, [], true),
             run_node(Dir, ['cx_redo_all/0'], AllExit, AllOut, AllErr),
             reject_stderr(AllErr),
             assertion(AllExit =:= 1),
             assertion(AllOut == "false\n"),
             format('catch-throw redo mode ~w first=~w all=~w~n',
                    [Mode, FirstOut, AllOut])
           )).

% catch/3 invokes its goal through the meta path, so a profile of the
% catcher query records the catcher and not the thrower. Direct queries
% of the thrower and the helper record those predicates. A missing
% callee row on the catcher query is not evidence of interpretation.
test(profile_dispatch_crossings, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), profile_mode(Mode)),
    mode_dir(functions, FunDir),
    profile_query(FunDir, 'cx_meta/0', FunMetaProf),
    expect_profile(FunMetaProf, 'cx_meta/0', false),
    profile_calls(FunMetaProf, 'cx_meta/0', FunMetaCalls, FunMetaLowered),
    format('catch-throw functions meta profile meta_calls=~w meta_lowered=~w~n',
           [FunMetaCalls, FunMetaLowered]),
    !.

profile_mode(Mode) :-
    mode_dir(Mode, Dir),
    mode_lowers_thrower(Mode, ExpectThrow),
    mode_lowers_catcher(Mode, ExpectCatch),
    profile_query(Dir, 'cx_cross/0', CrossProf),
    expect_profile(CrossProf, 'cx_cross/0', ExpectCatch),
    profile_query_args(Dir, ['cx_throw_struct/1', '_'], false, ThrowProf),
    expect_profile(ThrowProf, 'cx_throw_struct/1', ExpectThrow),
    profile_query_args(Dir, ['cx_help/1', 'ok'], true, HelpProf),
    expect_profile(HelpProf, 'cx_help/1', ExpectThrow),
    profile_calls(CrossProf, 'cx_cross/0', CrossCalls, CrossLowered),
    profile_calls(ThrowProf, 'cx_throw_struct/1', ThrowCalls, ThrowLowered),
    profile_calls(HelpProf, 'cx_help/1', HelpCalls, HelpLowered),
    format('catch-throw profile mode ~w cross_calls=~w cross_lowered=~w throw_calls=~w throw_lowered=~w help_calls=~w help_lowered=~w~n',
           [Mode, CrossCalls, CrossLowered, ThrowCalls, ThrowLowered, HelpCalls, HelpLowered]).

test(uncaught_mismatch_returns_false, [setup(setup_catch_throw)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node(Dir, ['cx_miss/0'], Exit, Stdout, Stderr),
             reject_stderr(Stderr),
             assertion(Exit =:= 1),
             assertion(Stdout == "false\n"),
             format('catch-throw uncaught mismatch mode ~w exit=~w stdout=~q~n',
                    [Mode, Exit, Stdout])
           )).

:- end_tests(js_wam_catch_throw).

test_wam_javascript_catch_throw :-
    run_tests(js_wam_catch_throw).

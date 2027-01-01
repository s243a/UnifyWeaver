% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Runtime and metacalled forall/2 for the JavaScript WAM.
% Compiled forall/2 in a clause body is already inlined. These pins
% cover a forall/2 term that is only known at run time: call/1 of that
% term, a variable holding it, and catch/3 of it. Evaluation is
% \+ (Generator, \+ Test): it stops at the first counterexample, and a
% throw is not ordinary failure or vacuous success. Checks use ==/2,
% \==/2, var/1 and unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_forall_runtime.pl

:- module(test_wam_javascript_forall_runtime,
          [test_wam_javascript_forall_runtime/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic modes_ready/0.
:- dynamic user:fa_help/1.
:- dynamic user:fa_gen/1.
:- dynamic user:fa_num/1.
:- dynamic user:fa_pair/2.
:- dynamic user:fa_ce_or_throw/1.
:- dynamic user:fa_inf/1.
:- dynamic user:fa_empty/0.
:- dynamic user:fa_all/0.
:- dynamic user:fa_later_ce/0.
:- dynamic user:fa_multi_test/0.
:- dynamic user:fa_local/0.
:- dynamic user:fa_outer_cp/0.
:- dynamic user:fa_cut_gen/0.
:- dynamic user:fa_cut_test/0.
:- dynamic user:fa_var/0.
:- dynamic user:fa_direct/0.
:- dynamic user:fa_tail/0.
:- dynamic user:fa_findall/0.
:- dynamic user:fa_bagof/0.
:- dynamic user:fa_catch_true/0.
:- dynamic user:fa_catch_gen/0.
:- dynamic user:fa_catch_test/0.
:- dynamic user:fa_late_gen/0.
:- dynamic user:fa_late_test/0.
:- dynamic user:fa_skip_throw/0.
:- dynamic user:fa_nested_catch/0.
:- dynamic user:fa_rec_redo/0.
:- dynamic user:fa_compiled/0.
:- dynamic user:fa_vacuous_throw/0.
:- dynamic user:fa_inf_stop/0.
:- dynamic user:fa_dispatch/0.
:- dynamic user:fa_catch_dispatch/0.
:- dynamic user:fa_goal_throw/1.
:- dynamic user:fa_bind_test/0.
:- dynamic user:fa_vacuous_unbound/0.
:- dynamic user:fa_err_unbound_gen/0.
:- dynamic user:fa_err_int_gen/0.
:- dynamic user:fa_err_unbound_test/0.
:- dynamic user:fa_err_int_test/0.
:- dynamic user:fa_err_direct_unbound_gen/0.
:- dynamic user:fa_err_direct_int_gen/0.
:- dynamic user:fa_err_direct_unbound_test/0.
:- dynamic user:fa_err_direct_int_test/0.
:- dynamic user:fa_cut_gen_disc/0.
:- dynamic user:fa_cut_test_disc/0.
:- dynamic user:fa_cut_gen_outer/0.
:- dynamic user:fa_cut_test_outer/0.
:- dynamic user:fa_multi_answer/0.
:- dynamic user:fa_first_throw/0.
:- dynamic user:fa_err_float_gen/0.
:- dynamic user:fa_err_string_gen/0.
:- dynamic user:fa_unknown_gen/0.
:- dynamic user:fa_unknown_test/0.
:- dynamic user:fa_nested_int_test/0.
:- dynamic user:fa_nested_unbound_test/0.
:- dynamic user:fa_list_gen/0.

user:fa_help(1).
user:fa_help(2).
user:fa_help(3).
user:fa_gen(X) :-
    user:fa_help(X).
user:fa_num(1).
user:fa_num(2).
user:fa_num(3).
user:fa_pair(a, 1).
user:fa_pair(b, 2).
user:fa_ce_or_throw(1) :- !, fail.
user:fa_ce_or_throw(_) :- throw(late).
user:fa_inf(1).
user:fa_inf(N) :-
    user:fa_inf(M),
    N is M+1.
user:fa_goal_throw(g) :- throw(g).

user:fa_empty :-
    call(forall(fail, true)).
user:fa_all :-
    call(forall(member(_, [1, 2, 3]), true)).
user:fa_later_ce :-
    \+ call(forall(member(X, [1, 2, 3]), X < 3)),
    call(forall(member(X, [1, 2]), X < 3)).
user:fa_multi_test :-
    call(forall(member(X, [1, 2]), member(X, [1, 2, 3]))).
user:fa_local :-
    Y = keep,
    call(forall(member(Z, [1, 2]), Z > 0)),
    Y == keep,
    var(Z).
user:fa_outer_cp :-
    findall(Y, ( member(Y, [a, b]),
                 call(forall(member(Z, [1]), Z == 1))
               ), L),
    L == [a, b].
user:fa_cut_gen :-
    findall(Y, ( member(Y, [a, b]),
                 call(forall((member(_, [1, 2]), !), true))
               ), L),
    L == [a, b].
user:fa_cut_test :-
    findall(Y, ( member(Y, [a, b]),
                 call(forall(member(Z, [1]), (Z == 1, !)))
               ), L),
    L == [a, b].
user:fa_var :-
    G = forall(member(X, [1, 2]), X > 0),
    call(G),
    var(X).
user:fa_direct :-
    call(forall(true, true)).
user:fa_tail :-
    call(forall(user:fa_help(_), true)).
user:fa_findall :-
    findall(X, ( member(X, [1, 2, 3]),
                 call(forall(member(Y, [1, 2]), Y =< X))
               ), L),
    L == [2, 3].
user:fa_bagof :-
    bagof(X, Y^( member(X, [1, 2, 3]),
                 call(forall(member(Y, [1, 2]), Y =< X))
               ), L),
    L == [2, 3].
user:fa_catch_true :-
    Goal = forall(true, true),
    catch(Goal, _, fail).
user:fa_catch_gen :-
    G = throw(g),
    catch(forall(G, true), E, true),
    E == g.
user:fa_catch_test :-
    G = true,
    A = throw(t),
    catch(forall(G, A), E, true),
    E == t.
user:fa_late_gen :-
    catch(call(forall(( member(X, [1, 2]),
                        ( X == 2 -> throw(late) ; true )
                      ), true)), E, true),
    E == late.
user:fa_late_test :-
    catch(call(forall(member(X, [1, 2]),
                      ( X == 2 -> throw(late) ; true ))), E, true),
    E == late.
user:fa_skip_throw :-
    \+ call(forall(member(X, [1, 2, 3]), user:fa_ce_or_throw(X))),
    \+ catch(call(forall(member(X, [1, 2, 3]), user:fa_ce_or_throw(X))),
             late, true),
    call(forall(member(_, [1]), true)).
user:fa_nested_catch :-
    catch(call(forall(true, catch(throw(inner), inner, true))), _, fail).
user:fa_rec_redo :-
    findall(Y, catch(call(forall(throw(b), true)), b, member(Y, [a, b])), L),
    L == [a, b].
user:fa_compiled :-
    forall(member(_, [1, 2]), true).
user:fa_vacuous_throw :-
    call(forall(fail, throw(never))).
user:fa_inf_stop :-
    \+ call(forall(user:fa_inf(X), X < 3)),
    call(forall(member(_, [1]), true)).
user:fa_dispatch :-
    call(forall(user:fa_gen(X), X > 0)).
user:fa_catch_dispatch :-
    G = forall(user:fa_gen(_), true),
    catch(G, _, fail).
user:fa_bind_test :-
    call(forall((T=true), T)),
    var(T).
user:fa_vacuous_unbound :-
    call(forall(fail, _)).
user:fa_err_unbound_gen :-
    catch(call(forall(_, true)), E, true),
    E = error(instantiation_error, context('$apply':forall/2, C)),
    var(C).
user:fa_err_int_gen :-
    catch(call(forall(42, true)), E, true),
    E = error(type_error(callable, 42), context('$apply':forall/2, C)),
    var(C).
user:fa_err_unbound_test :-
    catch(call(forall(true, _)), E, true),
    E = error(instantiation_error, context('$apply':forall/2, C)),
    var(C).
user:fa_err_int_test :-
    catch(call(forall(true, 42)), E, true),
    E = error(type_error(callable, 42), context('$apply':forall/2, C)),
    var(C).
user:fa_err_direct_unbound_gen :-
    G = forall(_, true),
    catch(G, E, true),
    E = error(instantiation_error, context('$apply':forall/2, C)),
    var(C).
user:fa_err_direct_int_gen :-
    G = forall(42, true),
    catch(G, E, true),
    E = error(type_error(callable, 42), context('$apply':forall/2, C)),
    var(C).
user:fa_err_direct_unbound_test :-
    G = forall(true, _),
    catch(G, E, true),
    E = error(instantiation_error, context('$apply':forall/2, C)),
    var(C).
user:fa_err_direct_int_test :-
    G = forall(true, 42),
    catch(G, E, true),
    E = error(type_error(callable, 42), context('$apply':forall/2, C)),
    var(C).
user:fa_cut_gen_disc :-
    call(forall((member(X, [1, 2]), !), X == 1)).
user:fa_cut_test_disc :-
    \+ call(forall(member(_, [1, 2]), (member(Y, [1, 2]), !, Y == 2))).
user:fa_cut_gen_outer :-
    findall(Z, ( member(Z, [a, b]),
                 call(forall((member(X, [1, 2]), !), X == 1))
               ), L),
    L == [a, b].
user:fa_cut_test_outer :-
    findall(Z, ( member(Z, [a, b]),
                 \+ call(forall(member(_, [1, 2]), (member(Y, [1, 2]), !, Y == 2)))
               ), L),
    L == [a, b].
user:fa_multi_answer :-
    call(forall(member(X, [1, 2]), member(X, [1, 2, 3]))).
user:fa_first_throw :-
    call(forall(true, (true ; throw(unreachable)))).
user:fa_err_float_gen :-
    catch(call(forall(1.5, true)), E, true),
    E = error(type_error(callable, 1.5), context('$apply':forall/2, C)),
    var(C).
user:fa_err_string_gen :-
    catch(call(forall("true", true)), E, true),
    E = error(type_error(callable, "true"), context('$apply':forall/2, C)),
    var(C).
% Inherited metacall gaps. SWI throws. Unknown and list generators are
% treated as ordinary failure, so forall succeeds vacuously. Nested
% invalid tests fail without a ball. These pins record that disagreement
% and do not claim parity.
user:fa_unknown_gen :-
    call(forall(fa_no_such_pred, true)),
    catch(call(forall(fa_no_such_pred, true)), E, true),
    var(E).
user:fa_unknown_test :-
    \+ call(forall(true, fa_no_such_pred)),
    \+ catch(call(forall(true, fa_no_such_pred)), _, true).
user:fa_nested_int_test :-
    \+ call(forall(true, (true, 42))),
    \+ catch(call(forall(true, (true, 42))), _, true).
user:fa_nested_unbound_test :-
    \+ call(forall(true, (true, _))),
    \+ catch(call(forall(true, (true, _))), _, true).
user:fa_list_gen :-
    call(forall([true], true)),
    catch(call(forall([true], true)), E, true),
    var(E).

forall_preds([
    fa_help/1, fa_gen/1, fa_num/1, fa_pair/2, fa_ce_or_throw/1, fa_inf/1,
    fa_goal_throw/1,
    fa_empty/0, fa_all/0, fa_later_ce/0, fa_multi_test/0, fa_local/0,
    fa_outer_cp/0, fa_cut_gen/0, fa_cut_test/0, fa_var/0, fa_direct/0,
    fa_tail/0, fa_findall/0, fa_bagof/0, fa_catch_true/0, fa_catch_gen/0,
    fa_catch_test/0, fa_late_gen/0, fa_late_test/0, fa_skip_throw/0,
    fa_nested_catch/0, fa_rec_redo/0, fa_compiled/0, fa_vacuous_throw/0,
    fa_inf_stop/0, fa_dispatch/0, fa_catch_dispatch/0,
    fa_bind_test/0, fa_vacuous_unbound/0,
    fa_err_unbound_gen/0, fa_err_int_gen/0, fa_err_unbound_test/0, fa_err_int_test/0,
    fa_err_direct_unbound_gen/0, fa_err_direct_int_gen/0,
    fa_err_direct_unbound_test/0, fa_err_direct_int_test/0,
    fa_cut_gen_disc/0, fa_cut_test_disc/0, fa_cut_gen_outer/0, fa_cut_test_outer/0,
    fa_multi_answer/0, fa_first_throw/0,
    fa_err_float_gen/0, fa_err_string_gen/0,
    fa_unknown_gen/0, fa_unknown_test/0, fa_nested_int_test/0,
    fa_nested_unbound_test/0, fa_list_gen/0
]).

sel_callee_preds([
    fa_help/1, fa_gen/1, fa_num/1, fa_pair/2, fa_ce_or_throw/1, fa_goal_throw/1
]).
sel_caller_preds([
    fa_empty/0, fa_all/0, fa_later_ce/0, fa_multi_test/0, fa_local/0,
    fa_outer_cp/0, fa_cut_gen/0, fa_cut_test/0, fa_var/0, fa_direct/0,
    fa_tail/0, fa_findall/0, fa_bagof/0, fa_catch_true/0, fa_catch_gen/0,
    fa_catch_test/0, fa_late_gen/0, fa_late_test/0, fa_skip_throw/0,
    fa_nested_catch/0, fa_rec_redo/0, fa_compiled/0, fa_vacuous_throw/0,
    fa_inf_stop/0, fa_dispatch/0, fa_catch_dispatch/0,
    fa_bind_test/0, fa_vacuous_unbound/0,
    fa_err_unbound_gen/0, fa_err_int_gen/0, fa_err_unbound_test/0, fa_err_int_test/0,
    fa_err_direct_unbound_gen/0, fa_err_direct_int_gen/0,
    fa_err_direct_unbound_test/0, fa_err_direct_int_test/0,
    fa_cut_gen_disc/0, fa_cut_test_disc/0, fa_cut_gen_outer/0, fa_cut_test_outer/0,
    fa_multi_answer/0, fa_first_throw/0,
    fa_err_float_gen/0, fa_err_string_gen/0,
    fa_unknown_gen/0, fa_unknown_test/0, fa_nested_int_test/0,
    fa_nested_unbound_test/0, fa_list_gen/0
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

mode_dir(interpreter, 'output/js_wam_forall_interpreter').
mode_dir(functions, 'output/js_wam_forall_functions').
mode_dir(mixed, 'output/js_wam_forall_mixed').
mode_dir(mixed(Callees), 'output/js_wam_forall_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_forall_sel_caller') :-
    sel_caller_preds(Callers).

true_queries([
    fa_empty, fa_all, fa_later_ce, fa_multi_test, fa_local, fa_outer_cp,
    fa_cut_gen, fa_cut_test, fa_var, fa_direct, fa_tail, fa_findall,
    fa_bagof, fa_catch_true, fa_catch_gen, fa_catch_test, fa_late_gen,
    fa_late_test, fa_skip_throw, fa_nested_catch, fa_rec_redo, fa_compiled,
    fa_vacuous_throw, fa_inf_stop, fa_dispatch, fa_catch_dispatch,
    fa_bind_test, fa_vacuous_unbound,
    fa_err_unbound_gen, fa_err_int_gen, fa_err_unbound_test, fa_err_int_test,
    fa_err_direct_unbound_gen, fa_err_direct_int_gen,
    fa_err_direct_unbound_test, fa_err_direct_int_test,
    fa_cut_gen_disc, fa_cut_test_disc, fa_cut_gen_outer, fa_cut_test_outer,
    fa_multi_answer, fa_first_throw,
    fa_err_float_gen, fa_err_string_gen
]).

inherited_gap_queries([
    fa_unknown_gen, fa_unknown_test, fa_nested_int_test,
    fa_nested_unbound_test, fa_list_gen
]).

setup_forall_runtime :-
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
    forall_preds(Preds),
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

check_bool_mode(Mode, Pred, Expect) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    assertion(Swi == Expect),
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

mode_lowers_helper(interpreter, false).
mode_lowers_helper(functions, true).
mode_lowers_helper(mixed, true).
mode_lowers_helper(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_helper(mixed(Callers), false) :-
    sel_caller_preds(Callers).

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
    ;   assertion(fail)
    ).

profile_row_optional(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    once((member(Row, Prof.predicates),
          row_pred_string(Row.pred, PredStr))),
    Calls = Row.calls,
    (   Row.lowered == true
    ->  Lowered = true
    ;   Lowered = false
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

profile_query(Dir, Key, Prof) :-
    run_node_env(Dir, [Key], ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    must_cli_stdout_records(Stdout, _Records, true),
    profile_json(Stderr, Prof).

expect_profile(Prof, Pred, ExpectLowered) :-
    profile_calls(Prof, Pred, Calls, Lowered),
    assertion(Calls > 0),
    (   ExpectLowered == true
    ->  assertion(Lowered == true)
    ;   assertion(Lowered == false)
    ).

:- begin_tests(js_wam_forall_runtime).

test(swi_expected_forall_runtime) :-
    true_queries(TruePreds),
    forall(member(Pred, TruePreds),
           assertion(once(user:Pred))).

test(swi_inherited_forall_errors) :-
    catch(user:call(forall(fa_no_such_pred, true)), GenE, true),
    assertion(GenE = error(existence_error(procedure, fa_no_such_pred/0),
                           context('$apply':forall/2, _))),
    catch(user:call(forall(true, fa_no_such_pred)), TestE, true),
    assertion(TestE = error(existence_error(procedure, fa_no_such_pred/0),
                            context('$apply':forall/2, _))),
    catch(call(forall(true, (true, 42))), NestedInt, true),
    assertion(NestedInt = error(type_error(callable, (true, 42)),
                                context('$apply':forall/2, _))),
    catch(call(forall(true, (true, _))), NestedUnbound, true),
    assertion(NestedUnbound = error(instantiation_error,
                                    context(system:'<meta-call>'/1, _))),
    catch(call(forall([true], true)), ListE, true),
    assertion(ListE = error(existence_error(source_sink, true), _)).

test(compile_all_modes, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

report_mode(Mode) :-
    generated_program(Mode, Text),
    dispatch_of(Text, 'fa_help/1', HelpSel),
    dispatch_of(Text, 'fa_dispatch/0', DispatchSel),
    dispatch_of(Text, 'fa_catch_dispatch/0', CatchSel),
    dispatch_of(Text, 'fa_compiled/0', CompiledSel),
    format('forall-runtime mode ~w help=~w dispatch=~w catch=~w compiled=~w~n',
           [Mode, HelpSel, DispatchSel, CatchSel, CompiledSel]),
    assertion(DispatchSel == interpreter),
    assertion(CatchSel == interpreter),
    mode_lowers_helper(Mode, ExpectHelp),
    (   ExpectHelp == true
    ->  assertion(HelpSel == lowered)
    ;   assertion(HelpSel == interpreter)
    ),
    (   Mode == interpreter
    ->  assertion(CompiledSel == interpreter)
    ;   true
    ).

test(boolean_probes_match_swi, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    true_queries(TruePreds),
    forall(member(Mode, Modes),
           ( forall(member(Pred, TruePreds),
                    check_bool_mode(Mode, Pred, true)),
             format('forall-runtime boolean mode ~w matched SWI~n', [Mode])
           )).

test(inherited_gap_probes, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    inherited_gap_queries(GapPreds),
    forall(member(Mode, Modes),
           ( forall(member(Pred, GapPreds),
                    check_js_bool_mode(Mode, Pred, true)),
             format('forall-runtime inherited gap mode ~w recorded~n', [Mode])
           )).

check_js_bool_mode(Mode, Pred, Expect) :-
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, Records, Js),
    assertion(Records == []),
    assertion(Js == Expect),
    (   Expect == true
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1)
    ).

% Same run that calls the helper from a metacalled forall. call/1 keeps
% fa_dispatch/0 interpreted. fa_help/1 still lowers when the mode lowers
% helpers. catch/3 of a runtime forall goal stays interpreted.
test(profile_dispatch_crossings, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), profile_mode(Mode)).

profile_mode(Mode) :-
    mode_dir(Mode, Dir),
    mode_lowers_helper(Mode, ExpectHelp),
    profile_query(Dir, 'fa_dispatch/0', DispProf),
    expect_profile(DispProf, 'fa_dispatch/0', false),
    expect_profile(DispProf, 'fa_help/1', ExpectHelp),
    profile_calls(DispProf, 'fa_dispatch/0', DispCalls, DispLowered),
    profile_calls(DispProf, 'fa_help/1', HelpCalls, HelpLowered),
    profile_query(Dir, 'fa_catch_dispatch/0', CatchProf),
    expect_profile(CatchProf, 'fa_catch_dispatch/0', false),
    expect_profile(CatchProf, 'fa_help/1', ExpectHelp),
    profile_calls(CatchProf, 'fa_catch_dispatch/0', CatchCalls, CatchLowered),
    profile_calls(CatchProf, 'fa_help/1', CatchHelpCalls, CatchHelpLowered),
    format('forall-runtime profile mode ~w dispatch_calls=~w dispatch_lowered=~w help_calls=~w help_lowered=~w catch_calls=~w catch_lowered=~w catch_help_calls=~w catch_help_lowered=~w~n',
           [Mode, DispCalls, DispLowered, HelpCalls, HelpLowered,
            CatchCalls, CatchLowered, CatchHelpCalls, CatchHelpLowered]).

test(direct_entry_and_instructions, [setup(setup_forall_runtime)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), check_direct_mode(Mode)).

check_direct_mode(Mode) :-
    mode_dir(Mode, Dir),
    generated_program(Mode, Text),
    assert_emitted_entry(Mode, Text),
    directory_file_path(Dir, 'js', JsDir),
    directory_file_path(JsDir, 'forall_direct_seam.js', Harness),
    write_direct_harness(Harness),
    run_node_file(JsDir, 'forall_direct_seam.js', Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    assertion(Exit =:= 0),
    assertion(sub_string(Stdout, _, _, _, "direct-seam ok")),
    format('forall-runtime direct seam mode ~w~n~w', [Mode, Stdout]).

assert_emitted_entry(_Mode, Text) :-
    assertion(sub_string(Text, _, _, _, "fa_direct/0")),
    assertion(sub_string(Text, _, _, _, "fa_compiled/0")),
    assertion(\+ sub_string(Text, _, _, _, "Call(\"forall\"")),
    assertion(\+ sub_string(Text, _, _, _, "Execute(\"forall\"")),
    assertion(\+ sub_string(Text, _, _, _, "BuiltinCall(\"forall")).

run_node_file(JsDir, File, Exit, Stdout, Stderr) :-
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    process_create(path(node), [File],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(['PATH'=Path])]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)).

write_direct_harness(Path) :-
    direct_harness_source(Src),
    setup_call_cleanup(
        open(Path, write, Out),
        write(Out, Src),
        close(Out)).

direct_harness_source(
"\"use strict\";
const path = require(\"path\");
const M = require(path.join(__dirname, \"generated_program.js\"));
const Runtime = M.Runtime;
const V = M.V;
const I = M.I;
const program = M.program;

function intern(name) { return Runtime.intern(program.intern_table, name); }
function atom(name) { return V.Atom(intern(name)); }
function struct(name, args) { return V.Struct(intern(name), args); }
function list(items) {
  let out = atom(\"[]\");
  for (let i = items.length - 1; i >= 0; i--) out = struct(\".\", [items[i], out]);
  return out;
}
function fail(msg) { throw new Error(msg); }
function unbound(state, v) {
  v = Runtime.deref(state, v);
  return v && v.tag === \"unbound\";
}
function ball_text(state) {
  if (!state.ball) return \"\";
  return Runtime.term_to_string(program, state, state.ball);
}
function member_goal(v) { return struct(\"member\", [v, list([V.Int(1), V.Int(2)])]); }

function prepare(gen, test) {
  const state = Runtime.new_state();
  state.program = program;
  const keep = Runtime.new_var(state);
  Runtime.unify(state, keep, atom(\"keep\"), program);
  const marker = { kind: \"caller_marker\" };
  state.cps.push(marker);
  const cps0 = state.cps.length;
  const trail0 = state.trail.length;
  Runtime.put_reg(state, 1, gen);
  Runtime.put_reg(state, 2, test);
  return { state: state, keep: keep, marker: marker, cps0: cps0, trail0: trail0 };
}

function check_preserved(prep, label) {
  const state = prep.state;
  if (state.cps.length !== prep.cps0) fail(label + \" cps \" + state.cps.length);
  if (state.cps[state.cps.length - 1] !== prep.marker) fail(label + \" marker\");
  if (state.trail.length !== prep.trail0) fail(label + \" trail \" + state.trail.length);
  const keep = Runtime.deref(state, prep.keep);
  if (!keep || keep.tag !== \"atom\" || Runtime.string_of(program.intern_table, keep.id) !== \"keep\") {
    fail(label + \" keep\");
  }
}

function run_entry(kind, gen, test) {
  const prep = prepare(gen, test);
  const state = prep.state;
  let ok;
  if (kind === \"builtin\") {
    ok = Runtime.builtin_call(program, state, { pred: \"forall\", arity: 2 }) === true;
  } else if (kind === \"call\") {
    state.pc = 1;
    state.cp = 0;
    ok = Runtime.step(program, state, I.Call(\"forall\", 2)) === true;
    if (ok && state.pc !== 2) fail(\"call pc \" + state.pc);
  } else if (kind === \"execute\") {
    state.pc = 1;
    state.cp = 0;
    state.halt = false;
    ok = Runtime.step(program, state, I.Execute(\"forall\", 2)) === true;
  } else {
    fail(\"kind \" + kind);
  }
  return { prep: prep, ok: ok, ball: state.ball, text: ball_text(state) };
}

function pred_slice(key) {
  const start = program.labels[key];
  if (start === undefined || start === null) fail(\"missing label \" + key);
  const instrs = program.instructions || [];
  const out = [];
  for (let pc = start; pc < instrs.length; pc++) {
    const inst = instrs[pc];
    if (!inst) continue;
    out.push(inst);
    if (inst.op === \"Proceed\" || inst.op === \"Execute\") break;
  }
  return out;
}
function mentions_forall_call(instrs) {
  return instrs.some(function (inst) {
    const pred = String(inst.pred || \"\");
    return (inst.op === \"Call\" || inst.op === \"Execute\" || inst.op === \"BuiltinCall\") &&
      (pred === \"forall\" || pred === \"forall/2\");
  });
}
const directInstrs = pred_slice(\"fa_direct/0\");
const compiledInstrs = pred_slice(\"fa_compiled/0\");
if (mentions_forall_call(directInstrs) || mentions_forall_call(compiledInstrs)) {
  fail(\"compiled body emitted Call/Execute/BuiltinCall forall/2\");
}
const directUsesCall1 = directInstrs.some(function (inst) {
  const pred = String(inst.pred || \"\");
  return (inst.op === \"Call\" || inst.op === \"Execute\") && (pred === \"call\" || pred === \"call/1\");
});
const loweredDirect = program.lowered_dispatch && typeof program.lowered_dispatch[\"fa_direct/0\"] === \"function\";
if (!directUsesCall1 && !loweredDirect) fail(\"fa_direct/0 did not emit call/1\");
process.stdout.write(\"fa_direct entry \" + (loweredDirect ? \"lowered\" : \"interpreter\") +
  \" call1=\" + directUsesCall1 + \"\\n\");

const kinds = [\"builtin\", \"call\", \"execute\"];
for (let i = 0; i < kinds.length; i++) {
  const kind = kinds[i];
  const x = V.Unbound(\"DX\" + kind);
  const y = V.Unbound(\"DY\" + kind);
  const success = run_entry(kind, atom(\"true\"), atom(\"true\"));
  if (!success.ok) fail(kind + \" success\");
  check_preserved(success.prep, kind + \" success\");

  const failure = run_entry(kind, member_goal(x), struct(\"==\", [x, V.Int(3)]));
  if (failure.ok) fail(kind + \" failure succeeded\");
  if (failure.ball) fail(kind + \" failure ball \" + failure.text);
  if (!unbound(failure.prep.state, x)) fail(kind + \" failure bound X\");
  check_preserved(failure.prep, kind + \" failure\");

  const thrown = run_entry(kind, atom(\"true\"), struct(\"throw\", [atom(\"g\")]));
  if (thrown.ok) fail(kind + \" throw succeeded\");
  if (!thrown.ball) fail(kind + \" throw missing ball\");
  if (thrown.text.indexOf(\"g\") < 0) fail(kind + \" throw ball \" + thrown.text);
  check_preserved(thrown.prep, kind + \" throw\");

  const cutGen = run_entry(kind, struct(\",\", [member_goal(x), atom(\"!\")]), struct(\"==\", [x, V.Int(1)]));
  if (!cutGen.ok) fail(kind + \" cut gen\");
  if (!unbound(cutGen.prep.state, x)) fail(kind + \" cut gen bound X\");
  check_preserved(cutGen.prep, kind + \" cut gen\");

  const cutTest = run_entry(kind, member_goal(x),
    struct(\",\", [member_goal(y), struct(\",\", [atom(\"!\"), struct(\"==\", [y, V.Int(2)])])]));
  if (cutTest.ok) fail(kind + \" cut test succeeded\");
  if (cutTest.ball) fail(kind + \" cut test ball \" + cutTest.text);
  if (!unbound(cutTest.prep.state, x) || !unbound(cutTest.prep.state, y)) fail(kind + \" cut test bound\");
  check_preserved(cutTest.prep, kind + \" cut test\");

  const unboundGen = run_entry(kind, V.Unbound(\"UG\" + kind), atom(\"true\"));
  if (unboundGen.ok) fail(kind + \" unbound gen succeeded\");
  if (unboundGen.text.indexOf(\"instantiation_error\") < 0) fail(kind + \" unbound gen \" + unboundGen.text);
  if (unboundGen.text.indexOf(\"forall\") < 0) fail(kind + \" unbound gen context \" + unboundGen.text);
  check_preserved(unboundGen.prep, kind + \" unbound gen\");

  const intGen = run_entry(kind, V.Int(42), atom(\"true\"));
  if (intGen.ok) fail(kind + \" int gen succeeded\");
  if (intGen.text.indexOf(\"type_error\") < 0 || intGen.text.indexOf(\"42\") < 0) fail(kind + \" int gen \" + intGen.text);
  check_preserved(intGen.prep, kind + \" int gen\");

  process.stdout.write(kind + \" success/failure/throw/cuts/errors ok\\n\");
}
process.stdout.write(\"direct-seam ok\\n\");
").

:- end_tests(js_wam_forall_runtime).

test_wam_javascript_forall_runtime :-
    run_tests(js_wam_forall_runtime).

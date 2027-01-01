% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Uncaught Prolog balls at the JavaScript WAM query boundary.
% Runtime.run still leaves the ball in flight for catch/3. The CLI,
% query_predicate, and generated wrappers report that ball as a
% structured error instead of ordinary failure. Checks use ==/2,
% \==/2, var/1 and unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_uncaught_ball.pl

:- module(test_wam_javascript_uncaught_ball,
          [test_wam_javascript_uncaught_ball/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3, json_read/2]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic modes_ready/0.
:- dynamic user:ub_miss/0.
:- dynamic user:ub_rethrow/0.
:- dynamic user:ub_later/0.
:- dynamic user:ub_call/0.
:- dynamic user:ub_vargoal/0.
:- dynamic user:ub_findall/0.
:- dynamic user:ub_forall/0.
:- dynamic user:ub_low_help/0.
:- dynamic user:ub_low_call/0.
:- dynamic user:ub_fresh/0.
:- dynamic user:ub_share/0.
:- dynamic user:ub_fail/0.
:- dynamic user:ub_caught/0.
:- dynamic user:ub_recover/0.
:- dynamic user:ub_plain_throw/0.
:- dynamic user:ub_dispatch/0.
:- dynamic user:ub_redo_member/1.
:- dynamic user:ub_redo_guard/0.
:- dynamic user:ub_late_recover/0.
:- dynamic user:ub_recover_fail/0.
:- dynamic user:ub_write_throw/0.
:- dynamic user:ub_cycle_compound/0.
:- dynamic user:ub_cycle_list/0.
:- dynamic user:ub_deep_build/2.
:- dynamic user:ub_deep/0.
:- dynamic user:ub_long_build/2.
:- dynamic user:ub_long/0.
:- dynamic user:ub_partial_miss/0.
:- dynamic user:ub_partial_match/0.
:- dynamic user:ub_partial_outer/0.
:- dynamic user:ub_error_ball/0.

user:ub_miss :- catch(throw(ball), other, true).
user:ub_rethrow :- catch(catch(throw(a), a, throw(b)), a, true).
user:ub_later :-
    findall(X, ( member(X, [1, 2, 3]),
                 ( X =:= 3 -> throw(late(X)) ; true )
               ), _).
user:ub_call :- call(throw(from_call)).
user:ub_vargoal :-
    G = throw(from_var),
    call(G).
user:ub_findall :-
    findall(X, ( member(X, [1, 2]), throw(fa) ), _).
user:ub_forall :-
    call(forall(true, throw(from_forall))).
user:ub_low_help :- throw(from_help).
user:ub_low_call :- user:ub_low_help.
user:ub_fresh :- throw(e(_, _)).
user:ub_share :- throw(e(A, A)).
user:ub_fail :- fail.
user:ub_caught :- catch(throw(ball), ball, true).
user:ub_recover :- catch(throw(ball), ball, true), true.
user:ub_plain_throw :- throw(plain).
user:ub_dispatch :- catch(user:ub_low_help, other, true).
user:ub_redo_member(X) :-
    catch(( call(member(X, [1, 2, 3])), X > 1 ), _, true).
user:ub_redo_guard :-
    findall(X, user:ub_redo_member(X), L),
    L == [2, 3].
user:ub_late_recover :-
    findall(X, member(X, [1, 2, 3]), L),
    L == [1, 2, 3],
    catch(throw(late), late, true).
user:ub_recover_fail :-
    catch(throw(ball), ball, fail).
user:ub_write_throw :-
    write(kept),
    nl,
    throw(after_write).
user:ub_cycle_compound :-
    X = f(X),
    throw(X).
user:ub_cycle_list :-
    X = [1|X],
    throw(X).
user:ub_deep_build(0, z) :- !.
user:ub_deep_build(N, f(T)) :-
    N > 0,
    N1 is N - 1,
    user:ub_deep_build(N1, T).
user:ub_deep :-
    user:ub_deep_build(40, T),
    throw(T).
user:ub_long_build(0, []) :- !.
user:ub_long_build(N, [N|T]) :-
    N > 0,
    N1 is N - 1,
    user:ub_long_build(N1, T).
user:ub_long :-
    user:ub_long_build(80, L),
    throw(L).
user:ub_partial_miss :-
    catch(throw(e(X, a)), e(1, b), true).
user:ub_partial_match :-
    catch(throw(e(X, a)), e(_, a), true).
user:ub_partial_outer :-
    catch(catch(throw(e(X, a)), e(1, b), true),
          e(Y, a),
          var(Y)).
user:ub_error_ball :-
    throw(error(type_error(integer, foo(bar, [1, 2, 3])),
                context(p/2, _))).

uncaught_preds([
    user:ub_miss/0, user:ub_rethrow/0, user:ub_later/0, user:ub_call/0,
    user:ub_vargoal/0, user:ub_findall/0, user:ub_forall/0,
    user:ub_low_help/0, user:ub_low_call/0, user:ub_fresh/0, user:ub_share/0,
    user:ub_fail/0, user:ub_caught/0, user:ub_recover/0, user:ub_plain_throw/0,
    user:ub_dispatch/0, user:ub_redo_member/1, user:ub_redo_guard/0,
    user:ub_late_recover/0, user:ub_recover_fail/0, user:ub_write_throw/0,
    user:ub_cycle_compound/0, user:ub_cycle_list/0,
    user:ub_deep_build/2, user:ub_deep/0, user:ub_long_build/2, user:ub_long/0,
    user:ub_partial_miss/0, user:ub_partial_match/0, user:ub_partial_outer/0,
    user:ub_error_ball/0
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

sel_callee_preds([ub_low_help/0]).
sel_caller_preds([ub_low_call/0, ub_caught/0, ub_recover/0]).

mode_dir(interpreter, 'output/js_wam_uncaught_interpreter').
mode_dir(functions, 'output/js_wam_uncaught_functions').
mode_dir(mixed, 'output/js_wam_uncaught_mixed').
mode_dir(mixed(Callees), 'output/js_wam_uncaught_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_uncaught_sel_caller') :-
    sel_caller_preds(Callers).

uncaught_queries([
    ub_miss, ub_rethrow, ub_later, ub_call, ub_vargoal, ub_findall,
    ub_forall, ub_low_help, ub_low_call, ub_fresh, ub_share,
    ub_plain_throw, ub_dispatch, ub_cycle_compound, ub_cycle_list,
    ub_deep, ub_long, ub_partial_miss, ub_error_ball
]).

false_queries([ub_fail, ub_recover_fail]).
true_queries([ub_caught, ub_recover, ub_redo_guard, ub_late_recover,
              ub_partial_match, ub_partial_outer]).

setup_uncaught_ball :-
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
    uncaught_preds(Preds),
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

run_node_script(Dir, Script, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    process_create(path(node), ['-e', Script],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(['PATH'=Path])]),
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

swi_outcome(Pred, Outcome) :-
    catch(( user:Pred -> Outcome = true ; Outcome = false ),
          Ball, Outcome = thrown(Ball)).

cli_key(Pred, KeyStr) :-
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr).

check_uncaught_mode(Mode, Pred) :-
    swi_outcome(Pred, Swi),
    assertion(Swi = thrown(_)),
    mode_dir(Mode, Dir),
    cli_key(Pred, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    assertion(Exit =:= 2),
    assertion(Stdout == ""),
    assertion(\+ sub_string(Stdout, _, _, _, "true")),
    assertion(\+ sub_string(Stdout, _, _, _, "false")),
    uncaught_stderr_line(Stderr, Line),
    (   Pred == ub_partial_miss
    ->  assertion(sub_string(Line, _, _, _, "_EB")),
        assertion(sub_string(Line, _, _, _, ", a)"))
    ;   Pred == ub_error_ball
    ->  assertion(Line == "uncaught: \"error(type_error(integer, foo(bar, [1, 2, 3])), context(/(p, 2), _EB0))\""),
        assertion(\+ sub_string(Line, _, _, _, "..."))
    ;   true
    ),
    format('uncaught-ball mode ~w pred ~w swi=~q exit=~w stderr=~q~n',
           [Mode, Pred, Swi, Exit, Line]).

uncaught_stderr_line(Stderr, Line) :-
    stdout_lines(Stderr, Lines),
    Lines = [Line],
    assertion(sub_string(Line, 0, 10, _, "uncaught: ")),
    sub_string(Line, 10, _, 0, Quoted),
    assertion(sub_string(Quoted, 0, 1, _, "\"")),
    open_string(Quoted, In),
    json_read(In, _Decoded),
    close(In).

check_bool_mode(Mode, Pred, Expect) :-
    swi_outcome(Pred, Swi),
    assertion(Swi == Expect),
    mode_dir(Mode, Dir),
    cli_key(Pred, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, _Records, Js),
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

mode_lowers_help(interpreter, false).
mode_lowers_help(functions, true).
mode_lowers_help(mixed, true).
mode_lowers_help(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_help(mixed(Callers), false) :-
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
    once(( member(Row, Prof.predicates),
           row_pred_string(Row.pred, PredStr)
         )),
    Calls = Row.calls,
    (   Row.lowered == true
    ->  Lowered = true
    ;   Lowered = false
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

profile_row_optional(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    once(( member(Row, Prof.predicates),
           row_pred_string(Row.pred, PredStr)
         )),
    Calls = Row.calls,
    (   Row.lowered == true
    ->  Lowered = true
    ;   Lowered = false
    ).

:- begin_tests(js_wam_uncaught_ball).

test(swi_expected_uncaught_ball) :-
    uncaught_queries(Uncaught),
    forall(member(Pred, Uncaught),
           ( swi_outcome(Pred, Outcome),
             assertion(Outcome = thrown(_))
           )),
    false_queries(FalsePreds),
    forall(member(Neg, FalsePreds),
           ( swi_outcome(Neg, Outcome),
             assertion(Outcome == false)
           )),
    true_queries(TruePreds),
    forall(member(Pos, TruePreds),
           ( swi_outcome(Pos, Outcome),
             assertion(Outcome == true)
           )),
    swi_outcome(ub_miss, thrown(ball)),
    swi_outcome(ub_rethrow, thrown(b)),
    swi_outcome(ub_later, thrown(late(3))),
    swi_outcome(ub_fresh, thrown(e(A, B))),
    assertion(var(A)),
    assertion(var(B)),
    assertion(A \== B),
    swi_outcome(ub_share, thrown(e(P, Q))),
    assertion(P == Q),
    swi_outcome(ub_partial_miss, thrown(e(Partial, a))),
    assertion(var(Partial)),
    swi_outcome(ub_partial_match, true),
    swi_outcome(ub_partial_outer, true),
    swi_outcome(ub_error_ball, thrown(error(type_error(integer, foo(bar, [1, 2, 3])),
                                           context(p/2, Ctx)))),
    assertion(var(Ctx)).

test(compile_all_modes, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( generated_program(Mode, Text),
             dispatch_of(Text, 'ub_miss/0', MissSel),
             dispatch_of(Text, 'ub_dispatch/0', DispatchSel),
             dispatch_of(Text, 'ub_low_help/0', HelpSel),
             dispatch_of(Text, 'ub_low_call/0', CallSel),
             mode_lowers_help(Mode, ExpectHelp),
             (   ExpectHelp == true
             ->  assertion(HelpSel == lowered)
             ;   assertion(HelpSel == interpreter)
             ),
             format('uncaught-ball mode ~w miss=~w dispatch=~w help=~w call=~w~n',
                    [Mode, MissSel, DispatchSel, HelpSel, CallSel])
           )).

test(cli_uncaught_and_controls_match_swi, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    uncaught_queries(Uncaught),
    false_queries(FalsePreds),
    true_queries(TruePreds),
    forall(member(Mode, Modes),
           ( forall(member(Pred, Uncaught),
                    check_uncaught_mode(Mode, Pred)),
             forall(member(Neg, FalsePreds),
                    check_bool_mode(Mode, Neg, false)),
             forall(member(Pos, TruePreds),
                    check_bool_mode(Mode, Pos, true))
           )).

test(dispatch_evidence, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node_env(Dir, ['ub_low_call/0'], ['UW_PROFILE'='json'],
                          Exit, Stdout, Stderr),
             assertion(Exit =:= 2),
             assertion(Stdout == ""),
             profile_json(Stderr, Prof),
             assertion(sub_string(Stderr, _, _, _, "uncaught: \"from_help\"")),
             profile_calls(Prof, 'ub_low_call/0', CallCalls, CallLowered),
             assertion(CallCalls > 0),
             mode_lowers_help(Mode, ExpectHelp),
             (   profile_row_optional(Prof, 'ub_low_help/0', HelpCalls, HelpLowered)
             ->  assertion(HelpCalls > 0),
                 assertion(HelpLowered == ExpectHelp),
                 format('uncaught-ball dispatch mode ~w call_lowered=~w help_calls=~w help_lowered=~w~n',
                        [Mode, CallLowered, HelpCalls, HelpLowered])
             ;   assertion(CallLowered == true),
                 format('uncaught-ball dispatch mode ~w call_lowered=~w help_row=absent~n',
                        [Mode, CallLowered])
             )
           )).

test(api_ball_structure_and_reuse, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             api_probe(Dir, Mode)
           )).

api_probe(Dir, Mode) :-
    Script = 'const M = require("./generated_program.js");
const { Runtime, V } = M;
const program = M.program;
function atom(name) { return V.Atom(Runtime.intern(program.intern_table, name)); }
function fail(msg) { throw new Error(msg); }
function pc(key) { return program.labels[key]; }
const miss = Runtime.query_predicate(program, pc("ub_miss/0"), []);
if (miss.status !== "uncaught") fail("miss status " + miss.status);
if (miss.ball_text !== "ball") fail("miss ball " + miss.ball_text);
if (!miss.state) fail("query_predicate omitted state on uncaught");
if (!miss.state.ball) fail("miss state lost ball");
if (Runtime.backtrack(miss.state) !== false) fail("uncaught state backtracked");
const reuse = Runtime.query_predicate(program, pc("ub_fail/0"), []);
if (reuse.status !== "false") fail("fresh state after uncaught " + reuse.status);
if (!reuse.state) fail("query_predicate omitted state on failure");
const caught = Runtime.query_predicate(program, pc("ub_caught/0"), []);
if (caught.status !== "true") fail("caught status " + caught.status);
if (!caught.state) fail("query_predicate omitted state on success");
if (caught.state.ball) fail("caught state kept a ball");
const failed = Runtime.query_predicate(program, pc("ub_fail/0"), []);
if (failed.status !== "false" || failed.ball) fail("ordinary failure");
if (!failed.state) fail("query_predicate omitted state on ordinary failure");
const late = Runtime.query_predicate(program, pc("ub_late_recover/0"), []);
if (late.status !== "true") fail("late recover status " + late.status);
if (!late.state || late.state.ball) fail("late recover left a ball");
const recFail = Runtime.query_predicate(program, pc("ub_recover_fail/0"), []);
if (recFail.status !== "false" || recFail.ball) fail("recovery fail classified wrong");
if (!recFail.state || recFail.state.ball) fail("recovery fail left a ball");
const fresh = Runtime.query_predicate(program, pc("ub_fresh/0"), []);
if (fresh.status !== "uncaught") fail("fresh status");
const ball = Runtime.deref(fresh.state, fresh.ball);
if (!ball || ball.tag !== "struct" || ball.args.length !== 2) fail("fresh shape " + fresh.ball_text);
const left = Runtime.deref(fresh.state, ball.args[0]);
const right = Runtime.deref(fresh.state, ball.args[1]);
if (!left || left.tag !== "unbound" || !right || right.tag !== "unbound") fail("fresh vars");
if (left.name === right.name) fail("fresh vars aliased");
if (String(left.name).indexOf("EB") !== 0 || String(right.name).indexOf("EB") !== 0) fail("fresh names " + left.name + " " + right.name);
const share = Runtime.query_predicate(program, pc("ub_share/0"), []);
const sball = Runtime.deref(share.state, share.ball);
const sleft = Runtime.deref(share.state, sball.args[0]);
const sright = Runtime.deref(share.state, sball.args[1]);
if (sleft.name !== sright.name) fail("shared vars split");
let wrapper = null;
try { M.ub_miss(); } catch (err) { wrapper = err; }
if (!Runtime.is_uncaught_ball_error(wrapper)) fail("wrapper miss");
if (!(wrapper instanceof Runtime.UncaughtBall)) fail("wrapper is not UncaughtBall");
if (!(wrapper instanceof Error)) fail("UncaughtBall is not an Error");
if (wrapper.ball_text !== "ball") fail("wrapper ball " + wrapper.ball_text);
if (!wrapper.ball) fail("wrapper lost structured ball");
if (M.ub_fail() !== false) fail("wrapper fail");
if (M.ub_caught() !== true) fail("wrapper caught");
if (M.ub_late_recover() !== true) fail("wrapper late recover");
if (M.ub_recover_fail() !== false) fail("wrapper recover fail");
let formats = 0;
const origBallText = Runtime.ball_text;
Runtime.ball_text = function () { formats += 1; return origBallText.apply(this, arguments); };
try { Runtime.run_predicate(program, pc("ub_miss/0"), []); fail("run_predicate miss"); }
catch (err) {
  if (!(err instanceof Runtime.UncaughtBall)) fail("run_predicate miss class");
}
Runtime.ball_text = origBallText;
if (formats !== 1) fail("run_predicate formatted " + formats + " times");
const jsErr = new Error("JS WAM catch redo: drive guard exhausted");
if (Runtime.is_uncaught_ball_error(jsErr)) fail("fatal classified as ball");
if (Runtime.is_uncaught_ball_error({ name: "UncaughtBall", prolog_ball: true })) fail("duck type accepted");
const empty = Runtime.new_state();
empty.program = program;
if (Runtime.query_outcome(program, empty, false).status !== "false") fail("empty outcome");
console.log(JSON.stringify({
  miss: miss.ball_text,
  fresh: fresh.ball_text,
  share: share.ball_text,
  reuse: reuse.status,
  late: late.status,
  recover_fail: recFail.status,
  wrapper: wrapper && wrapper.name,
  formats: formats
}));
',
    run_node_script(Dir, Script, Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    reject_stderr(Stderr),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.miss == "ball"),
    assertion(Result.reuse == "false"),
    assertion(Result.wrapper == "UncaughtBall"),
    format('uncaught-ball api mode ~w miss=~w fresh=~w share=~w reuse=~w wrapper=~w~n',
           [Mode, Result.miss, Result.fresh, Result.share, Result.reuse, Result.wrapper]).

test(fatal_runtime_error_is_not_a_ball, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             fatal_probe(Dir, Mode)
           )).

fatal_probe(Dir, Mode) :-
    Script = 'const M = require("./generated_program.js");
const { Runtime } = M;
const program = M.program;
function fail(msg) { throw new Error(msg); }
function capture(label, fn) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  if (!err) fail(label + " did not throw");
  if (!(err instanceof Error)) fail(label + " not an Error");
  if (err instanceof Runtime.UncaughtBall) fail(label + " wrapped as UncaughtBall");
  if (Runtime.is_uncaught_ball_error(err)) fail(label + " classified as ball");
  if (String(err.message) !== "JS WAM catch redo: drive guard exhausted") fail(label + " message " + err.message);
  return { message: String(err.message), name: String(err.name || ""), uncaught: false };
}
Runtime.catch_drive_limit = 1;
const query = capture("query_predicate", function () {
  Runtime.query_predicate(program, program.labels["ub_redo_guard/0"], []);
});
const runPred = capture("run_predicate", function () {
  Runtime.run_predicate(program, program.labels["ub_redo_guard/0"], []);
});
const wrapper = capture("wrapper", function () { M.ub_redo_guard(); });
Runtime.catch_drive_limit = 100000;
if (M.ub_redo_guard() !== true) fail("drive guard recovery");
console.log(JSON.stringify({
  query: query.message,
  run_predicate: runPred.message,
  wrapper: wrapper.message,
  query_uncaught: query.uncaught,
  run_uncaught: runPred.uncaught,
  wrapper_uncaught: wrapper.uncaught
}));
',
    run_node_script(Dir, Script, Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    reject_stderr(Stderr),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.query == "JS WAM catch redo: drive guard exhausted"),
    assertion(Result.run_predicate == "JS WAM catch redo: drive guard exhausted"),
    assertion(Result.wrapper == "JS WAM catch redo: drive guard exhausted"),
    assertion(Result.query_uncaught == false),
    assertion(Result.run_uncaught == false),
    assertion(Result.wrapper_uncaught == false),
    format('uncaught-ball fatal mode ~w query=~q wrapper=~q~n',
           [Mode, Result.query, Result.wrapper]).

test(write_then_throw_keeps_stdout, [setup(setup_uncaught_ball)]) :-
    catch(( user:ub_write_throw, assertion(ub_write_throw_did_not_throw) ),
          after_write,
          true),
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             run_node(Dir, ['ub_write_throw/0'], Exit, Stdout, Stderr),
             assertion(Exit =:= 2),
             assertion(Stdout == "kept\n"),
             assertion(\+ sub_string(Stdout, _, _, _, "true")),
             assertion(\+ sub_string(Stdout, _, _, _, "false")),
             assertion(Stderr == "uncaught: \"after_write\"\n"),
             format('uncaught-ball write-throw mode ~w stdout=~q stderr=~q~n',
                    [Mode, Stdout, Stderr])
           )).

test(bounded_cyclic_and_deep_balls, [setup(setup_uncaught_ball)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             bounded_ball_probe(Dir, Mode)
           )).

bounded_ball_probe(Dir, Mode) :-
    Script = 'const M = require("./generated_program.js");
const { Runtime, V } = M;
const program = M.program;
function fail(msg) { throw new Error(msg); }
function pc(key) { return program.labels[key]; }
function intern(name) { return Runtime.intern(program.intern_table, name); }
const cycleCompound = Runtime.query_predicate(program, pc("ub_cycle_compound/0"), []);
if (cycleCompound.status !== "uncaught") fail("cycle compound status " + cycleCompound.status);
if (!cycleCompound.ball) fail("cycle compound lost ball");
const cball = Runtime.deref(cycleCompound.state, cycleCompound.ball);
if (!cball || cball.tag !== "struct") fail("cycle compound shape");
if (Runtime.deref(cycleCompound.state, cball.args[0]) !== cball) fail("cycle compound sharing broken");
if (typeof cycleCompound.ball_text !== "string" || cycleCompound.ball_text.length === 0) fail("cycle compound text");
if (cycleCompound.ball_text !== "f(...)") fail("cycle compound text " + cycleCompound.ball_text);
const cycleList = Runtime.query_predicate(program, pc("ub_cycle_list/0"), []);
if (cycleList.status !== "uncaught") fail("cycle list status " + cycleList.status);
const lball = Runtime.deref(cycleList.state, cycleList.ball);
if (!lball || lball.tag !== "struct") fail("cycle list shape");
if (Runtime.deref(cycleList.state, lball.args[1]) !== lball) fail("cycle list sharing broken");
if (cycleList.ball_text !== "[1|...]") fail("cycle list text " + cycleList.ball_text);
const deep = Runtime.query_predicate(program, pc("ub_deep/0"), []);
if (deep.status !== "uncaught") fail("deep status");
if (deep.ball_text.indexOf("...") < 0) fail("deep unbounded " + deep.ball_text);
if (deep.ball_text.length > 2048) fail("deep too long");
const longBall = Runtime.query_predicate(program, pc("ub_long/0"), []);
if (longBall.status !== "uncaught") fail("long status");
if (longBall.ball_text.indexOf("...") < 0) fail("long unbounded " + longBall.ball_text);
const state = Runtime.new_state();
state.program = program;
const fid = intern("f");
const cell = V.Struct(fid, [null]);
cell.args[0] = cell;
state.ball = cell;
const direct = Runtime.query_outcome(program, state, false);
if (direct.status !== "uncaught") fail("direct cycle status");
if (direct.ball !== cell) fail("direct cycle ball replaced");
if (direct.ball.args[0] !== cell) fail("direct cycle sharing broken");
if (direct.ball_text !== "f(...)") fail("direct cycle text " + direct.ball_text);
const cons = intern("[|]");
const list = V.Struct(cons, [V.Int(1), null]);
list.args[1] = list;
state.ball = list;
const directList = Runtime.query_outcome(program, state, false);
if (directList.status !== "uncaught" || directList.ball !== list) fail("direct list");
if (directList.ball.args[1] !== list) fail("direct list sharing broken");
if (directList.ball_text !== "[1|...]") fail("direct list text " + directList.ball_text);
const orig = Runtime.ball_text;
Runtime.ball_text = function () { throw new Error("format boom"); };
state.ball = cell;
const fallback = Runtime.query_outcome(program, state, false);
Runtime.ball_text = orig;
if (fallback.status !== "uncaught") fail("format failure lost uncaught");
if (fallback.ball !== cell) fail("format failure replaced ball");
if (fallback.ball_text !== "<unprintable ball>") fail("format fallback " + fallback.ball_text);
const ordinary = Runtime.term_to_string(program, state, V.Atom(intern("ball")));
if (ordinary !== "ball") fail("ordinary term_to_string changed");
let dag = V.Atom(intern("z"));
for (let level = 0; level < 16; level++) {
  const args = [];
  for (let i = 0; i < 32; i++) args.push(dag);
  dag = V.Struct(intern("f"), args);
}
if (dag.args[0] !== dag.args[31]) fail("dag sharing missing");
let walk = dag;
for (let level = 0; level < 16; level++) {
  if (!walk || walk.tag !== "struct" || walk.args.length !== 32) fail("dag shape");
  if (walk.args[0] !== walk.args[1]) fail("dag sibling sharing broken");
  walk = walk.args[0];
}
state.ball = dag;
const t0 = Date.now();
const dagOut = Runtime.query_outcome(program, state, false);
const dagMs = Date.now() - t0;
if (dagOut.status !== "uncaught") fail("dag status");
if (dagOut.ball !== dag) fail("dag ball replaced");
if (dagOut.ball.args[0] !== dagOut.ball.args[31]) fail("dag outcome sharing broken");
if (typeof dagOut.ball_text !== "string" || dagOut.ball_text.length === 0) fail("dag text empty");
if (dagOut.ball_text.length > 2048) fail("dag text too long " + dagOut.ball_text.length);
if (dagOut.ball_text.length < 32) fail("dag text prefix too short " + dagOut.ball_text);
if (dagOut.ball_text.indexOf("f(") !== 0) fail("dag text prefix " + dagOut.ball_text);
if (dagOut.ball_text.indexOf(",") < 0) fail("dag text missing siblings " + dagOut.ball_text);
if (dagOut.ball_text.slice(-3) !== "...") fail("dag text missing marker " + dagOut.ball_text);
if (dagMs > 250) fail("dag render too slow " + dagMs);
function atom(name) { return V.Atom(intern(name)); }
function compound(name, args) { return V.Struct(intern(name), args); }
function jsList(items) {
  let tail = atom("[]");
  for (let i = items.length - 1; i >= 0; i--) tail = V.Struct(intern("[|]"), [items[i], tail]);
  return tail;
}
const errBall = compound("error", [
  compound("type_error", [atom("integer"), compound("foo", [atom("bar"), jsList([V.Int(1), V.Int(2), V.Int(3)])])]),
  compound("context", [compound("/", [atom("p"), V.Int(2)]), V.Unbound("Ctx")])
]);
state.ball = errBall;
const errOut = Runtime.query_outcome(program, state, false);
if (errOut.status !== "uncaught") fail("error ball status");
if (errOut.ball !== errBall) fail("error ball replaced");
if (errOut.ball_text !== "error(type_error(integer, foo(bar, [1, 2, 3])), context(/(p, 2), _Ctx))") fail("error ball text " + errOut.ball_text);
if (errOut.ball_text.indexOf("...") >= 0) fail("error ball truncated " + errOut.ball_text);
const exact = "a".repeat(2048);
state.ball = V.Atom(intern(exact));
const exactOut = Runtime.query_outcome(program, state, false);
if (exactOut.status !== "uncaught") fail("exact cap status");
if (exactOut.ball_text !== exact) fail("exact cap truncated " + exactOut.ball_text.length);
if (exactOut.ball_text.length !== 2048) fail("exact cap length " + exactOut.ball_text.length);
if (exactOut.ball_text.indexOf("...") >= 0) fail("exact cap has marker");
const over = "b".repeat(2049);
state.ball = V.Atom(intern(over));
const overOut = Runtime.query_outcome(program, state, false);
if (overOut.status !== "uncaught") fail("over cap status");
if (overOut.ball_text.length > 2048) fail("over cap too long " + overOut.ball_text.length);
if (overOut.ball_text.slice(-3) !== "...") fail("over cap missing marker " + overOut.ball_text);
if (overOut.ball_text === over) fail("over cap untruncated");
const huge = "x".repeat(5000);
state.ball = V.Atom(intern(huge));
const tHuge = Date.now();
const hugeOut = Runtime.query_outcome(program, state, false);
const hugeMs = Date.now() - tHuge;
if (hugeOut.status !== "uncaught") fail("huge atom status");
if (hugeOut.ball_text.length > 2048) fail("huge atom text too long " + hugeOut.ball_text.length);
if (hugeOut.ball_text.indexOf("...") < 0) fail("huge atom not truncated");
if (hugeMs > 250) fail("huge atom render too slow " + hugeMs);
if (Runtime.term_to_string(program, state, V.Atom(intern(huge))) !== huge) fail("ordinary huge atom term_to_string changed");
const cycleState = Runtime.new_state();
cycleState.program = program;
cycleState.bindings.A = V.Unbound("B");
cycleState.bindings.B = V.Unbound("A");
cycleState.ball = V.Unbound("A");
const t1 = Date.now();
const derefOut = Runtime.query_outcome(program, cycleState, false);
const derefMs = Date.now() - t1;
if (derefOut.status !== "uncaught") fail("deref cycle status");
if (derefOut.ball_text.length > 2048) fail("deref cycle text too long");
if (derefMs > 250) fail("deref cycle too slow " + derefMs);
const partial = Runtime.query_predicate(program, pc("ub_partial_miss/0"), []);
if (partial.status !== "uncaught") fail("partial miss status " + partial.status);
const pball = Runtime.deref(partial.state, partial.ball);
if (!pball || pball.tag !== "struct" || pball.args.length !== 2) fail("partial miss shape " + partial.ball_text);
const pleft = Runtime.deref(partial.state, pball.args[0]);
const pright = Runtime.deref(partial.state, pball.args[1]);
if (!pleft || pleft.tag !== "unbound") fail("partial miss first arg bound");
if (!pright || pright.tag !== "atom" || Runtime.string_of(program.intern_table, pright.id) !== "a") fail("partial miss second arg");
const matched = Runtime.query_predicate(program, pc("ub_partial_match/0"), []);
if (matched.status !== "true" || matched.state.ball) fail("partial match");
const outer = Runtime.query_predicate(program, pc("ub_partial_outer/0"), []);
if (outer.status !== "true" || outer.state.ball) fail("partial outer");
console.log(JSON.stringify({
  cycle_compound: cycleCompound.ball_text,
  cycle_list: cycleList.ball_text,
  deep: deep.ball_text,
  long: longBall.ball_text,
  fallback: fallback.ball_text,
  dag_ms: dagMs,
  dag_len: dagOut.ball_text.length,
  dag_prefix: dagOut.ball_text.slice(0, 48),
  error_ball: errOut.ball_text,
  exact_len: exactOut.ball_text.length,
  over_len: overOut.ball_text.length,
  partial: partial.ball_text
}));
',
    run_node_script(Dir, Script, Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    reject_stderr(Stderr),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.fallback == "<unprintable ball>"),
    assertion(Result.cycle_compound == "f(...)"),
    assertion(Result.cycle_list == "[1|...]"),
    assertion(Result.error_ball == "error(type_error(integer, foo(bar, [1, 2, 3])), context(/(p, 2), _Ctx))"),
    assertion(Result.exact_len == 2048),
    assertion(Result.over_len =< 2048),
    format('uncaught-ball bounded mode ~w compound=~q list=~q error=~q dag_len=~w exact=~w over=~w~n',
           [Mode, Result.cycle_compound, Result.cycle_list, Result.error_ball,
            Result.dag_len, Result.exact_len, Result.over_len]).

:- end_tests(js_wam_uncaught_ball).

test_wam_javascript_uncaught_ball :-
    run_tests(js_wam_uncaught_ball).

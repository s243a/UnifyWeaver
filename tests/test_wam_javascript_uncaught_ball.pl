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
:- use_module(library(http/json), [atom_json_dict/3]).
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

uncaught_preds([
    user:ub_miss/0, user:ub_rethrow/0, user:ub_later/0, user:ub_call/0,
    user:ub_vargoal/0, user:ub_findall/0, user:ub_forall/0,
    user:ub_low_help/0, user:ub_low_call/0, user:ub_fresh/0, user:ub_share/0,
    user:ub_fail/0, user:ub_caught/0, user:ub_recover/0, user:ub_plain_throw/0,
    user:ub_dispatch/0, user:ub_redo_member/1, user:ub_redo_guard/0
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
    ub_plain_throw, ub_dispatch
]).

false_queries([ub_fail]).
true_queries([ub_caught, ub_recover, ub_redo_guard]).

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
    reject_stderr(Stderr),
    assertion(Exit =:= 2),
    assertion(sub_string(Stdout, 0, 10, _, "uncaught: ")),
    assertion(\+ sub_string(Stdout, _, _, _, "false\n")),
    stdout_lines(Stdout, Lines),
    Lines = [Line],
    assertion(sub_string(Line, 0, 10, _, "uncaught: ")),
    format('uncaught-ball mode ~w pred ~w swi=~q exit=~w stdout=~q~n',
           [Mode, Pred, Swi, Exit, Stdout]).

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
    assertion(P == Q).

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
             assertion(Stdout == "uncaught: from_help\n"),
             profile_json(Stderr, Prof),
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
if (!miss.state.ball) fail("miss state lost ball");
if (Runtime.backtrack(miss.state) !== false) fail("uncaught state backtracked");
const reuse = Runtime.query_predicate(program, pc("ub_fail/0"), []);
if (reuse.status !== "false") fail("fresh state after uncaught " + reuse.status);
const caught = Runtime.query_predicate(program, pc("ub_caught/0"), []);
if (caught.status !== "true") fail("caught status " + caught.status);
const failed = Runtime.query_predicate(program, pc("ub_fail/0"), []);
if (failed.status !== "false" || failed.ball) fail("ordinary failure");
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
if (wrapper.ball_text !== "ball") fail("wrapper ball " + wrapper.ball_text);
if (M.ub_fail() !== false) fail("wrapper fail");
if (M.ub_caught() !== true) fail("wrapper caught");
const jsErr = new Error("JS WAM catch redo: drive guard exhausted");
if (Runtime.is_uncaught_ball_error(jsErr)) fail("fatal classified as ball");
const empty = Runtime.new_state();
empty.program = program;
if (Runtime.query_outcome(program, empty, false).status !== "false") fail("empty outcome");
console.log(JSON.stringify({
  miss: miss.ball_text,
  fresh: fresh.ball_text,
  share: share.ball_text,
  reuse: reuse.status,
  wrapper: wrapper && wrapper.name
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
Runtime.catch_drive_limit = 1;
const state = Runtime.new_state();
state.program = program;
state.pc = program.labels["ub_redo_guard/0"];
let message = "";
let name = "";
let prolog = false;
try { Runtime.run(program, state); } catch (err) {
  message = String(err && err.message || err);
  name = String(err && err.name || "");
  prolog = Runtime.is_uncaught_ball_error(err);
}
const outcome = Runtime.query_outcome(program, state, false);
console.log(JSON.stringify({
  message: message,
  name: name,
  prolog: prolog,
  ball: !!state.ball,
  status: outcome.status
}));
',
    run_node_script(Dir, Script, Exit, Stdout, _Stderr),
    assertion(Exit =:= 0),
    stdout_lines(Stdout, Lines),
    Lines = [Line|_],
    atom_json_dict(Line, Result, []),
    assertion(Result.message == "JS WAM catch redo: drive guard exhausted"),
    assertion(Result.prolog == false),
    assertion(Result.ball == false),
    assertion(Result.status == "false"),
    format('uncaught-ball fatal mode ~w message=~q prolog=~w ball=~w~n',
           [Mode, Result.message, Result.prolog, Result.ball]).

:- end_tests(js_wam_uncaught_ball).

test_wam_javascript_uncaught_ball :-
    run_tests(js_wam_uncaught_ball).

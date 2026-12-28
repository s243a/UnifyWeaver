:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Getline capture STATUS and the assigned mark
% (docs/design/PLAWK_SCALAR_VALUE_MODEL.md §5).
%
%   status = getline …   writes 1 / 0 / -1 into a numeric slot.
%   An UNEXECUTED capture must print "" (empty), not the type zero 0.
%   An EXECUTED EOF must print 0 (assigned), not "".
%
% Four states, pinned against gawk (LC_ALL=C):
%   - skipped / unexecuted assignment  -> ""
%   - executed EOF (0)                 -> 0
%   - executed success (1)             -> 1
%   - executed error (-1)              -> -1
%
% Covers all six capture shapes (file var/record, main var/record, pipe
% var/record), plus an admitted in-rule `if` whose join restores the mark
% across records (with a numeric copy `s = r` after the join).
%
% Discovery: named `tests/test_plawk_*.pl`, so `expand_file_name/2` and the
% IR corpus tool (`examples/plawk/scripts/ir_corpus.pl`) pick it up with the
% rest of the PLAWK baseline suites -- no separate registry entry.
%
% Usage:
%   LC_ALL=C PLAWK_CLANG_OPT=-O0 TMPDIR=/tmp/plawk-pr3-sandbox \
%     swipl -g run_tests -t halt tests/test_plawk_getline_status_unset.pl

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex), [make_directory_path/1]).
:- use_module('../examples/plawk/parser/plawk_parser').
:- use_module('../examples/plawk/codegen/llvm/plawk_native_codegen').

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

gawk_available :-
    catch(( process_create(path(gawk), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

% Counters accumulate across this suite's run_gawk_checked/6 calls (not reset
% per test -- a per-test setup would wipe the receipt).
oracle_count_inc(Key) :-
    ( nb_current(Key, N0), integer(N0) -> true ; N0 = 0 ),
    N1 is N0 + 1,
    nb_setval(Key, N1).

oracle_count_get(Executed, Skipped) :-
    ( nb_current(gawk_oracle_executed, Executed), integer(Executed) -> true
    ; Executed = 0
    ),
    ( nb_current(gawk_oracle_skipped, Skipped), integer(Skipped) -> true
    ; Skipped = 0
    ).

:- begin_tests(plawk_getline_status_unset).

% --- discovery --------------------------------------------------------------

% The PLAWK baseline / IR-corpus tooling discovers suites by the
% tests/test_plawk_*.pl glob -- this file must match, with no extra registry.
test(suite_is_discovered_by_plawk_test_glob) :-
    expand_file_name('tests/test_plawk_*.pl', Files),
    assertion(memberchk('tests/test_plawk_getline_status_unset.pl', Files)),
    !.

% --- trackability -----------------------------------------------------------

test(file_var_capture_status_is_tracked) :-
    Rules = [rule(always, [getline_capture(st, v, "f.txt")])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(st)], StatePlan),
    plawk_native_codegen:plawk_state_plan_tracked(StatePlan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(StatePlan, Slots),
    nth0(Index, Slots, scalar_counter(st)),
    assertion(memberchk(Index, Tracked)),
    !.

test(file_record_capture_status_is_tracked) :-
    Rules = [rule(always, [getline_file_record_capture(st, "f.txt")])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(st)], StatePlan),
    plawk_native_codegen:plawk_state_plan_tracked(StatePlan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(StatePlan, Slots),
    nth0(Index, Slots, scalar_counter(st)),
    assertion(memberchk(Index, Tracked)),
    !.

test(main_and_pipe_capture_status_are_tracked) :-
    forall(member(Action,
            [ getline_main_record_capture(st),
              getline_main_var_capture(st, v),
              getline_pipe_record_capture(st, "true"),
              getline_pipe_capture(st, v, "true")
            ]),
        ( Rules = [rule(always, [Action])],
          plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(st)], Plan),
          plawk_native_codegen:plawk_state_plan_tracked(Plan, Tracked),
          plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
          nth0(Index, Slots, scalar_counter(st)),
          assertion(memberchk(Index, Tracked))
        )),
    !.

% --- four states (file var capture), gawk oracle ----------------------------

% Unexecuted: empty stdin, rule body never runs; END print is "".
test(unexecuted_empty_input_end_prints_empty,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'one.txt', "hello\n", Side),
    format(atom(Src),
        "{ r = getline v < \"~w\" } END { print r }\n", [Side]),
    run_gawk_checked(Dir, 'gue', Src, "", "\n", 0),
    !.

% Unexecuted: never-matching pattern; body and END both print "".
% (A bare `if (0)` is not in the scalar-if grammar; a dead pattern is.)
test(unexecuted_skipped_branch_prints_empty,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'skip_side.txt', "hello\n", Side),
    format(atom(Src),
        "$1 == \"NOPE\" { r = getline v < \"~w\" } { print r } END { print r }\n",
        [Side]),
    run_gawk_checked(Dir, 'gsk', Src, "t\n", "\n\n", 0),
    !.

% Executed EOF: empty side file, rule runs; status is assigned 0.
test(executed_eof_prints_zero, [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'empty.txt', "", Side),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r } END { print r }\n", [Side]),
    run_gawk_checked(Dir, 'gef', Src, "t\n", "0\n0\n", 0),
    !.

% Executed success: status 1.
test(executed_success_prints_one, [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'ok.txt', "line\n", Side),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r, v } END { print r }\n", [Side]),
    run_gawk_checked(Dir, 'gok', Src, "t\n", "1 line\n1\n", 0),
    !.

% Executed error: missing file, status -1.
test(executed_error_prints_minus_one, [condition(clang_available)]) :-
    odir(Dir),
    directory_file_path(Dir, 'missing_no_such.txt', Missing),
    ( exists_file(Missing) -> delete_file(Missing) ; true ),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r } END { print r }\n", [Missing]),
    run_gawk_checked(Dir, 'ger', Src, "t\n", "-1\n-1\n", 0),
    !.

% Record-target file capture has the same mark rule for its status.
test(file_record_capture_unexecuted_and_eof,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'rec_empty.txt', "", Empty),
    data_file(Dir, 'rec_one.txt', "x\n", One),
    format(atom(SrcEmptyIn),
        "{ r = getline < \"~w\" } END { print r }\n", [One]),
    run_gawk_checked(Dir, 'gru', SrcEmptyIn, "", "\n", 0),
    format(atom(SrcEof),
        "{ r = getline < \"~w\"; print r } END { print r }\n", [Empty]),
    run_gawk_checked(Dir, 'gre', SrcEof, "t\n", "0\n0\n", 0),
    !.

% Pipe var capture: success and unexecuted END.
test(pipe_var_capture_success_and_unexecuted,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcOk = "{ r = \"printf hi\" | getline v; print r, v } END { print r }\n",
    run_gawk_checked(Dir, 'gpok', SrcOk, "t\n", "1 hi\n1\n", 0),
    SrcSkip =
        "$1 == \"NOPE\" { r = \"printf hi\" | getline v } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'gpsk', SrcSkip, "t\n", "\n\n", 0),
    !.

% Main-input var capture: getline consumes the next record from the shared
% stream, so input "a\\nb\\n" yields one rule firing (record a, v=b).
test(main_var_capture_success_and_skip,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcOk = "{ r = getline v; print r, v, $0 }\n",
    run_gawk_checked(Dir, 'gmok', SrcOk, "a\nb\n", "1 b a\n", 0),
    SrcSkip =
        "$1 == \"NOPE\" { r = getline v } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'gmsk', SrcSkip, "a\n", "\n\n", 0),
    !.

% --- remaining 2/6 shapes: main/pipe RECORD-target captures -----------------

% `r = getline` (record target): replaces $0 on success; EOF leaves $0 and
% assigns status 0. Empty stdin leaves r unset.
test(main_record_capture_skip_success_eof,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcSkip =
        "$1 == \"NOPE\" { r = getline } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'mrs', SrcSkip, "a\n", "\n\n", 0),
    SrcEmpty = "{ r = getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'mre', SrcEmpty, "", "\n", 0),
    SrcOk = "{ r = getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'mrok', SrcOk, "a\nb\nc\n", "1 b\n0 c\n0\n", 0),
    SrcEof = "{ r = getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'mrf', SrcEof, "only\n", "0 only\n0\n", 0),
    !.

% `r = "cmd" | getline` (record target): success replaces $0; empty command
% output is EOF status 0 with $0 preserved; unexecuted stays "".
test(pipe_record_capture_skip_success_eof,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcSkip =
        "$1 == \"NOPE\" { r = \"printf hi\" | getline } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'prs', SrcSkip, "t\n", "\n\n", 0),
    SrcEmpty = "{ r = \"printf hi\" | getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'pre', SrcEmpty, "", "\n", 0),
    SrcOk = "{ r = \"printf hi\" | getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'prok', SrcOk, "t\n", "1 hi\n1\n", 0),
    SrcEof = "{ r = \"true\" | getline; print r, $0 } END { print r }\n",
    run_gawk_checked(Dir, 'prf', SrcEof, "t\n", "0 t\n0\n", 0),
    !.

% --- admitted in-rule if / zero-pass while ---------------------------------

% Real admitted `if ($1 == "do")` inside a rule (not an unmatched pattern).
% Across records: unset before execution, assigned 0 after EOF, preserved when
% the branch subsequently skips. Copy `s = r` after the join carries the mark.
test(in_rule_if_join_restores_mark_with_copy,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'if_empty.txt', "", Side),
    format(atom(Src),
"{
  print \"pre\", r, s;
  if ($1 == \"do\") {
    r = getline v < \"~w\";
  }
  s = r;
  print \"post\", r, s;
}
END { print \"end\", r, s }
", [Side]),
    Want = "pre  \npost  \npre  \npost 0 0\npre 0 0\npost 0 0\nend 0 0\n",
    run_gawk_checked(Dir, 'gif', Src, "a\ndo\nb\n", Want, 0),
    !.

% Zero-pass `while (n > 0)` inside a rule: body never runs (n unset reads as 0
% in numeric compare), so r stays unset across records and in END.
test(in_rule_while_zero_pass_leaves_status_unset,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'while_empty.txt', "", Side),
    format(atom(Src),
"{
  print \"pre\", r;
  while (n > 0) {
    r = getline v < \"~w\";
    n--;
  }
  print \"post\", r;
}
END { print \"end\", r }
", [Side]),
    Want = "pre \npost \npre \npost \nend \n",
    run_gawk_checked(Dir, 'gwh', Src, "a\nb\n", Want, 0),
    !.

% --- oracle receipt (last runtime-gated test) -------------------------------

% Distinguishes live gawk comparisons from skips. When gawk is on PATH every
% earlier run_gawk_checked call must have executed the oracle (skipped=0).
test(gawk_oracle_executed_vs_skipped_receipt,
        [condition(clang_available)]) :-
    oracle_count_get(Executed, Skipped),
    ( gawk_available -> GawkOn = yes ; GawkOn = no ),
    format(user_error,
        "~n[gawk oracle receipt] executed=~w skipped=~w gawk_available=~w~n",
        [Executed, Skipped, GawkOn]),
    (   GawkOn == yes
    ->  assertion(Executed > 0),
        assertion(Skipped =:= 0)
    ;   assertion(Executed =:= 0),
        assertion(Skipped > 0)
    ),
    !.

:- end_tests(plawk_getline_status_unset).

% --- helpers ---------------------------------------------------------------

odir(Dir) :-
    current_prolog_flag(tmp_dir, Tmp),
    directory_file_path(Tmp, 'uw_plawk_getline_status_unset', Dir),
    ( exists_directory(Dir) -> true ; make_directory_path(Dir) ).

data_file(Dir, Name, Contents, Path) :-
    directory_file_path(Dir, Name, Path),
    setup_call_cleanup(open(Path, write, S, [encoding(utf8)]),
        write(S, Contents), close(S)).

%% run_gawk_checked(+Dir, +Name, +Src, +Input, +Expected, +ExpectedRC)
%  Build and run plawk; assert stdout Expected and exit status ExpectedRC.
%  When gawk is on PATH, also assert gawk (LC_ALL=C) produces Expected (and
%  counts an executed oracle); otherwise count a skipped oracle.
run_gawk_checked(Dir, Name, Src, Input, Expected, ExpectedRC) :-
    (   gawk_available
    ->  gawk_run(Dir, Name, Src, Input, GawkOut, GawkRC),
        oracle_count_inc(gawk_oracle_executed),
        ( GawkOut == Expected, GawkRC == ExpectedRC
        -> true
        ;  format(user_error,
               "~n[gawk oracle] ~w~n  got      ~q rc=~w~n  expected ~q rc=~w~n",
               [Src, GawkOut, GawkRC, Expected, ExpectedRC]),
           fail
        )
    ;   oracle_count_inc(gawk_oracle_skipped)
    ),
    plawk_run(Dir, Name, Src, Input, Out, RC),
    ( Out == Expected, RC == ExpectedRC
    -> true
    ;  format(user_error,
           "~n~w~n  got      ~q rc=~w~n  expected ~q rc=~w~n",
           [Src, Out, RC, Expected, ExpectedRC]),
       fail
    ).

plawk_run(Dir, Name, Src, Input, Out, RC) :-
    directory_file_path(Dir, Name, Prog0),
    atom_concat(Prog0, '.plawk', Prog),
    setup_call_cleanup(open(Prog, write, S, [encoding(utf8)]),
        write(S, Src), close(S)),
    atom_concat(Prog0, '_bin', Bin),
    ( exists_file(Bin) -> delete_file(Bin) ; true ),
    process_create(path(swipl),
        ['examples/plawk/bin/plawk', build, Prog, '-o', Bin],
        [stdout(null), stderr(std), process(BPid)]),
    process_wait(BPid, exit(0)),
    process_create(Bin, [],
        [stdin(pipe(In)), stdout(pipe(RS)), stderr(std), process(RPid)]),
    format(In, "~w", [Input]),
    close(In),
    read_string(RS, _, Out),
    close(RS),
    process_wait(RPid, exit(RC)).

gawk_run(Dir, Name, Src, Input, Out, RC) :-
    directory_file_path(Dir, Name, Prog0),
    atom_concat(Prog0, '_gawk.awk', Awk),
    setup_call_cleanup(open(Awk, write, S, [encoding(utf8)]),
        write(S, Src), close(S)),
    process_create(path(gawk), ['-f', Awk],
        [stdin(pipe(In)), stdout(pipe(RS)), stderr(null),
         environment(['LC_ALL'='C']), process(Pid)]),
    format(In, "~w", [Input]),
    close(In),
    read_string(RS, _, Out),
    close(RS),
    process_wait(Pid, exit(RC)).

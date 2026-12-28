:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Getline capture STATUS and the assigned mark
% (docs/design/PLAWK_SCALAR_VALUE_MODEL.md §5).
%
%   status = getline var < "file"   writes 1 / 0 / -1 into a numeric slot.
%   An UNEXECUTED capture must print "" (empty), not the type zero 0.
%   An EXECUTED EOF must print 0 (assigned), not "".
%
% Four states, pinned against gawk (LC_ALL=C):
%   - skipped / unexecuted assignment  -> ""
%   - executed EOF (0)                 -> 0
%   - executed success (1)             -> 1
%   - executed error (-1)              -> -1
%
% Empty input so the rule body never runs is the same "unexecuted" case as a
% skipped branch. END prints of a status written only under a dead rule used to
% print 0 because the capture row did not store @plawk_slot_assigned.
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

:- begin_tests(plawk_getline_status_unset).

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
    run_gawk_checked(Dir, 'gue', Src, "", "\n"),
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
    run_gawk_checked(Dir, 'gsk', Src, "t\n", "\n\n"),
    !.

% Executed EOF: empty side file, rule runs; status is assigned 0.
test(executed_eof_prints_zero, [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'empty.txt', "", Side),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r } END { print r }\n", [Side]),
    run_gawk_checked(Dir, 'gef', Src, "t\n", "0\n0\n"),
    !.

% Executed success: status 1.
test(executed_success_prints_one, [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'ok.txt', "line\n", Side),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r, v } END { print r }\n", [Side]),
    run_gawk_checked(Dir, 'gok', Src, "t\n", "1 line\n1\n"),
    !.

% Executed error: missing file, status -1.
test(executed_error_prints_minus_one, [condition(clang_available)]) :-
    odir(Dir),
    directory_file_path(Dir, 'missing_no_such.txt', Missing),
    ( exists_file(Missing) -> delete_file(Missing) ; true ),
    format(atom(Src),
        "{ r = getline v < \"~w\"; print r } END { print r }\n", [Missing]),
    run_gawk_checked(Dir, 'ger', Src, "t\n", "-1\n-1\n"),
    !.

% Record-target capture has the same mark rule for its status.
test(file_record_capture_unexecuted_and_eof,
        [condition(clang_available)]) :-
    odir(Dir),
    data_file(Dir, 'rec_empty.txt', "", Empty),
    data_file(Dir, 'rec_one.txt', "x\n", One),
    format(atom(SrcEmptyIn),
        "{ r = getline < \"~w\" } END { print r }\n", [One]),
    run_gawk_checked(Dir, 'gru', SrcEmptyIn, "", "\n"),
    format(atom(SrcEof),
        "{ r = getline < \"~w\"; print r } END { print r }\n", [Empty]),
    run_gawk_checked(Dir, 'gre', SrcEof, "t\n", "0\n0\n"),
    !.

% Pipe capture: success and unexecuted END.
test(pipe_capture_success_and_unexecuted,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcOk = "{ r = \"printf hi\" | getline v; print r, v } END { print r }\n",
    run_gawk_checked(Dir, 'gpok', SrcOk, "t\n", "1 hi\n1\n"),
    SrcSkip =
        "$1 == \"NOPE\" { r = \"printf hi\" | getline v } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'gpsk', SrcSkip, "t\n", "\n\n"),
    !.

% Main-input capture: getline consumes the next record from the shared stream,
% so input "a\\nb\\n" yields one rule firing (record a, v=b). Skip stays "".
test(main_var_capture_success_and_skip,
        [condition(clang_available)]) :-
    odir(Dir),
    SrcOk = "{ r = getline v; print r, v, $0 }\n",
    run_gawk_checked(Dir, 'gmok', SrcOk, "a\nb\n", "1 b a\n"),
    SrcSkip =
        "$1 == \"NOPE\" { r = getline v } { print r } END { print r }\n",
    run_gawk_checked(Dir, 'gmsk', SrcSkip, "a\n", "\n\n"),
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

%% run_gawk_checked(+Dir, +Name, +Src, +Input, +Expected)
%  Build and run plawk; assert Expected. When gawk is on PATH, also assert that
%  gawk (LC_ALL=C) produces the same Expected, so the pin cannot drift silently.
run_gawk_checked(Dir, Name, Src, Input, Expected) :-
    (   gawk_available
    ->  gawk_run(Dir, Name, Src, Input, GawkOut),
        ( GawkOut == Expected
        -> true
        ;  format(user_error,
               "~n[gawk oracle] ~w~n  got      ~q~n  expected ~q~n",
               [Src, GawkOut, Expected]),
           fail
        )
    ;   true
    ),
    plawk_run(Dir, Name, Src, Input, Out, RC),
    ( Out == Expected, RC == 0
    -> true
    ;  format(user_error, "~n~w~n  got      ~q rc=~w~n  expected ~q~n",
           [Src, Out, RC, Expected]),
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

gawk_run(Dir, Name, Src, Input, Out) :-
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
    process_wait(Pid, exit(0)).

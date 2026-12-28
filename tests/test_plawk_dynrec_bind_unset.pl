:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% dynrec_bind and the assigned mark (docs/design/PLAWK_SCALAR_VALUE_MODEL.md §5).
%
%   (n, m) = dyncall@rec(...) as (i64 i64)
%
% writes typed scalar slots. An UNEXECUTED bind must print "" (empty), not the
% type zero 0. When the bind action runs, the record-slot array is zero-init'd
% before the call, and a failed call leaves those zeros -- so success AND failure
% both assign (including an assigned 0). Never mark a slot on a path that retains
% an unset value.
%
% Pins (PLAWK-specified; not a gawk surface):
%   - skipped / unexecuted bind              -> ""
%   - successful bind                        -> assigned values (incl. 0)
%   - failed bind call                       -> assigned 0 (zero-init)
%   - multi-slot + earlier assigned value    -> earlier value preserved when skipped
%
% Usage:
%   LC_ALL=C PLAWK_CLANG_OPT=-O0 TMPDIR=/tmp/plawk-dynrec-sandbox \
%     swipl -g run_tests -t halt tests/test_plawk_dynrec_bind_unset.pl

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex), [make_directory_path/1]).
:- use_module('../examples/plawk/parser/plawk_parser').
:- use_module('../examples/plawk/codegen/llvm/plawk_native_codegen').
:- use_module('../src/unifyweaver/targets/wam_llvm_target').

% rec(X) -> pair(X, X+1): both fields i64.
rec(X, pair(X, Y)) :- Y is X + 1.

% zeros(_) -> pair(0, 0): successful bind of assigned zeros.
zeros(_X, pair(0, 0)).

% failrec/2 always fails: the record shim returns false; slots keep zero-init.
failrec(_X, _R) :- fail.

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(plawk_dynrec_bind_unset).

% --- trackability -----------------------------------------------------------

% A dynrec_bind stores the mark itself (plawk_unset_marking_action/2), so its
% numeric bind names are tracked.
test(dynrec_bind_names_are_tracked) :-
    Rules = [rule(always,
        [dynrec_bind([n, m], dyncall_named(rec, [field(1)]), [i64, i64])])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(n), var(m)], Plan),
    plawk_native_codegen:plawk_state_plan_tracked(Plan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
    nth0(Ni, Slots, scalar_counter(n)),
    nth0(Mi, Slots, scalar_counter(m)),
    assertion(memberchk(Ni, Tracked)),
    assertion(memberchk(Mi, Tracked)),
    !.

% Mixed i64/f64 bind: both names tracked (double slots use the same mark).
test(dynrec_bind_double_name_is_tracked) :-
    Rules = [rule(always,
        [dynrec_bind([n, half], dyncall_named(rec, [field(1)]), [i64, f64])])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(n), var(half)], Plan),
    plawk_native_codegen:plawk_state_plan_tracked(Plan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
    nth0(Ni, Slots, scalar_counter(n)),
    nth0(Hi, Slots, scalar_double(half)),
    assertion(memberchk(Ni, Tracked)),
    assertion(memberchk(Hi, Tracked)),
    !.

% Mark store lands in the driver IR for a bind that can be skipped.
test(dynrec_bind_emits_assigned_mark, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } }\n\c
         END { print n, m }\n", [Wamo]),
    plawk_parse_string(Src, Program),
    plawk_program_native_driver_ir(Program, stdin_or_argv,
        [wam_vm(10, 10)], IR),
    assertion(once(sub_atom(IR, _, _, _, '@plawk_slot_assigned'))),
    assertion(once(sub_atom(IR, _, _, _, 'store i1 true'))),
    !.

% --- skipped / unexecuted ---------------------------------------------------

% Empty input: rule body never runs; END print is "" "".
test(unexecuted_empty_input_end_prints_empty,
        [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@rec($1) as (i64 i64) }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbeu', Src, [], " \n"),
    !.

% Admitted if: guard never true, bind skipped; body + END print "" "".
test(skipped_admitted_if_prints_empty, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    % -3 and -1 never enter the then-branch.
    build_run_i64(Dir, 'dbsk', Src, [-3, -1], " \n \n \n"),
    !.

% --- successful bind (including assigned 0) ---------------------------------

% Successful destructure: rec(3)->(3,4), rec(5)->(5,6); print per record + END.
test(successful_bind_prints_values, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@rec($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbsuc', Src, [3, 5], "3 4\n5 6\n5 6\n"),
    !.

% Successful bind of zeros: assigned 0 must print "0", not "".
test(successful_bind_of_zero_prints_zero, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@zeros($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbz', Src, [9], "0 0\n0 0\n"),
    !.

% --- failed bind call -------------------------------------------------------

% Predicate fails: shim returns false; zero-init remains; mark is set because
% the bind action ran. Print assigned 0, not "" (and not a false unset mark).
test(failed_bind_call_prints_assigned_zero, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@failrec($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbfail', Src, [1], "0 0\n0 0\n"),
    !.

% --- multi-slot + earlier assigned value ------------------------------------

% n assigned before a skipped bind; m only written by the bind. When the if
% skips: n keeps 42, m stays unset "". When the if runs: both get bind values.
test(earlier_assigned_preserved_when_bind_skipped,
        [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { n = 42 ; if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    % -2: skip bind -> "42 "; 3: bind -> "3 4"; END after last: "3 4"
    build_run_i64(Dir, 'dbprev', Src, [-2, 3], "42 \n3 4\n3 4\n"),
    !.

% Both slots from one bind; one was assigned earlier, the other was not.
% After a successful bind both print; after only the earlier assign + skip,
% the unbound half stays "".
test(multi_slot_partial_prior_assignment, [condition(clang_available)]) :-
    db_dir(Dir),
    ensure_wamo(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { m = 7 ; if ($1 > 10) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n",
        [Wamo]),
    % 5: skip -> " 7"; 11: bind rec(11)=(11,12) -> "11 12"; END -> "11 12"
    build_run_i64(Dir, 'dbpart', Src, [5, 11], " 7\n11 12\n11 12\n"),
    !.

:- end_tests(plawk_dynrec_bind_unset).

% --- helpers ---------------------------------------------------------------

db_dir(Dir) :-
    current_prolog_flag(tmp_dir, Tmp),
    directory_file_path(Tmp, 'uw_plawk_dynrec_bind_unset', Dir),
    ( exists_directory(Dir) -> true ; make_directory_path(Dir) ).

ensure_wamo(Dir) :-
    directory_file_path(Dir, 'rec.wamo', Wamo),
    ( exists_file(Wamo)
    -> true
    ;  write_wam_object(
           [user:rec/2, user:zeros/2, user:failrec/2],
           [wamo_entries([rec/2, zeros/2, failrec/2])],
           Wamo)
    ).

write_prog(Dir, Name, Text) :-
    directory_file_path(Dir, Name, Path),
    setup_call_cleanup(
        open(Path, write, Out, [encoding(utf8)]),
        write(Out, Text),
        close(Out)).

write_i64_le(Out, V) :-
    V64 is V /\ 0xFFFFFFFFFFFFFFFF,
    forall(between(0, 7, I),
        ( Byte is (V64 >> (8 * I)) /\ 0xFF, put_byte(Out, Byte) )).

write_i64_records(Path, Values) :-
    setup_call_cleanup(
        open(Path, write, Out, [type(binary)]),
        forall(member(V, Values), write_i64_le(Out, V)),
        close(Out)).

build_run_i64(Dir, Name, Src, Values, Expected) :-
    write_prog(Dir, Name, Src),
    directory_file_path(Dir, Name, Prog),
    atom_concat(Prog, '_bin', Bin),
    ( exists_file(Bin) -> delete_file(Bin) ; true ),
    cli([build, Prog, '-o', Bin], _, 0),
    atom_concat(Prog, '_in.bin', Input),
    write_i64_records(Input, Values),
    run_bin(Bin, [Input], Out, 0),
    ( Out == Expected
    -> true
    ;  format(user_error, "~n~w~n  got      ~q~n  expected ~q~n",
           [Src, Out, Expected]),
       fail
    ).

cli(Args, Out, ExpectedStatus) :-
    process_create(path(swipl), ['examples/plawk/bin/plawk' | Args],
        [stdout(pipe(S)), stderr(std), process(Pid)]),
    read_string(S, _, Out),
    close(S),
    process_wait(Pid, exit(Status)),
    assertion(Status == ExpectedStatus).

run_bin(Bin, Args, Out, ExpectedStatus) :-
    process_create(Bin, Args,
        [stdout(pipe(S)), stderr(std), process(Pid)]),
    read_string(S, _, Out),
    close(S),
    process_wait(Pid, exit(Status)),
    assertion(Status == ExpectedStatus).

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
% before the call. Atomic failures (predicate fail, arity mismatch, non-compound)
% leave those zeros; a mid-deserialize type mismatch may leave earlier fields
% already written (pinned below). Success AND every executed bind path mark the
% numeric bind names. Never mark a slot on a path that retains an unset value.
%
% Pins (PLAWK-specified; not a gawk surface):
%   - skipped / unexecuted bind              -> ""
%   - successful bind                        -> assigned values (incl. 0 / 0.0)
%   - atomic failed bind                     -> assigned 0
%   - mid-field type mismatch after valid 1st -> first kept, rest zero-init
%   - multi-slot + earlier assigned value    -> earlier value preserved when skipped
%   - success then later skipped record      -> prior assigned values preserved
%   - failed bind after earlier assignments  -> overwritten by bind loads
%   - mixed i64/f64, str(P,L) mark IR, runtime-source dyncall_at
%
% Fixture: suite setup always regenerates a fresh unique dir + rec.wamo from
% the current clauses (never reuses a prior TMPDIR build).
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

% recf(X) -> pair(X, X+0.5): mixed i64/f64.
recf(X, pair(X, H)) :- H is X + 0.5.

% zeros(_) -> pair(0, 0): successful bind of assigned i64 zeros.
zeros(_X, pair(0, 0)).

% zf64(_) -> pair(0, 0.0): successful mixed bind including assigned 0.0.
% Float via is/2 (WAMO rejects float_constant in compound args).
zf64(_X, pair(0, Z)) :- Z is 0.0.

% failrec/2 always fails: atomic failure; slots keep zero-init.
failrec(_X, _R) :- fail.

% badarity/2 returns arity-1 when the bind expects 2: atomic failure before
% the field loop (slots stay zero-init).
badarity(X, only(X)).

% badtype/2 returns (i64, atom) when the bind expects (i64, f64): first field
% is written, then type mismatch fails -- NOT an all-zero failure.
badtype(X, pair(X, hello)).

% info(X) -> tag(X, big/small): i64 + string for str(P,L) / record-view pins.
info(X, tag(X, N)) :- ( X > 100 -> N = big ; N = small ).

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(plawk_dynrec_bind_unset, [setup(db_suite_setup)]).

% --- trackability -----------------------------------------------------------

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

test(dynrec_bind_double_name_is_tracked) :-
    Rules = [rule(always,
        [dynrec_bind([n, half], dyncall_named(recf, [field(1)]), [i64, f64])])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules, [var(n), var(half)], Plan),
    plawk_native_codegen:plawk_state_plan_tracked(Plan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
    nth0(Ni, Slots, scalar_counter(n)),
    nth0(Hi, Slots, scalar_double(half)),
    assertion(memberchk(Ni, Tracked)),
    assertion(memberchk(Hi, Tracked)),
    !.

% str(P,L) halves are i64 counters and are tracked (mark when the bind runs).
test(dynrec_bind_string_halves_are_tracked) :-
    Rules = [rule(always,
        [dynrec_bind([n, str(sp, sl)], dyncall_named(info, [field(1)]),
            [i64, string])])],
    plawk_native_codegen:plawk_scalar_state_plan(Rules,
        [var(n), var(sp), var(sl)], Plan),
    plawk_native_codegen:plawk_state_plan_tracked(Plan, Tracked),
    plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
    nth0(Ni, Slots, scalar_counter(n)),
    nth0(Pi, Slots, scalar_counter(sp)),
    nth0(Li, Slots, scalar_counter(sl)),
    assertion(memberchk(Ni, Tracked)),
    assertion(memberchk(Pi, Tracked)),
    assertion(memberchk(Li, Tracked)),
    !.

% Mark store lands in the driver IR for a bind that can be skipped.
% BASE-FAILING PIN: on f98a215 (pre-mark) this IR has no dynrec mark stores;
% skipped runtime printed type zeros "0 0" (see agent base-fail receipt).
test(dynrec_bind_emits_assigned_mark, [condition(clang_available)]) :-
    db_dir(Dir),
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

% str(P,L): both halves emit mark stores (length slot included -- do not rely
% on the pointer's numeric address). Direct mark IR pin.
test(dynrec_bind_string_halves_emit_mark_ir, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(WamoS), '~w', [Wamo]),
    Bind = dynrec_bind([n, str(sp, sl)], dyncall_named(info, [field(1)]),
        [i64, string]),
    Rules = [rule(always, [if(field_cmp(1, gt, 0), [Bind], [])])],
    Program = program(
        [begin([set(var('BINFMT'), string("i64")),
                set(var('DYNLOAD'), string(WamoS))])],
        Rules,
        [end([print([var(sl)])])]),
    plawk_program_native_driver_ir(Program, stdin_or_argv,
        [wam_vm(10, 10)], IR),
    plawk_native_codegen:plawk_scalar_state_plan(Rules,
        [var(n), var(sp), var(sl)], Plan),
    plawk_native_codegen:plawk_state_plan_slots(Plan, Slots),
    nth0(Pi, Slots, scalar_counter(sp)),
    nth0(Li, Slots, scalar_counter(sl)),
    % Assigned-mark GEP encodes the slot index; both halves must be marked.
    format(atom(NeedleP), 'i64 ~w\n  store i1 true', [Pi]),
    format(atom(NeedleL), 'i64 ~w\n  store i1 true', [Li]),
    assertion(once(sub_atom(IR, _, _, _, '@plawk_slot_assigned'))),
    assertion(once(sub_atom(IR, _, _, _, NeedleP))),
    assertion(once(sub_atom(IR, _, _, _, NeedleL))),
    !.
% --- skipped / unexecuted ---------------------------------------------------

% BASE-FAILING RUNTIME PIN: on base f98a215 skipped prints "0 0\n0 0\n0 0\n".
test(unexecuted_empty_input_end_prints_empty,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@rec($1) as (i64 i64) }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbeu', Src, [], " \n"),
    !.

test(skipped_admitted_if_prints_empty, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbsk', Src, [-3, -1], " \n \n \n"),
    !.

% --- successful bind (including assigned 0 / 0.0) ---------------------------

test(successful_bind_prints_values, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@rec($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbsuc', Src, [3, 5], "3 4\n5 6\n5 6\n"),
    !.

test(successful_bind_of_zero_prints_zero, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@zeros($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbz', Src, [9], "0 0\n0 0\n"),
    !.

% Mixed i64/f64 runtime including assigned 0.0 (not just state-plan typing).
test(successful_mixed_i64_f64_including_zero,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, half) = dyncall@recf($1) as (i64 f64) ; print n, half }\n\c
         { (z, zf) = dyncall@zf64($1) as (i64 f64) ; print z, zf }\n\c
         END { print n, half, z, zf }\n", [Wamo]),
    % recf(4)->(4,4.5); zf64->(0,0.0); END repeats last.
    build_run_i64(Dir, 'dbmix', Src, [4], "4 4.5\n0 0\n4 4.5 0 0\n"),
    !.

% --- failed bind call -------------------------------------------------------

% Atomic failure (predicate fail): zeros + mark.
test(failed_bind_call_prints_assigned_zero, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, m) = dyncall@failrec($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbfail', Src, [1], "0 0\n0 0\n"),
    !.

% Atomic failure (arity mismatch before field loop): zeros + mark.
test(failed_bind_arity_mismatch_prints_assigned_zero,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, half) = dyncall@badarity($1) as (i64 f64) ; print n, half }\n\c
         END { print n, half }\n", [Wamo]),
    build_run_i64(Dir, 'dbarity', Src, [7], "0 0\n0 0\n"),
    !.

% Non-atomic: valid first field written, then type mismatch. Pre-existing
% semantics: first field keeps its value; second stays zero-init. Mark still
% set because the bind action ran. Do NOT rewrite this to all-zeros.
test(failed_bind_type_mismatch_after_valid_first_field,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { (n, half) = dyncall@badtype($1) as (i64 f64) ; print n, half }\n\c
         END { print n, half }\n", [Wamo]),
    build_run_i64(Dir, 'dbtype', Src, [7], "7 0\n7 0\n"),
    !.

% --- multi-slot + earlier assigned / success-then-skip ----------------------

test(earlier_assigned_preserved_when_bind_skipped,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { n = 42 ; if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbprev', Src, [-2, 3], "42 \n3 4\n3 4\n"),
    !.

test(multi_slot_partial_prior_assignment, [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { m = 7 ; if ($1 > 10) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n",
        [Wamo]),
    build_run_i64(Dir, 'dbpart', Src, [5, 11], " 7\n11 12\n11 12\n"),
    !.

% Successful bind, then a later record skips: marks are monotonic, so prior
% assigned values remain (not cleared back to unset).
test(successful_then_skipped_preserves_assigned,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { if ($1 > 0) { (n, m) = dyncall@rec($1) as (i64 i64) } ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    % 3 -> assign 3 4; -1 -> skip, keep 3 4; END -> 3 4
    build_run_i64(Dir, 'dbsucskip', Src, [3, -1], "3 4\n3 4\n3 4\n"),
    !.

% Earlier assignments, then a failed bind overwrites with zero-init loads.
test(failed_bind_after_earlier_assignments,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { n = 42 ; m = 7 ; (n, m) = dyncall@failrec($1) as (i64 i64) ; print n, m }\n\c
         END { print n, m }\n", [Wamo]),
    build_run_i64(Dir, 'dbfailprev', Src, [1], "0 0\n0 0\n"),
    !.

% --- runtime-source call form + string text ---------------------------------

% dyncall_at@name(path, args): same unset/assigned transition via the shared
% dynrec_bind walker row.
test(runtime_source_dyncall_at_unset_and_assigned,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" }\n\c
         { if ($1 > 0) { (n, half) = dyncall_at@recf(\"~w\", $1) as (i64 f64) } ; print n, half }\n\c
         END { print n, half }\n", [Wamo]),
    % -1 skip -> " "; 4 assign -> "4 4.5"; END -> "4 4.5"
    build_run_i64(Dir, 'dbat', Src, [-1, 4], " \n4 4.5\n4 4.5\n"),
    !.

% Record-view string field: emitted text when executed; skipped view body
% emits nothing. str(P,L) mark IR covered above (length half included).
test(string_view_emits_text_only_when_executed,
        [condition(clang_available)]) :-
    db_dir(Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    format(string(Src),
        "BEGIN { BINFMT = \"i64\" ; DYNLOAD = \"~w\" }\n\c
         { if ($1 > 0) { dyncall@info($1) as (i64 string) { print $2 } } }\n\c
         END { print \"done\" }\n", [Wamo]),
    % -2 skip (no text); 5 -> "small"; 200 -> "big"; END done
    build_run_i64(Dir, 'dbstr', Src, [-2, 5, 200], "small\nbig\ndone\n"),
    !.

:- end_tests(plawk_dynrec_bind_unset).

% --- helpers ---------------------------------------------------------------

%% db_suite_setup is det.
%  Fresh unique directory + regenerate rec.wamo from the current clauses/target
%  at the start of each suite invocation (never reuse a prior TMPDIR build).
db_suite_setup :-
    current_prolog_flag(tmp_dir, Tmp),
    get_time(T),
    Stamp is floor(T * 1000000),
    format(atom(Name), 'uw_plawk_dynrec_bind_unset_~d', [Stamp]),
    directory_file_path(Tmp, Name, Dir),
    make_directory_path(Dir),
    nb_setval(db_suite_dir, Dir),
    directory_file_path(Dir, 'rec.wamo', Wamo),
    ( exists_file(Wamo) -> delete_file(Wamo) ; true ),
    write_wam_object(
        [ user:rec/2, user:recf/2, user:zeros/2, user:zf64/2,
          user:failrec/2, user:badarity/2, user:badtype/2, user:info/2
        ],
        [ wamo_entries(
              [ rec/2, recf/2, zeros/2, zf64/2,
                failrec/2, badarity/2, badtype/2, info/2
              ])
        ],
        Wamo),
    assertion(exists_file(Wamo)).

db_dir(Dir) :-
    nb_current(db_suite_dir, Dir),
    !,
    exists_directory(Dir).
db_dir(Dir) :-
    % Fallback if a test is invoked outside plunit setup.
    db_suite_setup,
    nb_getval(db_suite_dir, Dir).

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

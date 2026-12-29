:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A1 compatibility tests for the awk fatal-check helpers:
%   @wam_awk_field_index_checked/1
%   @wam_awk_divisor_checked/1
%   @wam_awk_divisor_checked_i64/1
%   @wam_awk_div_zero_fatal/0
%
% Demonstrates missing functionality on base (symbols absent from emitted
% IR when emit_awk_fatal_runtime(false)) and correct behavior on head
% (default emit + clang link + runtime exit statuses). Runs generated
% binaries in an isolated temp dir via smoke_paths.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_fatal_runtime_ir/1
    ]).

:- dynamic user:awk_fatal_marker/0.
user:awk_fatal_marker.

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(wam_llvm_awk_fatal_runtime, [condition(clang_available)]).

test(fragment_defines_required_symbols) :-
    llvm_awk_fatal_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_field_index_checked')),
    assertion(sub_atom(IR, _, _, _, 'define double @wam_awk_divisor_checked')),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_divisor_checked_i64')),
    assertion(sub_atom(IR, _, _, _, 'define void @wam_awk_div_zero_fatal')).

test(default_project_emit_includes_helpers) :-
    with_tmp_ll('uw_awk_fatal_default', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "define i64 @wam_awk_field_index_checked")),
            assertion(sub_string(Text, _, _, _, "define double @wam_awk_divisor_checked")),
            assertion(sub_string(Text, _, _, _, "declare i32 @fflush(i8*)")),
            assertion(sub_string(Text, _, _, _, "define void @wam_awk_div_zero_fatal"))
        )).

test(opt_out_preserves_absence_for_base_compare) :-
    with_tmp_ll('uw_awk_fatal_opt_out', LLPath,
        [emit_awk_fatal_runtime(false)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i64 @wam_awk_field_index_checked")),
            assertion(\+ sub_string(Text, _, _, _, "define double @wam_awk_divisor_checked"))
        )).

test(nonzero_divisors_and_nonneg_index_pass) :-
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double 2.500000e+00)
  %dok = fcmp oeq double %d, 2.500000e+00
  br i1 %dok, label %i64_ok, label %fail
i64_ok:
  %i = call i64 @wam_awk_divisor_checked_i64(i64 7)
  %iok = icmp eq i64 %i, 7
  br i1 %iok, label %idx_ok, label %fail
idx_ok:
  %f = call i64 @wam_awk_field_index_checked(i64 3)
  %fok = icmp eq i64 %f, 3
  br i1 %fok, label %ok, label %fail
ok:
  ret i32 0
fail:
  ret i32 1
}
',
    run_awk_fatal_smoke('uw_awk_fatal_ok', Driver, exit(0), _).

test(div_zero_double_exits_2_and_writes_message) :-
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double 0.000000e+00)
  ; unreachable on fatal path; keep a use so clang cannot DCE the call
  %keep = fptosi double %d to i32
  ret i32 %keep
}
',
    run_awk_fatal_smoke('uw_awk_fatal_div0', Driver, exit(2), Err),
    assertion(sub_string(Err, _, _, _, "plawk: fatal: division by zero attempted")).

test(div_zero_i64_exits_2) :-
    Driver = '
define i32 @main() {
entry:
  %i = call i64 @wam_awk_divisor_checked_i64(i64 0)
  %keep = trunc i64 %i to i32
  ret i32 %keep
}
',
    run_awk_fatal_smoke('uw_awk_fatal_div0_i64', Driver, exit(2), Err),
    assertion(sub_string(Err, _, _, _, "plawk: fatal: division by zero attempted")).

test(negative_field_index_exits_2_and_writes_message) :-
    Driver = '
define i32 @main() {
entry:
  %f = call i64 @wam_awk_field_index_checked(i64 -1)
  %keep = trunc i64 %f to i32
  ret i32 %keep
}
',
    run_awk_fatal_smoke('uw_awk_fatal_neg_field', Driver, exit(2), Err),
    assertion(sub_string(Err, _, _, _, "plawk: fatal: attempt to access a negative field")).

test(base_without_helpers_fails_to_link_driver) :-
    % Evidence that base (emit_awk_fatal_runtime(false)) cannot satisfy a
    % PLAWK-style call site: clang reports undefined references.
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double 1.000000e+00)
  %keep = fptosi double %d to i32
  ret i32 %keep
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_fatal_base_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_fatal.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_fatal_marker/0],
        [module_name('awk_fatal_base'), emit_awk_fatal_runtime(false)],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_fatal_bin', BinPath),
    format(atom(Cmd), 'clang -w ~w -o ~w -lm 2>&1', [LLPath, BinPath]),
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(Stdout)), stderr(pipe(Stderr)), process(Pid)]),
    read_string(Stdout, _, OutStr),
    read_string(Stderr, _, ErrStr),
    close(Stdout),
    close(Stderr),
    process_wait(Pid, Status),
    assertion(Status \== exit(0)),
    atom_string(Combined0, OutStr),
    atom_string(Combined1, ErrStr),
    atomic_list_concat([Combined0, Combined1], Combined),
    assertion(( sub_atom(Combined, _, _, _, 'wam_awk_divisor_checked')
              ; sub_atom(Combined, _, _, _, 'undefined')
              )).

:- end_tests(wam_llvm_awk_fatal_runtime).

with_tmp_ll(Name, LLPath, ExtraOpts, Goal) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'module.ll', LLPath),
    merge_options(ExtraOpts, [module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_fatal_marker/0], Opts, LLPath),
    call(Goal).

run_awk_fatal_smoke(Name, DriverIR, ExpectedStatus, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_fatal.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_fatal_marker/0],
        [module_name(Name)],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    directory_file_path(Dir, 'awk_fatal_bin', BinPath),
    format(atom(Cmd), 'clang -w ~w -o ~w -lm 2>&1', [LLPath, BinPath]),
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(COut)), stderr(pipe(CErr)), process(CPid)]),
    read_string(COut, _, ClangOut),
    read_string(CErr, _, ClangErr),
    close(COut),
    close(CErr),
    process_wait(CPid, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[awk fatal clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_fatal_clang_failed(CStatus))
    ),
    process_create(BinPath, [],
                   [stdout(pipe(BOut)), stderr(pipe(BErr)), process(BPid)]),
    read_string(BOut, _, _),
    read_string(BErr, _, ErrStr),
    close(BOut),
    close(BErr),
    process_wait(BPid, Status),
    assertion(Status == ExpectedStatus).

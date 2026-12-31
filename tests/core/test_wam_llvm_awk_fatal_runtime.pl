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
% Emission is OPT-IN via emit_awk_fatal_runtime(true). Default main modules
% omit the helpers. The opt-in fragment declares @fflush but REQUIRES the host
% module's existing @write / @exit declarations (see external decls / state).
%
% Observable fatal contract (I/O order differs by helper):
%   * Divisor fatals (@wam_awk_div_zero_fatal): fflush(NULL) then write(2, ...).
%     Buffered stdout is flushed before the diagnostic (merged-stream probe).
%   * Negative-field fatal: write(2, ...) then exit(2). exit() flushes stdout
%     after the stderr diagnostic — inherited hybrid order; do not "fix".
%
% Exact diagnostics (including trailing newline):
%   "plawk: fatal: division by zero attempted\n"
%   "plawk: fatal: attempt to access a negative field\n"

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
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

awk_fatal_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_fatal'),
                    emit_awk_fatal_runtime(true)
                  ],
                  Opts).

div_zero_msg("plawk: fatal: division by zero attempted\n").
neg_field_msg("plawk: fatal: attempt to access a negative field\n").
stdout_prefix("PREFIX").

% Shared driver prologue: print buffered "PREFIX" via printf (stdio), then
% call a fatal. On a pipe, stdout is fully buffered so PREFIX stays in the
% FILE* buffer until fflush(NULL) (div-zero) or exit() (neg-field).
stdout_prefix_ir(PrefixGlobal) :-
    PrefixGlobal = '
@.awk_fatal_stdout_prefix = private constant [7 x i8] c"PREFIX\\00"
'.

stdout_prefix_call_ir(CallIR) :-
    CallIR = '
  %p = getelementptr [7 x i8], [7 x i8]* @.awk_fatal_stdout_prefix, i64 0, i64 0
  %pr = call i32 (i8*, ...) @printf(i8* %p)
'.

:- begin_tests(wam_llvm_awk_fatal_runtime, [condition(clang_available)]).

test(fragment_defines_required_symbols_and_documents_host_decls) :-
    llvm_awk_fatal_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_field_index_checked')),
    assertion(sub_atom(IR, _, _, _, 'define double @wam_awk_divisor_checked')),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_divisor_checked_i64')),
    assertion(sub_atom(IR, _, _, _, 'define void @wam_awk_div_zero_fatal')),
    assertion(sub_atom(IR, _, _, _, 'declare i32 @fflush(i8*)')),
    assertion(sub_atom(IR, _, _, _, 'Host-module requirements')),
    assertion(sub_atom(IR, _, _, _, 'write(i32, i8*, i64)')),
    assertion(sub_atom(IR, _, _, _, 'exit(i32)')),
    assertion(sub_atom(IR, _, _, _, 'I/O order distinction')),
    % Fragment does not declare @write/@exit — host module must provide them.
    assertion(\+ sub_atom(IR, _, _, _, 'declare i64 @write')),
    assertion(\+ sub_atom(IR, _, _, _, 'declare void @exit')).

test(opt_in_module_provides_host_write_and_exit_decls) :-
    with_tmp_ll('uw_awk_fatal_host_decls', LLPath,
        [emit_awk_fatal_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "declare i64 @write(i32, i8*, i64)")),
            assertion(sub_string(Text, _, _, _, "declare void @exit(i32)")),
            assertion(sub_string(Text, _, _, _, "declare i32 @printf(i8*, ...)")),
            assertion(sub_string(Text, _, _, _, "define void @wam_awk_div_zero_fatal"))
        )).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_fatal_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i64 @wam_awk_field_index_checked")),
            assertion(\+ sub_string(Text, _, _, _, "define double @wam_awk_divisor_checked")),
            assertion(\+ sub_string(Text, _, _, _, "define void @wam_awk_div_zero_fatal")),
            assertion(\+ sub_string(Text, _, _, _, "declare i32 @fflush(i8*)"))
        )).

test(opt_in_project_emit_includes_helpers) :-
    with_tmp_ll('uw_awk_fatal_opt_in', LLPath,
        [emit_awk_fatal_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "define i64 @wam_awk_field_index_checked")),
            assertion(sub_string(Text, _, _, _, "define double @wam_awk_divisor_checked")),
            assertion(sub_string(Text, _, _, _, "declare i32 @fflush(i8*)")),
            assertion(sub_string(Text, _, _, _, "define void @wam_awk_div_zero_fatal"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    % Same module_name so ModuleID / source_filename match; only the emit
    % option differs (absent vs false).
    with_tmp_ll('uw_awk_fatal_eq_default', LLDef,
        [module_name('awk_fatal_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_fatal_eq_false', LLFalse,
        [module_name('awk_fatal_eq'), emit_awk_fatal_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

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
    run_awk_fatal_smoke('uw_awk_fatal_ok', Driver, exit(0), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

test(field_index_zero_passes) :-
    Driver = '
define i32 @main() {
entry:
  %f = call i64 @wam_awk_field_index_checked(i64 0)
  %fok = icmp eq i64 %f, 0
  br i1 %fok, label %ok, label %fail
ok:
  ret i32 0
fail:
  ret i32 1
}
',
    run_awk_fatal_smoke('uw_awk_fatal_idx0', Driver, exit(0), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

test(negative_nonzero_divisors_pass) :-
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double -2.000000e+00)
  %dok = fcmp oeq double %d, -2.000000e+00
  br i1 %dok, label %i64_ok, label %fail
i64_ok:
  %i = call i64 @wam_awk_divisor_checked_i64(i64 -3)
  %iok = icmp eq i64 %i, -3
  br i1 %iok, label %ok, label %fail
ok:
  ret i32 0
fail:
  ret i32 1
}
',
    run_awk_fatal_smoke('uw_awk_fatal_neg_div', Driver, exit(0), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

test(div_zero_double_exact_streams_and_flush_order) :-
    stdout_prefix_ir(Pref),
    stdout_prefix_call_ir(Call),
    atomic_list_concat([Pref, '
define i32 @main() {
entry:', Call, '
  %d = call double @wam_awk_divisor_checked(double 0.000000e+00)
  %keep = fptosi double %d to i32
  ret i32 %keep
}
'], Driver),
    div_zero_msg(Msg),
    stdout_prefix(PrefOut),
    run_awk_fatal_smoke('uw_awk_fatal_div0', Driver, exit(2), Out, Err),
    assertion(Out == PrefOut),
    assertion(Err == Msg),
    % Merged-stream probe: fflush(NULL) before diagnostic ⇒ PREFIX then message.
    run_awk_fatal_smoke_merged('uw_awk_fatal_div0_merged', Driver, exit(2), Merged),
    string_concat(PrefOut, Msg, ExpectedMerged),
    assertion(Merged == ExpectedMerged).

test(neg_zero_double_exact_streams) :-
    stdout_prefix_ir(Pref),
    stdout_prefix_call_ir(Call),
    atomic_list_concat([Pref, '
define i32 @main() {
entry:', Call, '
  %d = call double @wam_awk_divisor_checked(double -0.000000e+00)
  %keep = fptosi double %d to i32
  ret i32 %keep
}
'], Driver),
    div_zero_msg(Msg),
    stdout_prefix(PrefOut),
    run_awk_fatal_smoke('uw_awk_fatal_neg0', Driver, exit(2), Out, Err),
    assertion(Out == PrefOut),
    assertion(Err == Msg).

test(div_zero_i64_exact_streams_and_flush_order) :-
    stdout_prefix_ir(Pref),
    stdout_prefix_call_ir(Call),
    atomic_list_concat([Pref, '
define i32 @main() {
entry:', Call, '
  %i = call i64 @wam_awk_divisor_checked_i64(i64 0)
  %keep = trunc i64 %i to i32
  ret i32 %keep
}
'], Driver),
    div_zero_msg(Msg),
    stdout_prefix(PrefOut),
    run_awk_fatal_smoke('uw_awk_fatal_div0_i64', Driver, exit(2), Out, Err),
    assertion(Out == PrefOut),
    assertion(Err == Msg),
    run_awk_fatal_smoke_merged('uw_awk_fatal_div0_i64_merged', Driver, exit(2), Merged),
    string_concat(PrefOut, Msg, ExpectedMerged),
    assertion(Merged == ExpectedMerged).

test(negative_field_index_exact_streams_hybrid_order) :-
    % Negative-field path: write(2) then exit(2). exit flushes stdout AFTER
    % the stderr diagnostic. Separate streams still capture PREFIX on stdout
    % and the exact message on stderr; we do not assert merged PREFIX-before-
    % diagnostic order (unlike divisor fatals).
    stdout_prefix_ir(Pref),
    stdout_prefix_call_ir(Call),
    atomic_list_concat([Pref, '
define i32 @main() {
entry:', Call, '
  %f = call i64 @wam_awk_field_index_checked(i64 -1)
  %keep = trunc i64 %f to i32
  ret i32 %keep
}
'], Driver),
    neg_field_msg(Msg),
    stdout_prefix(PrefOut),
    run_awk_fatal_smoke('uw_awk_fatal_neg_field', Driver, exit(2), Out, Err),
    assertion(Out == PrefOut),
    assertion(Err == Msg).

test(default_emit_fails_to_link_with_undefined_divisor_symbol) :-
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double 1.000000e+00)
  %keep = fptosi double %d to i32
  ret i32 %keep
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_fatal_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_fatal.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_fatal_marker/0],
        [module_name('awk_fatal_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_fatal_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_awk_divisor_checked")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(clang_argv_handles_paths_with_spaces) :-
    tmp_root(Root),
    directory_file_path(Root, 'uw awk fatal spaces', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk fatal.ll', LLPath),
    awk_fatal_opts([module_name('awk_fatal_spaces')], Opts),
    write_wam_llvm_project([user:awk_fatal_marker/0], Opts, LLPath),
    Driver = '
define i32 @main() {
entry:
  %i = call i64 @wam_awk_field_index_checked(i64 1)
  %ok = icmp eq i64 %i, 1
  br i1 %ok, label %pass, label %fail
pass:
  ret i32 0
fail:
  ret i32 1
}
',
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk fatal bin', BinPath),
    clang_compile(LLPath, BinPath, COut, CErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[spaces clang]~n~w~n~w~n", [COut, CErr]),
        throw(awk_fatal_spaces_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, exit(0), Bout, Berr),
    assertion(Bout == ""),
    assertion(Berr == "").

test(port_define_bodies_identical_to_hybrid_fixture) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a1/compare_awk_fatal_bodies.py'],
        [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    ->  assertion(sub_string(OutStr, _, _, _, "IDENTICAL"))
    ;   format(user_error, "~n[body compare]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(awk_fatal_body_mismatch(Status))
    ).

test(hybrid_reference_fragment_matches_port_behavior) :-
    read_file_to_string(
        'tests/fixtures/plawk_stage_a1/hybrid_awk_fatal_checks.ll', HybridIR, []),
    stdout_prefix_ir(Pref),
    stdout_prefix_call_ir(Call),
    atomic_list_concat([Pref, '
define i32 @main() {
entry:', Call, '
  %d0 = call double @wam_awk_divisor_checked(double -0.000000e+00)
  %keep = fptosi double %d0 to i32
  ret i32 %keep
}
'], DriverNeg0),
    DriverOk = '
define i32 @main() {
entry:
  %f = call i64 @wam_awk_field_index_checked(i64 0)
  %ok = icmp eq i64 %f, 0
  %d = call double @wam_awk_divisor_checked(double -1.000000e+00)
  %dok = fcmp oeq double %d, -1.000000e+00
  %i = call i64 @wam_awk_divisor_checked_i64(i64 -5)
  %iok = icmp eq i64 %i, -5
  %all = and i1 %ok, %dok
  %all2 = and i1 %all, %iok
  br i1 %all2, label %pass, label %fail
pass:
  ret i32 0
fail:
  ret i32 1
}
',
    div_zero_msg(Msg),
    stdout_prefix(PrefOut),
    % Hybrid fixture already declares write/exit/fflush; add printf for PREFIX.
    atomic_list_concat([HybridIR, '\ndeclare i32 @printf(i8*, ...)\n'], HybridWithPrintf),
    run_standalone_ir_smoke('uw_awk_fatal_hybrid_neg0', HybridWithPrintf, DriverNeg0,
                            exit(2), OutH, ErrH),
    assertion(OutH == PrefOut),
    assertion(ErrH == Msg),
    run_standalone_ir_smoke('uw_awk_fatal_hybrid_ok', HybridWithPrintf, DriverOk,
                            exit(0), OutOk, ErrOk),
    assertion(OutOk == ""),
    assertion(ErrOk == ""),
    llvm_awk_fatal_runtime_ir(PortIR),
    PortMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare i64 @write(i32, i8*, i64)
declare void @exit(i32)
declare i32 @printf(i8*, ...)
',
    atomic_list_concat([PortMod, '\n', PortIR], PortStandalone),
    run_standalone_ir_smoke('uw_awk_fatal_port_neg0', PortStandalone, DriverNeg0,
                            exit(2), OutP, ErrP),
    assertion(OutP == PrefOut),
    assertion(ErrP == Msg),
    run_standalone_ir_smoke('uw_awk_fatal_port_ok', PortStandalone, DriverOk,
                            exit(0), _, _).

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

run_awk_fatal_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_fatal.ll', LLPath),
    awk_fatal_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_fatal_marker/0], Opts, LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr).

run_awk_fatal_smoke_merged(Name, DriverIR, ExpectedStatus, Merged) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_fatal.ll', LLPath),
    awk_fatal_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_fatal_marker/0], Opts, LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    directory_file_path(Dir, 'bin', BinPath),
    clang_compile(LLPath, BinPath, COut, CErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[awk fatal clang]~n~w~n~w~n", [COut, CErr]),
        throw(awk_fatal_clang_failed(CStatus))
    ),
    run_bin_merged_streams(BinPath, ExpectedStatus, Merged).

run_standalone_ir_smoke(Name, ModuleIR, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'standalone.ll', LLPath),
    setup_call_cleanup(
        open(LLPath, write, Out, [encoding(utf8)]),
        ( write(Out, ModuleIR), nl(Out), write(Out, DriverIR), nl(Out) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr).

%% clang_compile(+LLPath, +BinPath, -Stdout, -Stderr, -Status)
%  Invoke clang with separate argv entries (safe for paths containing spaces).
clang_compile(LLPath, BinPath, OutStr, ErrStr, Status) :-
    process_create(path(clang),
                   ['-w', LLPath, '-o', BinPath, '-lm'],
                   [stdout(pipe(COut)), stderr(pipe(CErr)), process(CPid)]),
    read_string(COut, _, OutStr),
    read_string(CErr, _, ErrStr),
    close(COut),
    close(CErr),
    process_wait(CPid, Status).

clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr) :-
    directory_file_path(Dir, 'bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[awk fatal clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_fatal_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr).

run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr) :-
    process_create(BinPath, [],
                   [stdout(pipe(BOut)), stderr(pipe(BErr)), process(BPid)]),
    read_string(BOut, _, OutStr),
    read_string(BErr, _, ErrStr),
    close(BOut),
    close(BErr),
    process_wait(BPid, Status),
    assertion(Status == ExpectedStatus).

%% run_bin_merged_streams(+BinPath, +ExpectedStatus, -Merged)
%  Merge stderr into stdout via a shell redirect so flush order is observable.
%  The binary path is passed as a separate argv entry to `sh -c`; only the
%  fixed script uses `$1` (no path interpolation into the script text).
run_bin_merged_streams(BinPath, ExpectedStatus, Merged) :-
    process_create(path(sh),
                   ['-c', 'exec "$1" 2>&1', 'sh', BinPath],
                   [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, Merged0),
    read_string(Err, _, ErrExtra),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == ExpectedStatus),
    assertion(ErrExtra == ""),
    Merged = Merged0.

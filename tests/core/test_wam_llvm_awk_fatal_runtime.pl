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
% omit the helpers. Runs generated binaries in an isolated temp dir via
% smoke_paths. Boundary cases match hybrid fields.ll.mustache comments:
% -0.0 is zero, field index 0 is allowed, negative nonzero divisors pass.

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

:- begin_tests(wam_llvm_awk_fatal_runtime, [condition(clang_available)]).

test(fragment_defines_required_symbols) :-
    llvm_awk_fatal_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_field_index_checked')),
    assertion(sub_atom(IR, _, _, _, 'define double @wam_awk_divisor_checked')),
    assertion(sub_atom(IR, _, _, _, 'define i64 @wam_awk_divisor_checked_i64')),
    assertion(sub_atom(IR, _, _, _, 'define void @wam_awk_div_zero_fatal')),
    assertion(sub_atom(IR, _, _, _, 'declare i32 @fflush(i8*)')).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_fatal_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i64 @wam_awk_field_index_checked")),
            assertion(\+ sub_string(Text, _, _, _, "define double @wam_awk_divisor_checked")),
            assertion(\+ sub_string(Text, _, _, _, "define void @wam_awk_div_zero_fatal")),
            assertion(\+ sub_string(Text, _, _, _, "declare i32 @fflush(i8*)")),
            assertion(\+ sub_string(Text, _, _, _, "call void @exit(i32 2)"))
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
    run_awk_fatal_smoke('uw_awk_fatal_idx0', Driver, exit(0), _).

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
    run_awk_fatal_smoke('uw_awk_fatal_neg_div', Driver, exit(0), _).

test(neg_zero_double_exits_2) :-
    % Hybrid docs: "-0.0 is zero" via fcmp oeq with 0.0.
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double -0.000000e+00)
  %keep = fptosi double %d to i32
  ret i32 %keep
}
',
    run_awk_fatal_smoke('uw_awk_fatal_neg0', Driver, exit(2), Err),
    assertion(sub_string(Err, _, _, _, "plawk: fatal: division by zero attempted")).

test(div_zero_double_exits_2_and_writes_message) :-
    Driver = '
define i32 @main() {
entry:
  %d = call double @wam_awk_divisor_checked(double 0.000000e+00)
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

test(default_emit_fails_to_link_with_undefined_divisor_symbol) :-
    % Tight negative: require a clang/ld diagnostic naming the exact undefined
    % symbol. An unrelated compile failure must not satisfy this test.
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
    format(atom(Cmd), 'clang -w ~w -o ~w -lm 2>&1', [LLPath, BinPath]),
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(Stdout)), stderr(pipe(Stderr)), process(Pid)]),
    read_string(Stdout, _, OutStr),
    read_string(Stderr, _, ErrStr),
    close(Stdout),
    close(Stderr),
    process_wait(Pid, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([OutStr, ErrStr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_awk_divisor_checked")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(port_define_bodies_identical_to_hybrid_fixture) :-
    % Fixture extracted from hybrid pin
    % 1454df8cd25a0325be3cf6f8ad300a2e89c652d4 fields.ll.mustache chunks.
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
    DriverNeg0 = '
define i32 @main() {
entry:
  %d0 = call double @wam_awk_divisor_checked(double -0.000000e+00)
  %keep = fptosi double %d0 to i32
  ret i32 %keep
}
',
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
    run_standalone_ir_smoke('uw_awk_fatal_hybrid_neg0', HybridIR, DriverNeg0, exit(2), ErrH),
    assertion(sub_string(ErrH, _, _, _, "plawk: fatal: division by zero attempted")),
    run_standalone_ir_smoke('uw_awk_fatal_hybrid_ok', HybridIR, DriverOk, exit(0), _),
    llvm_awk_fatal_runtime_ir(PortIR),
    PortMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare i64 @write(i32, i8*, i64)
declare void @exit(i32)
',
    atomic_list_concat([PortMod, '\n', PortIR], PortStandalone),
    run_standalone_ir_smoke('uw_awk_fatal_port_neg0', PortStandalone, DriverNeg0, exit(2), ErrP),
    assertion(sub_string(ErrP, _, _, _, "plawk: fatal: division by zero attempted")),
    run_standalone_ir_smoke('uw_awk_fatal_port_ok', PortStandalone, DriverOk, exit(0), _).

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
    awk_fatal_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_fatal_marker/0], Opts, LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, ErrStr).

run_standalone_ir_smoke(Name, ModuleIR, DriverIR, ExpectedStatus, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'standalone.ll', LLPath),
    setup_call_cleanup(
        open(LLPath, write, Out, [encoding(utf8)]),
        ( write(Out, ModuleIR), nl(Out), write(Out, DriverIR), nl(Out) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, ErrStr).

clang_link_and_run(LLPath, Dir, ExpectedStatus, ErrStr) :-
    directory_file_path(Dir, 'bin', BinPath),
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

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A2e (Option 2) compatibility tests for @wam_strnum_cmp_slices.
%
% Emission is OPT-IN via emit_awk_strnum_cmp_slices_runtime(true), which IMPLIES
% Stage A2a so the module never emits unresolved @wam_strnum_cmp /
% @wam_looks_numeric. Deliberate refusal guards return 2 for embedded NUL and
% signed ±inf/±nan. No emitter callers. Native drivers under LC_ALL=C.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(sha), [sha_hash/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_strnum_cmp_slices_runtime_ir/1,
      llvm_awk_strnum_cmp_slices_test_runtime_ir/1,
      llvm_awk_strnum_cmp_int_runtime_ir/1,
      llvm_awk_strnum_cmp_runtime_ir/1,
      llvm_awk_numfmt_runtime_ir/1,
      llvm_awk_strnum_runtime_ir/1,
      llvm_awk_fatal_runtime_ir/1
    ]).

:- dynamic user:awk_strnum_cmp_slices_marker/0.
user:awk_strnum_cmp_slices_marker.

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

gawk_available :-
    catch(( process_create(path(gawk), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

llc_available :-
    catch(llvm_tool('llc', _), _, fail).

tools_available :-
    clang_available,
    gawk_available,
    llc_available.

scmps_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_strnum_cmp_slices'),
                    emit_awk_strnum_cmp_slices_runtime(true)
                  ],
                  Opts).

:- begin_tests(wam_llvm_awk_strnum_cmp_slices_runtime, [condition(tools_available)]).

test(fragment_defines_slices_helpers_and_documents_refusal_contract) :-
    llvm_awk_strnum_cmp_slices_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_slices')),
    assertion(sub_atom(IR, _, _, _, 'emit_awk_strnum_cmp_slices_runtime(true)')),
    assertion(sub_atom(IR, _, _, _, 'Deliberate deviation from hybrid')),
    assertion(sub_atom(IR, _, _, _, 'Pointer / buffer preconditions')),
    assertion(sub_atom(IR, _, _, _, 'WAM_STRNUM_SLICE_SCRATCH_CAP')),
    assertion(sub_atom(IR, _, _, _, 'ALL pointer / null+nonzero')),
    assertion(sub_atom(IR, _, _, _, 'LOCAL policy only')),
    assertion(sub_atom(IR, _, _, _, 'NOT a PLAWK-wide ban on NUL')),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_strnum_slice_is_ws')),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_strnum_slice_has_nul')),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_strnum_slice_is_refused_special')),
    assertion(sub_atom(IR, _, _, _, 'ret i32 2')),
    % Production must NOT emit test-only inject/scan globals.
    assertion(\+ sub_atom(IR, _, _, _, '@wam_strnum_slice_alloc_fail')),
    assertion(\+ sub_atom(IR, _, _, _, '@wam_strnum_slice_scan_count')),
    assertion(\+ sub_atom(IR, _, _, _, '@wam_strnum_slice_buf')),
    assertion(\+ sub_atom(IR, _, _, _, '@wam_strnum_slice_cap')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare i8* @malloc')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare void @free')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_int')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_double')),
    % Bounds/cap labels appear before NUL scan labels in the define body.
    sub_atom(IR, Start, _, _, 'define i32 @wam_strnum_cmp_slices'),
    sub_atom(IR, Start, _, 0, FromDef),
    sub_atom(FromDef, SizePos, _, _, 'ss.size_a:'),
    sub_atom(FromDef, CapPos, _, _, 'ss.cap_check:'),
    sub_atom(FromDef, NulPos, _, _, 'ss.nul_a_scan:'),
    assertion(SizePos < CapPos),
    assertion(CapPos < NulPos).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_scmps_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_slices")),
            assertion(\+ sub_string(Text, _, _, _, "@wam_strnum_slice_alloc_fail")),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    with_tmp_ll('uw_awk_scmps_eq_default', LLDef,
        [module_name('awk_scmps_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_scmps_eq_false', LLFalse,
        [module_name('awk_scmps_eq'), emit_awk_strnum_cmp_slices_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

test(opt_in_implies_a2a_only_no_unresolved_and_no_dupes) :-
    with_tmp_ll('uw_awk_scmps_a2e_alone', LLPath,
        [emit_awk_strnum_cmp_slices_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_slices", CS),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define i32 @wam_strnum_cmp(", CCmp),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i32 @wam_strnum_cmp_int", CI),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i8* @malloc(i64)", SM),
            assertion(CS == 1),
            assertion(LN == 1),
            assertion(CCmp == 1),
            assertion(CD == 0),
            assertion(CI == 0),
            assertion(NT == 0),
            assertion(ST == 1),
            assertion(SM == 1)
        )).

test(a2e_with_explicit_false_a2a_still_includes_and_runs) :-
    Opts = [ module_name('awk_scmps_explicit_false_a2a'),
             emit_awk_strnum_cmp_slices_runtime(true),
             emit_awk_strnum_runtime(false)
           ],
    with_tmp_ll('uw_awk_scmps_explicit_false_a2a', LLPath, Opts,
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_slices", CS),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            assertion(CS == 1),
            assertion(LN == 1)
        )),
    Driver = '
@.sc_a = private constant [3 x i8] c"10\\00"
@.sc_b = private constant [2 x i8] c"9\\00"
define i32 @main() {
entry:
  %pa = getelementptr [3 x i8], [3 x i8]* @.sc_a, i64 0, i64 0
  %pb = getelementptr [2 x i8], [2 x i8]* @.sc_b, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_slices(i8* %pa, i64 2, i8* %pb, i64 1)
  ret i32 %r
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmps_explicit_false_run', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmps.ll', LLPath2),
    write_wam_llvm_project([user:awk_strnum_cmp_slices_marker/0], Opts, LLPath2),
    setup_call_cleanup(
        open(LLPath2, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    clang_link_and_run(LLPath2, Dir, exit(1), OutStr, ErrStr),
    assertion(ErrStr == ""),
    assertion(OutStr == "").

test(a1_a2a_a2b_a2c_a2d_a2e_together_no_duplicate_decls_or_defines) :-
    with_tmp_ll('uw_awk_scmps_all', LLPath,
        [ emit_awk_fatal_runtime(true),
          emit_awk_strnum_runtime(true),
          emit_awk_numfmt_runtime(true),
          emit_awk_strnum_cmp_runtime(true),
          emit_awk_strnum_cmp_int_runtime(true),
          emit_awk_strnum_cmp_slices_runtime(true)
        ],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_slices", CS),
            count_substr(Text, "define i32 @wam_strnum_cmp_int", CI),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define void @wam_awk_div_zero_fatal", DZ),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i8* @malloc(i64)", SM),
            assertion(CS == 1),
            assertion(CI == 1),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(DZ == 1),
            assertion(NT == 1),
            assertion(ST == 1),
            assertion(SM == 1)
        )).

test(default_emit_fails_to_link_with_undefined_cmp_slices) :-
    Driver = '
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_slices(i8* %p, i64 1, i8* %p, i64 1)
  ret i32 %r
}
@.sc_s = private constant [2 x i8] c"x\\00"
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmps_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmps.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_cmp_slices_marker/0],
        [module_name('awk_scmps_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_scmps_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_strnum_cmp_slices")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(llvm_as_and_opt_accept_opt_in_module) :-
    with_tmp_ll('uw_awk_scmps_llvm_tools', LLPath,
        [emit_awk_strnum_cmp_slices_runtime(true)],
        (   llvm_tool('llvm-as', LlvmAs),
            llvm_tool('opt', Opt),
            tmp_root(Root),
            directory_file_path(Root, 'uw_awk_scmps_llvm_tools', Dir),
            directory_file_path(Dir, 'module.bc', BCPath),
            process_create(LlvmAs, [LLPath, '-o', BCPath],
                           [stdout(pipe(O1)), stderr(pipe(E1)), process(P1)]),
            read_string(O1, _, _), read_string(E1, _, E1s),
            close(O1), close(E1), process_wait(P1, S1),
            assertion(S1 == exit(0)),
            assertion(E1s == ""),
            process_create(Opt, ['-S', BCPath, '-o', '/dev/null'],
                           [stdout(pipe(O2)), stderr(pipe(E2)), process(P2)]),
            read_string(O2, _, _), read_string(E2, _, E2s),
            close(O2), close(E2), process_wait(P2, S2),
            assertion(S2 == exit(0)),
            assertion(E2s == "")
        )).

test(pinned_refusals_and_agreeing_controls_via_port_oracle) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py',
         '--port'],
        [ stdout(pipe(Out)),
          stderr(pipe(Err)),
          process(Pid)
        ]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    ->  assertion(sub_string(OutStr, _, _, _, "PORT_CHARACTERIZATION_OK")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK pinf_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK pnan_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK nnan_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK ninf_vs_nm5")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK embed_nul_12x003_vs_12")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK embed_nul_12_vs_12x003")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK embed_nul_abx00c_vs_ab")),
        assertion(sub_string(OutStr, _, _, _, "REFUSAL_OK embed_nul_trailing_12x00_vs_12")),
        assertion(sub_string(OutStr, _, _, _, "PINNED_REFUSAL_COUNT=8")),
        assertion(sub_string(OutStr, _, _, _, "AGREE_COUNT=39")),
        assertion(sub_string(OutStr, _, _, _, "API_FAIL_OK api_alloc_fail")),
        assertion(sub_string(OutStr, _, _, _, "NEGCTRL_OK")),
        assertion(sub_string(OutStr, _, _, _, "PORT_RL_OK"))
    ;   format(user_error, "~n[a2e port oracle]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(a2e_port_oracle_failed(Status))
    ).

test(alloc_fail_inject_with_small_readable_inputs_test_hooks_only) :-
    % Inject lives only in llvm_awk_strnum_cmp_slices_test_runtime_ir/1.
    llvm_awk_strnum_cmp_slices_test_runtime_ir(TestIR),
    assertion(sub_atom(TestIR, _, _, _, '@wam_strnum_slice_alloc_fail')),
    llvm_awk_strnum_runtime_ir(A2a),
    Header = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i8* @malloc(i64)
declare void @free(i8*)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i1)
declare i32 @printf(i8*, ...)
declare i32 @isdigit(i32)
',
    Driver = '
@.sc_a = private constant [2 x i8] c"x\\00"
@.sc_b = private constant [2 x i8] c"y\\00"
@.sc_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  store i1 true, i1* @wam_strnum_slice_alloc_fail
  %pa = getelementptr [2 x i8], [2 x i8]* @.sc_a, i64 0, i64 0
  %pb = getelementptr [2 x i8], [2 x i8]* @.sc_b, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_slices(i8* %pa, i64 1, i8* %pb, i64 1)
  %fmt = getelementptr [3 x i8], [3 x i8]* @.sc_fmt, i64 0, i64 0
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r)
  ret i32 0
}
',
    atomic_list_concat([Header, A2a, '\n', TestIR, '\n', Driver], Mod),
    run_standalone_ir('uw_awk_scmps_alloc_inject', Mod, exit(0), Out, Err),
    assertion(Err == ""),
    assertion(Out == "2").

test(guard_page_overflow_and_cap_noscan_under_asan) :-
    % mmap PROT_NONE after 1 readable byte: INT64_MAX / cap+1 must return 2
    % without fault; scan_count stays 0. Prefer ASan when the runtime is linked.
    llvm_awk_strnum_cmp_slices_test_runtime_ir(TestIR),
    llvm_awk_strnum_runtime_ir(A2a),
    Header = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i8* @malloc(i64)
declare void @free(i8*)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i1)
declare i32 @printf(i8*, ...)
declare i32 @isdigit(i32)
declare i8* @mmap(i8*, i64, i32, i32, i32, i64)
declare i32 @mprotect(i8*, i64, i32)
declare i32 @munmap(i8*, i64)
',
    Driver = '
@.fmt = private constant [4 x i8] c"%d\\0A\\00"
define i32 @main() {
entry:
  %fmt = getelementptr [4 x i8], [4 x i8]* @.fmt, i64 0, i64 0
  ; two pages: first RW, second will be PROT_NONE
  %mem = call i8* @mmap(i8* null, i64 8192, i32 3, i32 34, i32 -1, i64 0)
  %null = icmp eq i8* %mem, null
  br i1 %null, label %fail, label %ok
ok:
  store i8 120, i8* %mem
  %page2 = getelementptr i8, i8* %mem, i64 4096
  %mp = call i32 @mprotect(i8* %page2, i64 4096, i32 0)
  %mpok = icmp eq i32 %mp, 0
  br i1 %mpok, label %run, label %fail
run:
  store i64 0, i64* @wam_strnum_slice_scan_count
  %r0 = call i32 @wam_strnum_cmp_slices(i8* %mem, i64 9223372036854775807, i8* %mem, i64 9223372036854775807)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r0)
  %sc0 = load i64, i64* @wam_strnum_slice_scan_count
  %sci0 = trunc i64 %sc0 to i32
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %sci0)
  store i64 0, i64* @wam_strnum_slice_scan_count
  %r1 = call i32 @wam_strnum_cmp_slices(i8* %mem, i64 65535, i8* null, i64 0)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r1)
  %sc1 = load i64, i64* @wam_strnum_slice_scan_count
  %sci1 = trunc i64 %sc1 to i32
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %sci1)
  call i32 @munmap(i8* %mem, i64 8192)
  ret i32 0
fail:
  ret i32 1
}
',
    atomic_list_concat([Header, A2a, '\n', TestIR, '\n', Driver], Mod),
    run_standalone_ir_asan('uw_awk_scmps_guard', Mod, exit(0), Out, Err),
    assertion(Err == ""),
    assertion(Out == "2\n0\n2\n0\n").

test(default_emit_sha256_matches_base_main_pin) :-
    % Pin: default emission (option absent) is byte-identical to base main
    % 15844e8d2f448bc6f2316853a7f2a86d6e59eeb1 for module_name('awk_scmps_sha').
    with_tmp_ll('uw_awk_scmps_default_sha', LLPath,
        [module_name('awk_scmps_sha')],
        read_file_to_string(LLPath, Text, [])),
    sha_hash(Text, Hash, [algorithm(sha256)]),
    hash_atom(Hash, Hex),
    Expected = '910fdd9332ea59bc77d35bd4d2b49ec1b463025e3bba57864e5ff8f96f80f087',
    assertion(Hex == Expected),
    format(user_error, '~n[a2e default_emit_sha256]~w~n', [Hex]),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_slices")).

test(design_note_documents_refusal_and_no_callers) :-
    read_file_to_string('docs/design/PLAWK_STAGE_A2E_RUNTIME_PORT.md', Doc, []),
    assertion(sub_string(Doc, _, _, _, "Option 2")),
    assertion(sub_string(Doc, _, _, _, "return code 2")),
    assertion(sub_string(Doc, _, _, _, "WAM_STRNUM_SLICE_SCRATCH_CAP")),
    assertion(sub_string(Doc, _, _, _, "readable")),
    assertion(sub_string(Doc, _, _, _, "No emitter callers")),
    assertion(sub_string(Doc, _, _, _, "must not")),
    assertion(sub_string(Doc, _, _, _, "ninf_vs_nm5")),
    assertion(sub_string(Doc, _, _, _, "unordered")),
    assertion(sub_string(Doc, _, _, _, "BEFORE any")),
    assertion(sub_string(Doc, _, _, _, "test_hooks")),
    assertion(sub_string(Doc, _, _, _, "isspace")),
    assertion(sub_string(Doc, _, _, _, "Local policy only")),
    assertion(sub_string(Doc, _, _, _, "not a PLAWK-wide")),
    assertion(sub_string(Doc, _, _, _, "NUL-delimited record")),
    assertion(sub_string(Doc, _, _, _, "later slice")).

:- end_tests(wam_llvm_awk_strnum_cmp_slices_runtime).

% ---- helpers ---------------------------------------------------------------

count_substr(Text, Sub, N) :-
    atom_string(Sub, SubS),
    (   sub_string(Text, _, _, After, SubS)
    ->  sub_string(Text, _, After, 0, Rest),
        count_substr(Rest, Sub, N0),
        N is N0 + 1
    ;   N = 0
    ).

with_tmp_ll(Name, LLPath, ExtraOpts, Goal) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'module.ll', LLPath),
    merge_options(ExtraOpts, [module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_strnum_cmp_slices_marker/0], Opts, LLPath),
    call(Goal).

run_scmps_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmps.ll', LLPath),
    scmps_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_strnum_cmp_slices_marker/0], Opts, LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr).

run_standalone_ir(Name, ModuleIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'standalone.ll', LLPath),
    setup_call_cleanup(
        open(LLPath, write, Out, [encoding(utf8)]),
        write(Out, ModuleIR),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr).

run_standalone_ir_asan(Name, ModuleIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'standalone.ll', LLPath),
    directory_file_path(Dir, 'bin', BinPath),
    setup_call_cleanup(
        open(LLPath, write, Out, [encoding(utf8)]),
        write(Out, ModuleIR),
        close(Out)),
    (   clang_compile_asan(LLPath, BinPath, _, _, exit(0))
    ->  true
    ;   % Fallback without ASan if the runtime is unavailable.
        clang_compile(LLPath, BinPath, ClangOut, ClangErr, CStatus),
        ( CStatus == exit(0)
        ->  true
        ;   format(user_error, "~n[awk scmps asan/clang]~n~w~n~w~n",
                   [ClangOut, ClangErr]),
            throw(awk_scmps_asan_clang_failed(CStatus))
        )
    ),
    run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr).

clang_compile(LLPath, BinPath, OutStr, ErrStr, Status) :-
    process_create(path(clang),
                   ['-w', LLPath, '-o', BinPath, '-lm'],
                   [stdout(pipe(COut)), stderr(pipe(CErr)), process(CPid)]),
    read_string(COut, _, OutStr),
    read_string(CErr, _, ErrStr),
    close(COut),
    close(CErr),
    process_wait(CPid, Status).

clang_compile_asan(LLPath, BinPath, OutStr, ErrStr, Status) :-
    process_create(path(clang),
                   ['-w', '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                    LLPath, '-o', BinPath, '-lm'],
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
    ;   format(user_error, "~n[awk scmps clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_scmps_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr).

run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr) :-
    native_c_locale_env(Env),
    process_create(BinPath, [],
                   [stdout(pipe(BOut)), stderr(pipe(BErr)), process(BPid),
                    environment(Env)]),
    read_string(BOut, _, OutStr),
    read_string(BErr, _, ErrStr),
    close(BOut),
    close(BErr),
    process_wait(BPid, Status),
    assertion(Status == ExpectedStatus).

native_c_locale_env(Env) :-
    getenv('PATH', Path),
    Env = ['LC_ALL'='C', 'PATH'=Path].

llvm_tool(Name, Path) :-
    (   absolute_file_name(path(Name), Path, [access(execute)])
    ->  true
    ;   candidate_llvm_tool(Name, Path),
        exists_file(Path)
    ->  true
    ;   throw(llvm_tool_missing(Name))
    ).

candidate_llvm_tool(Name, Path) :-
    member(Dir, ['/usr/lib/llvm-18/bin', '/usr/lib/llvm-17/bin', '/usr/bin']),
    atomic_list_concat([Dir, '/', Name], Path).

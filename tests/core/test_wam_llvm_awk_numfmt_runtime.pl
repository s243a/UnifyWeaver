:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A2b compatibility tests for the closed AWK numeric formatting
% cluster:
%   @wam_awk_num_is_integral/1
%   @wam_awk_num_fmt/1
%   @wam_print_awk_number/2
%   @wam_awk_num_text/2
%
% Emission is OPT-IN via emit_awk_numfmt_runtime(true). Default main modules
% omit the helpers. The opt-in fragment REQUIRES the host module's existing
% @printf / @snprintf declarations (write_wam_llvm_project/3 externals).
%
% @wam_awk_i64_text is deliberately deferred (hybrid "%ld" + i64 ABI-unsafe on
% LLP64/Windows). Live gawk oracle probes run under LC_ALL=C. Inherited
% libc-vs-gawk divergences on +inf/+nan sign prefixes are pinned, not widened.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_numfmt_runtime_ir/1,
      llvm_awk_strnum_runtime_ir/1,
      llvm_awk_fatal_runtime_ir/1
    ]).

:- dynamic user:awk_numfmt_marker/0.
user:awk_numfmt_marker.

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

gawk_available :-
    catch(( process_create(path(gawk), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

tools_available :-
    clang_available,
    gawk_available.

numfmt_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_numfmt'),
                    emit_awk_numfmt_runtime(true)
                  ],
                  Opts).

:- begin_tests(wam_llvm_awk_numfmt_runtime, [condition(tools_available)]).

test(fragment_defines_required_symbols_and_documents_host_decls) :-
    llvm_awk_numfmt_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_awk_num_is_integral')),
    assertion(sub_atom(IR, _, _, _, 'define i8* @wam_awk_num_fmt')),
    assertion(sub_atom(IR, _, _, _, 'define i32 @wam_print_awk_number')),
    assertion(sub_atom(IR, _, _, _, 'define i8* @wam_awk_num_text')),
    assertion(sub_atom(IR, _, _, _, '@.wam_awk_int_fmt')),
    assertion(sub_atom(IR, _, _, _, '@.wam_awk_ofmt')),
    assertion(sub_atom(IR, _, _, _, 'Host-module requirements')),
    assertion(sub_atom(IR, _, _, _, 'printf(i8*, ...)')),
    assertion(sub_atom(IR, _, _, _, 'snprintf(i8*, i64, i8*, ...)')),
    assertion(sub_atom(IR, _, _, _, 'Pointer / buffer preconditions')),
    assertion(sub_atom(IR, _, _, _, 'WAM_AWK_NUM_TEXT_CAP (400)')),
    % Fragment does not declare @printf/@snprintf - host must provide them.
    assertion(\+ sub_atom(IR, _, _, _, 'declare i32 @printf')),
    assertion(\+ sub_atom(IR, _, _, _, 'declare i32 @snprintf')),
    % Deferred / out-of-cluster symbols must not sneak in.
    assertion(\+ sub_atom(IR, _, _, _, 'define i8* @wam_awk_i64_text')),
    assertion(\+ sub_atom(IR, _, _, _, '@.wam_awk_i64_fmt')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_int')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_double')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_slices')).

test(opt_in_module_provides_host_printf_and_snprintf_decls) :-
    with_tmp_ll('uw_awk_numfmt_host_decls', LLPath,
        [emit_awk_numfmt_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "declare i32 @printf(i8*, ...)")),
            assertion(sub_string(Text, _, _, _, "declare i32 @snprintf(i8*, i64, i8*, ...)")),
            assertion(sub_string(Text, _, _, _, "define i8* @wam_awk_num_fmt")),
            assertion(sub_string(Text, _, _, _, "define i8* @wam_awk_num_text"))
        )).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_numfmt_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_awk_num_is_integral")),
            assertion(\+ sub_string(Text, _, _, _, "define i8* @wam_awk_num_fmt")),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_print_awk_number")),
            assertion(\+ sub_string(Text, _, _, _, "define i8* @wam_awk_num_text"))
        )).

test(opt_in_project_emit_includes_helpers) :-
    with_tmp_ll('uw_awk_numfmt_opt_in', LLPath,
        [emit_awk_numfmt_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "define i1 @wam_awk_num_is_integral")),
            assertion(sub_string(Text, _, _, _, "define i8* @wam_awk_num_text")),
            assertion(sub_string(Text, _, _, _, "define i32 @wam_print_awk_number"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    with_tmp_ll('uw_awk_numfmt_eq_default', LLDef,
        [module_name('awk_numfmt_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_numfmt_eq_false', LLFalse,
        [module_name('awk_numfmt_eq'), emit_awk_numfmt_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

test(a1_a2a_a2b_together_no_duplicate_decls_or_defines) :-
    with_tmp_ll('uw_awk_numfmt_a1_a2a_a2b', LLPath,
        [ emit_awk_fatal_runtime(true),
          emit_awk_strnum_runtime(true),
          emit_awk_numfmt_runtime(true)
        ],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define void @wam_awk_div_zero_fatal", DZ),
            count_substr(Text, "define i8* @wam_awk_num_fmt", NF),
            count_substr(Text, "declare i32 @fflush(i8*)", FF),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i32 @strcmp(i8*, i8*)", SC),
            count_substr(Text, "declare i32 @printf(i8*, ...)", PF),
            count_substr(Text, "declare i32 @snprintf(i8*, i64, i8*, ...)", SN),
            assertion(LN == 1),
            assertion(DZ == 1),
            assertion(NF == 1),
            assertion(FF == 1),
            assertion(ST == 1),
            assertion(SC == 1),
            assertion(PF == 1),
            assertion(SN == 1)
        )).

test(default_emit_fails_to_link_with_undefined_num_fmt_symbol) :-
    Driver = '
define i32 @main() {
entry:
  %f = call i8* @wam_awk_num_fmt(double 1.0)
  %c = load i8, i8* %f
  %z = zext i8 %c to i32
  ret i32 %z
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_numfmt_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_numfmt.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_numfmt_marker/0],
        [module_name('awk_numfmt_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_numfmt_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_awk_num_fmt")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(clang_argv_handles_paths_with_spaces) :-
    tmp_root(Root),
    directory_file_path(Root, 'uw awk numfmt spaces', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk numfmt.ll', LLPath),
    numfmt_opts([module_name('awk_numfmt_spaces')], Opts),
    write_wam_llvm_project([user:awk_numfmt_marker/0], Opts, LLPath),
    Driver = '
@.nf_empty = private constant [1 x i8] c"\\00"
define i32 @main() {
entry:
  %ok = call i1 @wam_awk_num_is_integral(double 2.0)
  %pass = icmp eq i1 %ok, 1
  br i1 %pass, label %yes, label %no
yes:
  ret i32 0
no:
  ret i32 1
}
',
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk numfmt bin', BinPath),
    clang_compile(LLPath, BinPath, COut, CErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[spaces clang]~n~w~n~w~n", [COut, CErr]),
        throw(awk_numfmt_spaces_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, exit(0), Bout, Berr),
    assertion(Bout == ""),
    assertion(Berr == "").

test(port_define_bodies_identical_to_hybrid_fixture) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2b/compare_awk_numfmt_bodies.py'],
        [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    ->  assertion(sub_string(OutStr, _, _, _, "IDENTICAL"))
    ;   format(user_error, "~n[body compare]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(awk_numfmt_body_mismatch(Status))
    ).

test(hybrid_reference_fragment_matches_port_behavior) :-
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2b/hybrid_awk_numfmt.ll', HybridIR, []),
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_fmt = private constant [7 x i8] c"%d|%s|\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %i = call i1 @wam_awk_num_is_integral(double 1.250000e+06)
  %ii = zext i1 %i to i32
  %t = call i8* @wam_awk_num_text(double 1.250000e+06, i8* %bufp)
  %fmt = getelementptr [7 x i8], [7 x i8]* @.nf_fmt, i64 0, i64 0
  %pr = call i32 (i8*, ...) @printf(i8* %fmt, i32 %ii, i8* %t)
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %pn = call i32 @wam_print_awk_number(i8* %mark, double 1.500000e+00)
  ret i32 0
}
',
    % 1250000 is integral -> is_integral=1, text="1250000"; then print 1.5 -> "1.5"
    Expected = "1|1250000|1.5",
    run_standalone_ir_smoke('uw_awk_numfmt_hybrid_beh', HybridIR, Driver,
                            exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    atom_string(Expected, ExpectedS),
    assertion(sub_string(OutH, 0, _, 0, ExpectedS)),
    llvm_awk_numfmt_runtime_ir(PortIR),
    PortMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)
',
    atomic_list_concat([PortMod, '\n', PortIR], PortStandalone),
    run_standalone_ir_smoke('uw_awk_numfmt_port_beh', PortStandalone, Driver,
                            exit(0), OutP, ErrP),
    assertion(ErrP == ""),
    assertion(sub_string(OutP, 0, _, 0, ExpectedS)).

test(integer_fractional_and_signed_zero_formatting) :-
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  ; integers
  %p1 = call i32 @wam_print_awk_number(i8* %mark, double 0.000000e+00)
  call i32 (i8*, ...) @printf(i8* %sep)
  %p2 = call i32 @wam_print_awk_number(i8* %mark, double -0.000000e+00)
  call i32 (i8*, ...) @printf(i8* %sep)
  %p3 = call i32 @wam_print_awk_number(i8* %mark, double 1.000000e+00)
  call i32 (i8*, ...) @printf(i8* %sep)
  %p4 = call i32 @wam_print_awk_number(i8* %mark, double 1.500000e+00)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t = call i8* @wam_awk_num_text(double -0.000000e+00, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t)
  ret i32 0
}
',
    % -0.0 normalized via +0.0 to print/text as "0"
    Expected = "0|0|1|1.5|0",
    run_numfmt_smoke('uw_awk_numfmt_int_frac_zero', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(Expected, ExpectedS),
    assertion(sub_string(Out, 0, _, 0, ExpectedS)).

test(i64_boundaries_and_2pow53_2pow63_neighborhood) :-
    % Exact IEEE hex inputs (not rounded decimals). Note: 0x4340000000000001
    % is the next representable double ABOVE 2^53 (= 2^53+2); 2^53+1 is not
    % a distinct double (rounds to 2^53). fptosi window is [-2^63, +2^63).
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_bar = private constant [2 x i8] c"|\\00"
@.nf_sc = private constant [2 x i8] c";\\00"
@.nf_d = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %bar = getelementptr [2 x i8], [2 x i8]* @.nf_bar, i64 0, i64 0
  %sc = getelementptr [2 x i8], [2 x i8]* @.nf_sc, i64 0, i64 0
  %df = getelementptr [3 x i8], [3 x i8]* @.nf_d, i64 0, i64 0
  ; case: 2^53-1
  call i32 @wam_print_awk_number(i8* %mark, double 0x433FFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t0 = call i8* @wam_awk_num_text(double 0x433FFFFFFFFFFFFF, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t0)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i0 = call i1 @wam_awk_num_is_integral(double 0x433FFFFFFFFFFFFF)
  %i0z = zext i1 %i0 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i0z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: 2^53
  call i32 @wam_print_awk_number(i8* %mark, double 0x4340000000000000)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t1 = call i8* @wam_awk_num_text(double 0x4340000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t1)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i1 = call i1 @wam_awk_num_is_integral(double 0x4340000000000000)
  %i1z = zext i1 %i1 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i1z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: next representable above 2^53 (= 2^53+2 as decimal)
  call i32 @wam_print_awk_number(i8* %mark, double 0x4340000000000001)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t2 = call i8* @wam_awk_num_text(double 0x4340000000000001, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t2)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i2 = call i1 @wam_awk_num_is_integral(double 0x4340000000000001)
  %i2z = zext i1 %i2 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i2z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: immediate neighbor below +2^63 (inside fptosi window)
  call i32 @wam_print_awk_number(i8* %mark, double 0x43DFFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t3 = call i8* @wam_awk_num_text(double 0x43DFFFFFFFFFFFFF, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t3)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i3 = call i1 @wam_awk_num_is_integral(double 0x43DFFFFFFFFFFFFF)
  %i3z = zext i1 %i3 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i3z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: +2^63 (just outside window; far finite -> integral)
  call i32 @wam_print_awk_number(i8* %mark, double 0x43E0000000000000)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t4 = call i8* @wam_awk_num_text(double 0x43E0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t4)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i4 = call i1 @wam_awk_num_is_integral(double 0x43E0000000000000)
  %i4z = zext i1 %i4 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i4z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: immediate neighbor above +2^63 (outside window)
  call i32 @wam_print_awk_number(i8* %mark, double 0x43E0000000000001)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t5 = call i8* @wam_awk_num_text(double 0x43E0000000000001, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t5)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i5 = call i1 @wam_awk_num_is_integral(double 0x43E0000000000001)
  %i5z = zext i1 %i5 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i5z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: immediate neighbor more-negative than -2^63 (outside window)
  call i32 @wam_print_awk_number(i8* %mark, double 0xC3E0000000000001)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t6 = call i8* @wam_awk_num_text(double 0xC3E0000000000001, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t6)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i6 = call i1 @wam_awk_num_is_integral(double 0xC3E0000000000001)
  %i6z = zext i1 %i6 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i6z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: -2^63 (on the inclusive low bound; inside window)
  call i32 @wam_print_awk_number(i8* %mark, double 0xC3E0000000000000)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t7 = call i8* @wam_awk_num_text(double 0xC3E0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t7)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i7 = call i1 @wam_awk_num_is_integral(double 0xC3E0000000000000)
  %i7z = zext i1 %i7 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i7z)
  call i32 (i8*, ...) @printf(i8* %sc)
  ; case: immediate neighbor of -2^63 toward zero (inside window)
  call i32 @wam_print_awk_number(i8* %mark, double 0xC3DFFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %bar)
  %t8 = call i8* @wam_awk_num_text(double 0xC3DFFFFFFFFFFFFF, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t8)
  call i32 (i8*, ...) @printf(i8* %bar)
  %i8 = call i1 @wam_awk_num_is_integral(double 0xC3DFFFFFFFFFFFFF)
  %i8z = zext i1 %i8 to i32
  call i32 (i8*, ...) @printf(i8* %df, i32 %i8z)
  ret i32 0
}
',
    Expected = "9007199254740991|9007199254740991|1;9007199254740992|9007199254740992|1;9007199254740994|9007199254740994|1;9223372036854774784|9223372036854774784|1;9223372036854775808|9223372036854775808|1;9223372036854777856|9223372036854777856|1;-9223372036854777856|-9223372036854777856|1;-9223372036854775808|-9223372036854775808|1;-9223372036854774784|-9223372036854774784|1",
    run_numfmt_smoke('uw_awk_numfmt_i64_pow', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(Expected, ExpectedS),
    assertion(sub_string(Out, 0, _, 0, ExpectedS)).

test(large_finite_inf_nan_and_print_vs_text) :-
    % 1e300 print/text parity + integral; specials: non-integral for +inf,
    % -inf, and NaN; print-vs-text equality under THIS recorded libc (do not
    % claim a universal spelling of inf/nan).
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
@.nf_fmt = private constant [3 x i8] c"%d\\00"
@.nf_g = private constant [5 x i8] c"%.6g\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  %ff = getelementptr [3 x i8], [3 x i8]* @.nf_fmt, i64 0, i64 0
  %gf = getelementptr [5 x i8], [5 x i8]* @.nf_g, i64 0, i64 0
  %i300 = call i1 @wam_awk_num_is_integral(double 1.000000e+300)
  %i300i = zext i1 %i300 to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i300i)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 1.000000e+300)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t300 = call i8* @wam_awk_num_text(double 1.000000e+300, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t300)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; +inf
  %ip = call i1 @wam_awk_num_is_integral(double 0x7FF0000000000000)
  %ipz = zext i1 %ip to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %ipz)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FF0000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tp = call i8* @wam_awk_num_text(double 0x7FF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tp)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 (i8*, ...) @printf(i8* %gf, double 0x7FF0000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; -inf
  %in = call i1 @wam_awk_num_is_integral(double 0xFFF0000000000000)
  %inz = zext i1 %in to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %inz)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0xFFF0000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tn = call i8* @wam_awk_num_text(double 0xFFF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tn)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 (i8*, ...) @printf(i8* %gf, double 0xFFF0000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; NaN
  %ia = call i1 @wam_awk_num_is_integral(double 0x7FF8000000000000)
  %iaz = zext i1 %ia to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %iaz)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FF8000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  %ta = call i8* @wam_awk_num_text(double 0x7FF8000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %ta)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 (i8*, ...) @printf(i8* %gf, double 0x7FF8000000000000)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_large_special', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    split_string(Out, "|", "", Parts),
    Parts = [I300, P300, T300,
             IInf, PInf, TInf, LInf,
             INInf, PNInf, TNInf, LNInf,
             INan, PNan, TNan, LNan],
    assertion(I300 == "1"),
    assertion(P300 == T300),
    string_length(T300, Len300),
    assertion(Len300 > 100),
    assertion(Len300 < 400),
    assertion(IInf == "0"),
    assertion(INInf == "0"),
    assertion(INan == "0"),
    % Print/text parity under recorded libc; spellings match %.6g probe.
    assertion(PInf == TInf),
    assertion(TInf == LInf),
    assertion(PNInf == TNInf),
    assertion(TNInf == LNInf),
    assertion(PNan == TNan),
    assertion(TNan == LNan).

test(empty_fmt_prints_nothing_and_gawk_oracle_aligned_cases) :-
    % Empty format -> print nothing.
    DriverEmpty = '
@.nf_empty = private constant [1 x i8] c"\\00"
define i32 @main() {
entry:
  %e = getelementptr [1 x i8], [1 x i8]* @.nf_empty, i64 0, i64 0
  %r = call i32 @wam_print_awk_number(i8* %e, double 4.200000e+01)
  ret i32 %r
}
',
    run_numfmt_smoke('uw_awk_numfmt_empty_fmt', DriverEmpty, exit(0), OutE, ErrE),
    assertion(ErrE == ""),
    assertion(OutE == ""),
    % Live gawk under LC_ALL=C: print / tostring for aligned numeric cases.
    Cases = ["0", "1", "1.5", "1250000", "9007199254740992", "1e20"],
    maplist(assert_print_and_text_vs_gawk, Cases).

test(inherited_divergence_inf_nan_sign_prefix_not_widened) :-
    % gawk tostring of +inf is "+inf"; recorded libc %.6g may omit '+'.
    % Pin the gawk side and assert print==text under THIS libc (no universal
    % spelling claim for the helper output).
    gawk_num_tostring("+inf", GInf),
    assertion(GInf == "+inf"),
    gawk_num_tostring("+nan", GNan),
    assertion(GNan == "+nan"),
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FF0000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t1 = call i8* @wam_awk_num_text(double 0x7FF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t1)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FF8000000000000)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t2 = call i8* @wam_awk_num_text(double 0x7FF8000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t2)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_inf_nan_div', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    split_string(Out, "|", "", Parts),
    Parts = [PInf, TInf, PNan, TNan],
    assertion(PInf == TInf),
    assertion(PNan == TNan),
    % Documented divergence: gawk keeps a leading '+'; helpers follow libc.
    assertion(TInf \== GInf),
    assertion(TNan \== GNan).

test(buffer_capacity_holds_dbl_max_digits) :-
    % +DBL_MAX %.0f is 309 digits; -DBL_MAX is 310 chars (+sign); + NUL fits
    % in 400. Compare both to bigint (2^1024 - 2^971) with sign. Canary bytes
    % past the 400-byte cap must stay intact; returned pointer == buf.
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
@.nf_ok = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %region = alloca [404 x i8]
  %bufp = getelementptr [404 x i8], [404 x i8]* %region, i64 0, i64 0
  %c0 = getelementptr [404 x i8], [404 x i8]* %region, i64 0, i64 400
  %c1 = getelementptr [404 x i8], [404 x i8]* %region, i64 0, i64 401
  %c2 = getelementptr [404 x i8], [404 x i8]* %region, i64 0, i64 402
  %c3 = getelementptr [404 x i8], [404 x i8]* %region, i64 0, i64 403
  store i8 -91, i8* %c0
  store i8 90, i8* %c1
  store i8 -91, i8* %c2
  store i8 90, i8* %c3
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  %okf = getelementptr [3 x i8], [3 x i8]* @.nf_ok, i64 0, i64 0
  %tp = call i8* @wam_awk_num_text(double 0x7FEFFFFFFFFFFFFF, i8* %bufp)
  %peq = icmp eq i8* %tp, %bufp
  %peqi = zext i1 %peq to i32
  call i32 (i8*, ...) @printf(i8* %okf, i32 %peqi)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 (i8*, ...) @printf(i8* %tp)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FEFFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tn = call i8* @wam_awk_num_text(double 0xFFEFFFFFFFFFFFFF, i8* %bufp)
  %neq = icmp eq i8* %tn, %bufp
  %neqi = zext i1 %neq to i32
  call i32 (i8*, ...) @printf(i8* %okf, i32 %neqi)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 (i8*, ...) @printf(i8* %tn)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0xFFEFFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %sep)
  %v0 = load i8, i8* %c0
  %v1 = load i8, i8* %c1
  %v2 = load i8, i8* %c2
  %v3 = load i8, i8* %c3
  %e0 = icmp eq i8 %v0, -91
  %e1 = icmp eq i8 %v1, 90
  %e2 = icmp eq i8 %v2, -91
  %e3 = icmp eq i8 %v3, 90
  %a01 = and i1 %e0, %e1
  %a23 = and i1 %e2, %e3
  %aok = and i1 %a01, %a23
  %aoki = zext i1 %aok to i32
  call i32 (i8*, ...) @printf(i8* %okf, i32 %aoki)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_dbl_max_cap', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    split_string(Out, "|", "", Parts),
    Parts = [PtrP, TextP, PrintP, PtrN, TextN, PrintN, Canary],
    assertion(PtrP == "1"),
    assertion(PtrN == "1"),
    assertion(Canary == "1"),
    assertion(TextP == PrintP),
    assertion(TextN == PrintN),
    DblMaxInt is (1 << 1024) - (1 << 971),
    number_string(DblMaxInt, PosS),
    NegInt is -DblMaxInt,
    number_string(NegInt, NegS),
    assertion(TextP == PosS),
    assertion(TextN == NegS),
    string_length(TextP, LenP),
    string_length(TextN, LenN),
    assertion(LenP == 309),
    assertion(LenN == 310),
    assertion(LenN < 400).

:- end_tests(wam_llvm_awk_numfmt_runtime).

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
    write_wam_llvm_project([user:awk_numfmt_marker/0], Opts, LLPath),
    call(Goal).

run_numfmt_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_numfmt.ll', LLPath),
    numfmt_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_numfmt_marker/0], Opts, LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, DriverIR) ),
        close(Out)),
    clang_link_and_run(LLPath, Dir, ExpectedStatus, OutStr, ErrStr).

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
    ;   format(user_error, "~n[awk numfmt clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_numfmt_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr).

run_bin_separate_streams(BinPath, ExpectedStatus, OutStr, ErrStr) :-
    % Native drivers run under LC_ALL=C, matching the gawk oracle locale.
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

gawk_env(Env) :-
    native_c_locale_env(Env).

gawk_run(Args, OutStr) :-
    gawk_env(Env),
    process_create(path(gawk), Args,
                   [stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    read_string(Out, _, OutStr0),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    split_string(OutStr0, "\n", "\n", [OutStr|_]).

%% gawk_num_print(+NumText, -Printed)
%  Print (OFMT / integral path) of a numeric value under LC_ALL=C.
gawk_num_print(NumText, Printed) :-
    atomic_list_concat(['BEGIN{v=("', NumText, '"+0); print v}'], Prog),
    gawk_run([Prog], Printed).

gawk_num_tostring(NumText, Text) :-
    atomic_list_concat(['BEGIN{v=("', NumText, '"+0); printf "%s", (v"")}'], Prog),
    gawk_run([Prog], Text).

assert_print_and_text_vs_gawk(NumText) :-
    gawk_num_print(NumText, GPrint),
    gawk_num_tostring(NumText, GText),
    assertion(GPrint == GText),
    atom_number(NumText, Num),
    format(string(Lit), '~16e', [Num]),
    % Build driver that prints via both paths for this literal.
    format(string(Driver),
'@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  call i32 @wam_print_awk_number(i8* %mark, double ~w)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t = call i8* @wam_awk_num_text(double ~w, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t)
  ret i32 0
}
', [Lit, Lit]),
    atomic_list_concat(['uw_awk_numfmt_gawk_', NumText], Name0),
    % Sanitize name (dots).
    atom_codes(Name0, Codes),
    maplist(safe_name_code, Codes, SafeCodes),
    atom_codes(Name, SafeCodes),
    run_numfmt_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Err == ""),
    split_string(Out, "|", "", Parts),
    Parts = [P, T],
    assertion(P == T),
    atom_string(GPrint, GPrintS),
    assertion(P == GPrintS).

safe_name_code(0'., 0'_) :- !.
safe_name_code(C, C).

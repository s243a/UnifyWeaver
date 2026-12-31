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
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
@.nf_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  %ff = getelementptr [3 x i8], [3 x i8]* @.nf_fmt, i64 0, i64 0
  ; 2^53 exact: integral
  %i53 = call i1 @wam_awk_num_is_integral(double 0x4340000000000000)
  %i53i = zext i1 %i53 to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i53i)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t53 = call i8* @wam_awk_num_text(double 0x4340000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t53)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; 2^53+1 is not a distinct double (rounds to 2^53); still integral as 2^53
  %i53p = call i1 @wam_awk_num_is_integral(double 0x4340000000000001)
  %i53pi = zext i1 %i53p to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i53pi)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; 0.5 + 2^53 is fractional? 9007199254740992.5 is not representable;
  ; use 1.5 which is fractional
  %i15 = call i1 @wam_awk_num_is_integral(double 1.500000e+00)
  %i15i = zext i1 %i15 to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i15i)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; i64 min as double (-2^63): inside range, round-trip exact -> integral
  %imin = call i1 @wam_awk_num_is_integral(double 0xC3E0000000000000)
  %imini = zext i1 %imin to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %imini)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tmin = call i8* @wam_awk_num_text(double 0xC3E0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tmin)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; +2^63 itself is OUTSIDE the round-trip window (hi is olt); far + finite -> integral
  %i63 = call i1 @wam_awk_num_is_integral(double 0x43E0000000000000)
  %i63i = zext i1 %i63 to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i63i)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t63 = call i8* @wam_awk_num_text(double 0x43E0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t63)
  ret i32 0
}
',
    Expected = "1|9007199254740992|1|0|1|-9223372036854775808|1|9223372036854775808",
    run_numfmt_smoke('uw_awk_numfmt_i64_pow', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(Expected, ExpectedS),
    assertion(sub_string(Out, 0, _, 0, ExpectedS)).

test(large_finite_inf_nan_and_print_vs_text) :-
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
@.nf_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  %ff = getelementptr [3 x i8], [3 x i8]* @.nf_fmt, i64 0, i64 0
  ; 1e300: far finite -> integral; text is long %.0f
  %i300 = call i1 @wam_awk_num_is_integral(double 1.000000e+300)
  %i300i = zext i1 %i300 to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %i300i)
  call i32 (i8*, ...) @printf(i8* %sep)
  %t300 = call i8* @wam_awk_num_text(double 1.000000e+300, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t300)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 1.000000e+300)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; DBL_MAX
  %imax = call i1 @wam_awk_num_is_integral(double 0x7FEFFFFFFFFFFFFF)
  %imaxi = zext i1 %imax to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %imaxi)
  call i32 (i8*, ...) @printf(i8* %sep)
  ; +inf / -inf / nan: not integral; %.6g
  %iinf = call i1 @wam_awk_num_is_integral(double 0x7FF0000000000000)
  %iinfi = zext i1 %iinf to i32
  call i32 (i8*, ...) @printf(i8* %ff, i32 %iinfi)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tinf = call i8* @wam_awk_num_text(double 0x7FF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tinf)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tninf = call i8* @wam_awk_num_text(double 0xFFF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tninf)
  call i32 (i8*, ...) @printf(i8* %sep)
  %tnan = call i8* @wam_awk_num_text(double 0x7FF8000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %tnan)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_large_special', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    % Split and check pieces: print and text for 1e300 must match.
    % Unify outside assertion/1 so bindings are visible to later checks.
    split_string(Out, "|", "", Parts),
    Parts = [I300, T300, P300, IMax, IInf, TInf, TNInf, TNan],
    assertion(I300 == "1"),
    assertion(IMax == "1"),
    assertion(IInf == "0"),
    assertion(T300 == P300),
    assertion(sub_string(T300, 0, 1, _, "1")),
    string_length(T300, Len300),
    assertion(Len300 > 100),
    assertion(Len300 < 400),
    % libc %.6g: "inf" / "-inf" / "nan" (no leading +)
    assertion(TInf == "inf"),
    assertion(TNInf == "-inf"),
    assertion(TNan == "nan").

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
    % gawk tostring of +inf is "+inf"; libc %.6g is "inf". Pin hybrid/libc.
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
  %t1 = call i8* @wam_awk_num_text(double 0x7FF0000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t1)
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  call i32 (i8*, ...) @printf(i8* %sep)
  %t2 = call i8* @wam_awk_num_text(double 0x7FF8000000000000, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t2)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_inf_nan_div', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    assertion(sub_string(Out, 0, _, 0, "inf|nan")).

test(buffer_capacity_holds_dbl_max_digits) :-
    % DBL_MAX %.0f is 309 digits; with NUL fits in 400. Assert length and
    % that print and text match for the same value.
    Driver = '
@.nf_mark = private constant [2 x i8] c"x\\00"
@.nf_sep = private constant [2 x i8] c"|\\00"
define i32 @main() {
entry:
  %buf = alloca [400 x i8]
  %bufp = getelementptr [400 x i8], [400 x i8]* %buf, i64 0, i64 0
  %mark = getelementptr [2 x i8], [2 x i8]* @.nf_mark, i64 0, i64 0
  %sep = getelementptr [2 x i8], [2 x i8]* @.nf_sep, i64 0, i64 0
  %t = call i8* @wam_awk_num_text(double 0x7FEFFFFFFFFFFFFF, i8* %bufp)
  call i32 (i8*, ...) @printf(i8* %t)
  call i32 (i8*, ...) @printf(i8* %sep)
  call i32 @wam_print_awk_number(i8* %mark, double 0x7FEFFFFFFFFFFFFF)
  ret i32 0
}
',
    run_numfmt_smoke('uw_awk_numfmt_dbl_max_cap', Driver, exit(0), Out, Err),
    assertion(Err == ""),
    split_string(Out, "|", "", Parts),
    Parts = [Text, Print],
    assertion(Text == Print),
    string_length(Text, Len),
    assertion(Len == 309),
    assertion(Len < 400).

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
    process_create(BinPath, [],
                   [stdout(pipe(BOut)), stderr(pipe(BErr)), process(BPid)]),
    read_string(BOut, _, OutStr),
    read_string(BErr, _, ErrStr),
    close(BOut),
    close(BErr),
    process_wait(BPid, Status),
    assertion(Status == ExpectedStatus).

gawk_env(Env) :-
    getenv('PATH', Path),
    Env = ['LC_ALL'='C', 'PATH'=Path].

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

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A2c compatibility tests for @wam_strnum_cmp_double.
%
% Emission is OPT-IN via emit_awk_strnum_cmp_runtime(true), which IMPLIES
% Stage A2a (strnum) and A2b (numfmt) fragments so the module never emits
% unresolved @wam_looks_numeric / @wam_awk_num_text. Combining with explicit
% emit_awk_strnum_runtime(true) / emit_awk_numfmt_runtime(true) must not
% duplicate defines. Host @strtod / @strcmp decls come from the project.
%
% Lexical compares are checked against independently constructed full-length
% decimal strings (Prolog bigint / recorded formatter text), including cases
% where the first 63 characters agree and the difference is only past byte
% 64 (hybrid 64-byte snprintf truncates; port uses A2b's 400-byte contract).
% Native drivers and gawk oracles run under LC_ALL=C.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_strnum_cmp_runtime_ir/1,
      llvm_awk_numfmt_runtime_ir/1,
      llvm_awk_strnum_runtime_ir/1,
      llvm_awk_fatal_runtime_ir/1
    ]).

:- dynamic user:awk_strnum_cmp_marker/0.
user:awk_strnum_cmp_marker.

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

cmp_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_strnum_cmp'),
                    emit_awk_strnum_cmp_runtime(true)
                  ],
                  Opts).

:- begin_tests(wam_llvm_awk_strnum_cmp_runtime, [condition(tools_available)]).

test(fragment_defines_required_symbols_and_documents_prereqs) :-
    llvm_awk_strnum_cmp_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_double')),
    assertion(sub_atom(IR, _, _, _, '@wam_awk_num_text')),
    assertion(sub_atom(IR, _, _, _, 'alloca [400 x i8]')),
    assertion(sub_atom(IR, _, _, _, 'WAM_AWK_NUM_TEXT_CAP')),
    assertion(sub_atom(IR, _, _, _, 'emit_awk_strnum_cmp_runtime(true)')),
    assertion(sub_atom(IR, _, _, _, 'Deliberate deviation from hybrid')),
    assertion(sub_atom(IR, _, _, _, 'Pointer / buffer preconditions')),
    % No libc redeclares (real declare lines); no deferred symbols; no
    % hybrid size-64 alloca in the define body.
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare double @strtod')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare i32 @strcmp')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare i32 @snprintf')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_int')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_slices')),
    assertion(\+ sub_atom(IR, _, _, _, 'alloca [64 x i8]')).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_scmp_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_double")),
            assertion(\+ sub_string(Text, _, _, _, "define i8* @wam_awk_num_text")),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric"))
        )).

test(opt_in_project_emit_includes_helpers_and_prereqs) :-
    with_tmp_ll('uw_awk_scmp_opt_in', LLPath,
        [emit_awk_strnum_cmp_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_double")),
            assertion(sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")),
            assertion(sub_string(Text, _, _, _, "define i8* @wam_awk_num_text")),
            assertion(sub_string(Text, _, _, _, "define i8* @wam_awk_num_fmt")),
            assertion(sub_string(Text, _, _, _, "declare double @strtod(i8*, i8**)")),
            assertion(sub_string(Text, _, _, _, "declare i32 @strcmp(i8*, i8*)"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    with_tmp_ll('uw_awk_scmp_eq_default', LLDef,
        [module_name('awk_scmp_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_scmp_eq_false', LLFalse,
        [module_name('awk_scmp_eq'), emit_awk_strnum_cmp_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

test(a2c_alone_implies_a2a_a2b_no_unresolved_and_no_dupes) :-
    with_tmp_ll('uw_awk_scmp_a2c_alone', LLPath,
        [emit_awk_strnum_cmp_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            count_substr(Text, "define i8* @wam_awk_num_fmt", NF),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i32 @strcmp(i8*, i8*)", SC),
            count_substr(Text, "declare i32 @snprintf(i8*, i64, i8*, ...)", SN),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(NT == 1),
            assertion(NF == 1),
            assertion(ST == 1),
            assertion(SC == 1),
            assertion(SN == 1)
        )).

test(a2c_with_explicit_false_prereqs_still_includes_and_runs) :-
    % Reviewer condition A: emit_awk_strnum_cmp_runtime(true) with explicit
    % emit_awk_strnum_runtime(false) and emit_awk_numfmt_runtime(false) must
    % STILL splice A2a+A2b (implication wins over explicit false) so the
    % module never emits unresolved helpers — and must link + run.
    Opts = [ module_name('awk_scmp_explicit_false_prereqs'),
             emit_awk_strnum_cmp_runtime(true),
             emit_awk_strnum_runtime(false),
             emit_awk_numfmt_runtime(false)
           ],
    with_tmp_ll('uw_awk_scmp_explicit_false_prereqs', LLPath, Opts,
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(NT == 1)
        )),
    Driver = '
@.sc_s = private constant [2 x i8] c"1\\00"
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_double(i8* %p, i8 0, double 1.0)
  ret i32 %r
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmp_explicit_false_run', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmp.ll', LLPath2),
    write_wam_llvm_project([user:awk_strnum_cmp_marker/0], Opts, LLPath2),
    setup_call_cleanup(
        open(LLPath2, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    clang_link_and_run(LLPath2, Dir, exit(0), OutStr, ErrStr),
    assertion(ErrStr == ""),
    assertion(OutStr == "").

test(a1_a2a_a2b_a2c_together_no_duplicate_decls_or_defines) :-
    with_tmp_ll('uw_awk_scmp_all', LLPath,
        [ emit_awk_fatal_runtime(true),
          emit_awk_strnum_runtime(true),
          emit_awk_numfmt_runtime(true),
          emit_awk_strnum_cmp_runtime(true)
        ],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define void @wam_awk_div_zero_fatal", DZ),
            count_substr(Text, "define i8* @wam_awk_num_fmt", NF),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            count_substr(Text, "declare i32 @fflush(i8*)", FF),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i32 @strcmp(i8*, i8*)", SC),
            count_substr(Text, "declare i32 @printf(i8*, ...)", PF),
            count_substr(Text, "declare i32 @snprintf(i8*, i64, i8*, ...)", SN),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(DZ == 1),
            assertion(NF == 1),
            assertion(NT == 1),
            assertion(FF == 1),
            assertion(ST == 1),
            assertion(SC == 1),
            assertion(PF == 1),
            assertion(SN == 1)
        )).

test(default_emit_fails_to_link_with_undefined_cmp_double) :-
    Driver = '
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_double(i8* %p, i8 2, double 1.0)
  ret i32 %r
}
@.sc_s = private constant [2 x i8] c"x\\00"
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmp_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmp.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_cmp_marker/0],
        [module_name('awk_scmp_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_scmp_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_strnum_cmp_double")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(clang_argv_handles_paths_with_spaces) :-
    tmp_root(Root),
    directory_file_path(Root, 'uw awk scmp spaces', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk scmp.ll', LLPath),
    cmp_opts([module_name('awk_scmp_spaces')], Opts),
    write_wam_llvm_project([user:awk_strnum_cmp_marker/0], Opts, LLPath),
    Driver = '
@.sc_s = private constant [2 x i8] c"1\\00"
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_double(i8* %p, i8 0, double 1.0)
  %ok = icmp eq i32 %r, 0
  br i1 %ok, label %yes, label %no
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
    directory_file_path(Dir, 'awk scmp bin', BinPath),
    clang_compile(LLPath, BinPath, COut, CErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[spaces clang]~n~w~n~w~n", [COut, CErr]),
        throw(awk_scmp_spaces_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, exit(0), Bout, Berr),
    assertion(Bout == ""),
    assertion(Berr == "").

test(port_lexical_deviation_documented_vs_hybrid) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2c/compare_awk_strnum_cmp_bodies.py'],
        [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    ->  assertion(sub_string(OutStr, _, _, _, "DEVIATION_OK")),
        assertion(sub_string(OutStr, _, _, _, "DEVIATION_BLOCK cd.lexical")),
        assertion(sub_string(OutStr, _, _, _, "@wam_awk_num_text")),
        assertion(sub_string(OutStr, _, _, _, "alloca [64 x i8]"))
    ;   format(user_error, "~n[body compare]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(awk_scmp_body_mismatch(Status))
    ).

test(hybrid_truncation_wrong_port_full_text_right) :-
    % Key receipt: lexical compare of the exact DBL_MAX decimal against
    % DBL_MAX. Hybrid 64-byte snprintf truncates -> non-zero; port via
    % @wam_awk_num_text (400) -> 0. Also: the 63-char prefix alone compares
    % equal under hybrid (wrong) and less-than under port (right).
    dbl_max_decimal(Full),
    sub_string(Full, 0, 63, _, Trunc63),
    assertion(string_length(Full, 309)),
    assertion(string_length(Trunc63, 63)),
    build_truncation_driver(Full, Trunc63, Driver),
    % Hybrid path: A2a+A2b + hybrid 64-byte define.
    llvm_awk_strnum_runtime_ir(A2a),
    llvm_awk_numfmt_runtime_ir(A2b),
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2c/hybrid_awk_strnum_cmp_double.ll',
        HybridDef, []),
    HybridMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)
',
    atomic_list_concat([HybridMod, '\n', A2a, '\n', A2b, '\n', HybridDef],
                       HybridStandalone),
    run_standalone_ir_smoke('uw_awk_scmp_hybrid_trunc', HybridStandalone,
                            Driver, exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    % Full text vs truncated format -> non-zero; trunc63 vs truncated format -> 0.
    assertion(OutH == "1|0"),
    % Port path.
    run_scmp_smoke('uw_awk_scmp_port_trunc', Driver, exit(0), OutP, ErrP),
    assertion(ErrP == ""),
    % Full text equal; trunc63 is a proper prefix -> -1.
    assertion(OutP == "0|-1").

test(lexical_beyond_byte_64_distinguishes_near_strings) :-
    % First 63 chars of DBL_MAX agree; mutate only past byte 64. Hybrid
    % cannot tell Full from Mutated (both strcmp against the same 63-char
    % truncated operand and yield the same non-zero sign). Port returns 0
    % for Full and non-zero for Mutated.
    dbl_max_decimal(Full),
    string_length(Full, Len),
    MutPos is 100,
    assertion(MutPos < Len),
    sub_string(Full, 0, MutPos, After, Pref),
    sub_string(Full, MutPos, 1, After1, One),
    sub_string(Full, _, After1, 0, Suf),
    ( One == "0" -> New = "1" ; New = "0" ),
    atomic_list_concat([Pref, New, Suf], Mutated),
    assertion(Mutated \== Full),
    sub_string(Full, 0, 63, _, T1),
    sub_string(Mutated, 0, 63, _, T2),
    assertion(T1 == T2),
    build_beyond64_driver(Full, Mutated, Driver),
    llvm_awk_strnum_runtime_ir(A2a),
    llvm_awk_numfmt_runtime_ir(A2b),
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2c/hybrid_awk_strnum_cmp_double.ll',
        HybridDef, []),
    HybridMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)
',
    atomic_list_concat([HybridMod, '\n', A2a, '\n', A2b, '\n', HybridDef],
                       HybridStandalone),
    run_standalone_ir_smoke('uw_awk_scmp_hybrid_beyond64', HybridStandalone,
                            Driver, exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    split_string(OutH, "|", "", [H0, H1]),
    assertion(H0 \== "0"),
    assertion(H1 \== "0"),
    assertion(H0 == H1),   % hybrid cannot distinguish
    run_scmp_smoke('uw_awk_scmp_port_beyond64', Driver, exit(0), OutP, ErrP),
    assertion(ErrP == ""),
    split_string(OutP, "|", "", [P0, P1]),
    assertion(P0 == "0"),
    % Exact sign of Mutated vs full DBL_MAX text (not merely nonzero).
    (   New @< One
    ->  ExpectMut = "-1"
    ;   ExpectMut = "1"
    ),
    assertion(P1 == ExpectMut).

test(numeric_vs_lexical_kind_paths_caller_decided) :-
    % Kind tags are caller provenance (0=number, 1=strnum, 2=string literal).
    % Numeric iff kind 0, or kind 1 and looks_numeric. Kind 2 always lexical.
    assert_cmp_double("10", 0, 9.0, 1),          % numeric 10 > 9
    assert_cmp_double("10", 1, 9.0, 1),          % strnum looks numeric
    assert_cmp_double("10", 2, 9.0, -1),         % literal -> lexical "10" vs "9"
    assert_cmp_double("9x", 1, 9.0, 1),          % non-numeric strnum -> lexical
    assert_cmp_double("9x", 0, 9.0, 0),          % kind number: strtod("9x")=9
    assert_cmp_double("abc", 2, 1.5, 1),         % lexical "abc" vs "1.5"
    assert_cmp_double("1.5", 0, 1.5, 0),
    assert_cmp_double("2", 0, 1.5, 1),
    assert_cmp_double("-1", 0, 0.0, -1).

test(dbl_max_1e300_both_signs_vs_independent_text) :-
    % Compare against independently constructed full-length decimal text
    % (Prolog bigint for ±DBL_MAX; Python int(float) for ±1e300 — NOT A2b's
    % formatter). Then cross-check live gawk under LC_ALL=C for full text
    % and the 63-char prefix against the same numeric values.
    dbl_max_decimal(PosMax),
    atomic_list_concat(['-', PosMax], NegMax),
    assert_lexical_eq_text(PosMax, '0x7FEFFFFFFFFFFFFF'),
    assert_lexical_eq_text(NegMax, '0xFFEFFFFFFFFFFFFF'),
    python_exact_integral_text(1.0e300, Text300),
    string_length(Text300, Len300),
    assertion(Len300 > 64),
    assertion(Len300 < 400),
    assert_lexical_eq_text(Text300, '1.000000e+300'),
    python_exact_integral_text(-1.0e300, TextN300),
    assert_lexical_eq_text(TextN300, '-1.000000e+300'),
    % Live gawk (LC_ALL=C): full text equals; 63-prefix is less.
    sub_string(PosMax, 0, 63, _, PrefMax),
    sub_string(NegMax, 0, 63, _, PrefNeg),
    sub_string(Text300, 0, 63, _, Pref300),
    sub_string(TextN300, 0, 63, _, PrefN300),
    gawk_str_cmp_num_expr(PosMax, '1.7976931348623157e+308', 0),
    gawk_str_cmp_num_expr(PrefMax, '1.7976931348623157e+308', -1),
    gawk_str_cmp_num_expr(NegMax, '-1.7976931348623157e+308', 0),
    gawk_str_cmp_num_expr(PrefNeg, '-1.7976931348623157e+308', -1),
    gawk_str_cmp_num_expr(Text300, '1e300', 0),
    gawk_str_cmp_num_expr(Pref300, '1e300', -1),
    gawk_str_cmp_num_expr(TextN300, '-1e300', 0),
    gawk_str_cmp_num_expr(PrefN300, '-1e300', -1),
    % Port kind-2 matches those gawk cells.
    assert_cmp_double(PrefMax, 2, '0x7FEFFFFFFFFFFFFF', -1),
    assert_cmp_double(PrefNeg, 2, '0xFFEFFFFFFFFFFFFF', -1),
    assert_cmp_double(Pref300, 2, '1.000000e+300', -1),
    assert_cmp_double(PrefN300, 2, '-1.000000e+300', -1).

test(pow53_pow63_neighborhood_fractional_and_trailing_zeros) :-
    % Numeric equality (kind 0) plus KIND-2 lexical pins against independently
    % computed exact decimal strings for both signs and the immediate
    % representable doubles on either side of ±2^63. Also a true fractional
    % %.6g rounding case (1.23456789 -> "1.23457") and trailing-zero integrals.
    assert_cmp_double("9007199254740992", 0, '0x4340000000000000', 0),  % 2^53
    assert_cmp_double("9007199254740991", 0, '0x433FFFFFFFFFFFFF', 0),  % 2^53-1
    assert_cmp_double("9007199254740994", 0, '0x4340000000000001', 0),  % next
    assert_cmp_double("9223372036854775808", 0, '0x43E0000000000000', 0), % 2^63
    assert_cmp_double("-9223372036854775808", 0, '0xC3E0000000000000', 0),
    % Kind-2 lexical: exact independent decimals (from IEEE hex via Python).
    assert_cmp_double("9007199254740991", 2, '0x433FFFFFFFFFFFFF', 0),
    assert_cmp_double("9007199254740992", 2, '0x4340000000000000', 0),
    assert_cmp_double("9007199254740994", 2, '0x4340000000000001', 0),
    assert_cmp_double("9223372036854774784", 2, '0x43DFFFFFFFFFFFFF', 0), % below +2^63
    assert_cmp_double("9223372036854775808", 2, '0x43E0000000000000', 0),
    assert_cmp_double("9223372036854777856", 2, '0x43E0000000000001', 0), % above +2^63
    assert_cmp_double("-9223372036854777856", 2, '0xC3E0000000000001', 0), % more-neg
    assert_cmp_double("-9223372036854775808", 2, '0xC3E0000000000000', 0),
    assert_cmp_double("-9223372036854774784", 2, '0xC3DFFFFFFFFFFFFF', 0), % toward 0
    % Neighbor mismatch signs (lexical).
    assert_cmp_double("9223372036854774784", 2, '0x43E0000000000000', -1),
    assert_cmp_double("9223372036854777856", 2, '0x43E0000000000000', 1),
    % Fractional: numeric path.
    assert_cmp_double("1.5", 0, 1.5, 0),
    assert_cmp_double("1.25", 0, 1.5, -1),
    % Lexical fractional: kind 2 vs "%.6g" text.
    assert_cmp_double("1.5", 2, 1.5, 0),
    assert_cmp_double("1.50", 2, 1.5, 1),   % "1.50" > "1.5" lexically
    % True %.6g rounding: 1.23456789 formats as "1.23457" under recorded libc.
    libc_ofmt_text('1.23456789', FracText),
    assertion(FracText == "1.23457"),
    assert_cmp_double("1.23457", 2, 1.23456789, 0),
    assert_cmp_double("1.23456", 2, 1.23456789, -1),
    assert_cmp_double("1.23458", 2, 1.23456789, 1),
    % Large integral with trailing zeros in its decimal spelling (1e20).
    assert_cmp_double("100000000000000000000", 2, 1.0e20, 0),
    assert_cmp_double("1000000000000000000000", 2, 1.0e20, 1).

test(signed_zero_bits_lexical_numeric_and_gawk) :-
    % Genuine negative zero via IEEE bits 0x8000000000000000 (not -0.0
    % written as a decimal literal that some paths normalize early).
    NegZero = '0x8000000000000000',
    % Numeric kinds: -0.0 == +0.0 under ordered compare.
    assert_cmp_double("0", 0, NegZero, 0),
    assert_cmp_double("-0", 0, NegZero, 0),
    assert_cmp_double("0.0", 0, NegZero, 0),
    assert_cmp_double("0", 1, NegZero, 0),
    % Kind-2 lexical: port routes through @wam_awk_num_text which applies
    % A2b's fadd %v,0.0, so the lexical operand is "0" (not libc "%.0f" of
    % raw -0.0 which spells "-0"). Pin against "0", "-0", "0.0".
    assert_cmp_double("0", 2, NegZero, 0),
    assert_cmp_double("-0", 2, NegZero, -1),
    assert_cmp_double("0.0", 2, NegZero, 1),
    % Live gawk under LC_ALL=C with GENUINE negative zero (sign-printed
    % before compare). Note: ("-0"+0) alone erases the sign to +0; construct
    % via (-1)*0 and verify SIGN=-0, then string-vs-number lexical cells.
    gawk_negzero_sign_and_lex(SignProbe, G0, GM0, G00),
    assertion(SignProbe == "-0"),
    assertion(G0 == 0),
    assertion(GM0 == -1),
    assertion(G00 == 1),
    % gawk tostring of genuine -0 is "0" — agrees with A2b normalization.
    % Reusing that normalize in the A2c lexical path is a deliberate hybrid
    % deviation that ALIGNS with gawk (hybrid 64-byte path would strcmp
    % against libc "%.0f"/"%.6g" of raw -0.0 = "-0").
    assertion(G0 == 0),
    assertion(GM0 == -1),
    assertion(G00 == 1).

test(inf_nan_recorded_libc_and_gawk_aligned_cases) :-
    % Specials are non-integral -> "%.6g" lexical text under recorded libc.
    libc_ofmt_text('0x7FF0000000000000', InfText),
    libc_ofmt_text('0xFFF0000000000000', NInfText),
    libc_ofmt_text('0x7FF8000000000000', NanText),
    assert_lexical_eq_text(InfText, '0x7FF0000000000000'),
    assert_lexical_eq_text(NInfText, '0xFFF0000000000000'),
    assert_lexical_eq_text(NanText, '0x7FF8000000000000'),
    % Numeric +inf.
    assert_cmp_double("1", 0, '0x7FF0000000000000', -1),
    % Numeric NaN: both ordered fcmp olt/ogt fail (unordered), so the
    % unchanged hybrid body falls through to ret 0. Pin as inherited
    % unordered-comparison collapse — NOT a gawk-parity claim.
    assert_cmp_double("1", 0, '0x7FF8000000000000', 0),
    assert_cmp_double("0", 0, '0x7FF8000000000000', 0),
    assert_cmp_double("nan", 0, '0x7FF8000000000000', 0),
    % Aligned gawk cases under LC_ALL=C for ordinary numbers.
    gawk_str_cmp_num("abc", "1.5", G1),
    assert_cmp_double("abc", 2, 1.5, G1),
    gawk_str_cmp_num("10", "9", G2),
    assert_cmp_double("10", 2, 9.0, G2),
    gawk_str_cmp_num("1.5", "1.5", G3),
    assert_cmp_double("1.5", 2, 1.5, G3),
    % Live gawk spelling probe (this recorded gawk 5.2.x): +inf/+nan keep '+'.
    % Helpers follow recorded libc %.6g (often without '+') — pinned divergence.
    gawk_num_tostring("+inf", GInf),
    assertion(GInf == "+inf"),
    assertion(InfText \== GInf),
    gawk_num_tostring("+nan", GNan),
    assertion(GNan == "+nan"),
    assertion(NanText \== GNan).

test(negative_dbl_max_prefix_truncation_receipt) :-
    % Same truncation receipt for -DBL_MAX (310 chars). Hybrid: full text
    % non-equal and 63-prefix equal; port: full equal and prefix less.
    dbl_max_decimal(Pos),
    atomic_list_concat(['-', Pos], Neg),
    assertion(string_length(Neg, 310)),
    sub_string(Neg, 0, 63, _, Trunc63),
    build_truncation_driver_hex(Neg, Trunc63, '0xFFEFFFFFFFFFFFFF', Driver),
    llvm_awk_strnum_runtime_ir(A2a),
    llvm_awk_numfmt_runtime_ir(A2b),
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2c/hybrid_awk_strnum_cmp_double.ll',
        HybridDef, []),
    HybridMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)
',
    atomic_list_concat([HybridMod, '\n', A2a, '\n', A2b, '\n', HybridDef],
                       HybridStandalone),
    run_standalone_ir_smoke('uw_awk_scmp_hybrid_negmax', HybridStandalone,
                            Driver, exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    assertion(OutH == "1|0"),
    run_scmp_smoke('uw_awk_scmp_port_negmax', Driver, exit(0), OutP, ErrP),
    assertion(ErrP == ""),
    assertion(OutP == "0|-1").

:- end_tests(wam_llvm_awk_strnum_cmp_runtime).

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
    write_wam_llvm_project([user:awk_strnum_cmp_marker/0], Opts, LLPath),
    call(Goal).

run_scmp_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmp.ll', LLPath),
    cmp_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_strnum_cmp_marker/0], Opts, LLPath),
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
    ;   format(user_error, "~n[awk scmp clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_scmp_clang_failed(CStatus))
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

dbl_max_decimal(Text) :-
    DblMaxInt is (1 << 1024) - (1 << 971),
    number_string(DblMaxInt, Text).

%% cstring_global(+String, +Name, -IR, -Len)
%  Emit a private constant global for a NUL-terminated C string. LLVM c"..."
%  escapes use hex \\XX for non-printables; ordinary digits/sign stay raw.
cstring_global(String, Name, IR, Len) :-
    string_codes(String, Codes),
    maplist(llvm_c_escape, Codes, EscParts),
    atomic_list_concat(EscParts, Body),
    length(Codes, N),
    Len is N + 1,
    format(string(IR),
           '@.~w = private constant [~d x i8] c"~w\\00"',
           [Name, Len, Body]).

llvm_c_escape(C, Esc) :-
    (   C >= 0x20, C =< 0x7e, C \= 0x22, C \= 0x5c
    ->  char_code(Esc, C)
    ;   format(string(Esc), '\\~|~`0t~16r~2+', [C])
    ).

build_truncation_driver(Full, Trunc63, Driver) :-
    build_truncation_driver_hex(Full, Trunc63, '0x7FEFFFFFFFFFFFFF', Driver).

build_truncation_driver_hex(Full, Trunc63, HexLit, Driver) :-
    cstring_global(Full, 'sc_full', FullIR, FullLen),
    cstring_global(Trunc63, 'sc_tr63', TruncIR, TruncLen),
    format(string(Driver),
'~w
~w
@.sc_fmt = private constant [6 x i8] c"%d|%d\\00"
define i32 @main() {
entry:
  %pf = getelementptr [~d x i8], [~d x i8]* @.sc_full, i64 0, i64 0
  %pt = getelementptr [~d x i8], [~d x i8]* @.sc_tr63, i64 0, i64 0
  %fmt = getelementptr [6 x i8], [6 x i8]* @.sc_fmt, i64 0, i64 0
  %r0 = call i32 @wam_strnum_cmp_double(i8* %pf, i8 2, double ~w)
  %r1 = call i32 @wam_strnum_cmp_double(i8* %pt, i8 2, double ~w)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r0, i32 %r1)
  ret i32 0
}
', [FullIR, TruncIR, FullLen, FullLen, TruncLen, TruncLen, HexLit, HexLit]).

build_beyond64_driver(Full, Mutated, Driver) :-
    cstring_global(Full, 'sc_full', FullIR, FullLen),
    cstring_global(Mutated, 'sc_mut', MutIR, MutLen),
    format(string(Driver),
'~w
~w
@.sc_fmt = private constant [6 x i8] c"%d|%d\\00"
define i32 @main() {
entry:
  %pf = getelementptr [~d x i8], [~d x i8]* @.sc_full, i64 0, i64 0
  %pm = getelementptr [~d x i8], [~d x i8]* @.sc_mut, i64 0, i64 0
  %fmt = getelementptr [6 x i8], [6 x i8]* @.sc_fmt, i64 0, i64 0
  %r0 = call i32 @wam_strnum_cmp_double(i8* %pf, i8 2, double 0x7FEFFFFFFFFFFFFF)
  %r1 = call i32 @wam_strnum_cmp_double(i8* %pm, i8 2, double 0x7FEFFFFFFFFFFFFF)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r0, i32 %r1)
  ret i32 0
}
', [FullIR, MutIR, FullLen, FullLen, MutLen, MutLen]).

assert_cmp_double(AsText, AKind, BVal, Expected) :-
    format_double_lit(BVal, Lit),
    cstring_global(AsText, 'sc_as', AsIR, AsLen),
    format(string(Driver),
'~w
@.sc_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %pa = getelementptr [~d x i8], [~d x i8]* @.sc_as, i64 0, i64 0
  %fmt = getelementptr [3 x i8], [3 x i8]* @.sc_fmt, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_double(i8* %pa, i8 ~d, double ~w)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r)
  ret i32 0
}
', [AsIR, AsLen, AsLen, AKind, Lit]),
    atomic_list_concat(['uw_awk_scmp_cell_', AsText, '_', AKind], Name0),
    sanitize_name(Name0, Name),
    run_scmp_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(Expected, ExpS),
    assertion(Out == ExpS).

assert_lexical_eq_text(Text, DoubleLit) :-
    cstring_global(Text, 'sc_as', AsIR, AsLen),
    format(string(Driver),
'~w
@.sc_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %pa = getelementptr [~d x i8], [~d x i8]* @.sc_as, i64 0, i64 0
  %fmt = getelementptr [3 x i8], [3 x i8]* @.sc_fmt, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_double(i8* %pa, i8 2, double ~w)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r)
  ret i32 0
}
', [AsIR, AsLen, AsLen, DoubleLit]),
    atomic_list_concat(['uw_awk_scmp_lexeq_', DoubleLit], Name0),
    sanitize_name(Name0, Name),
    run_scmp_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Err == ""),
    assertion(Out == "0").

format_double_lit(V, Lit) :-
    (   number(V)
    ->  (   integer(V)
        ->  format(string(Lit), '~16e', [V])
        ;   format(string(Lit), '~16e', [V])
        )
    ;   Lit = V   % already an atom/string hex literal like 0x...
    ).

sanitize_name(Name0, Name) :-
    atom_codes(Name0, Codes),
    maplist(safe_name_code, Codes, SafeCodes),
    atom_codes(Name, SafeCodes).

safe_name_code(C, 0'_) :-
    \+ ( C >= 0'a, C =< 0'z ),
    \+ ( C >= 0'A, C =< 0'Z ),
    \+ ( C >= 0'0, C =< 0'9 ),
    !.
safe_name_code(C, C).

%% python_exact_integral_text(+Float, -Text)
%  Independent full-length "%.0f"-style decimal of an integral double, via
%  Python's exact integer formatting of the float's integer value.
python_exact_integral_text(Float, Text) :-
    format(string(Py),
           'import sys; x=float(~16e); sys.stdout.write(format(int(x), "d"))',
           [Float]),
    process_create(path(python3), ['-c', Py],
                   [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, Text),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == "").

%% libc_ofmt_text(+HexOrFloat, -Text)
%  Recorded libc "%.6g" spelling (same path A2b uses for non-integral).
libc_ofmt_text(HexLit, Text) :-
    format(string(Driver),
'@.sc_g = private constant [5 x i8] c"%.6g\\00"
@.sc_buf = global [64 x i8] zeroinitializer
define i32 @main() {
entry:
  %g = getelementptr [5 x i8], [5 x i8]* @.sc_g, i64 0, i64 0
  %b = getelementptr [64 x i8], [64 x i8]* @.sc_buf, i64 0, i64 0
  call i32 (i8*, i64, i8*, ...) @snprintf(i8* %b, i64 64, i8* %g, double ~w)
  call i32 (i8*, ...) @printf(i8* %b)
  ret i32 0
}
', [HexLit]),
    % Minimal module: just snprintf/printf.
    Mod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)
',
    atomic_list_concat(['uw_awk_scmp_libc_', HexLit], Name0),
    sanitize_name(Name0, Name),
    run_standalone_ir_smoke(Name, Mod, Driver, exit(0), Text, Err),
    assertion(Err == "").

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

gawk_num_tostring(NumText, Text) :-
    atomic_list_concat(['BEGIN{v=("', NumText, '"+0); printf "%s", (v"")}'], Prog),
    gawk_run([Prog], Text).

%% gawk_str_cmp_num(+Str, +NumText, -Sign)
%  Live gawk under LC_ALL=C: string operand compared to a number (forces
%  lexical tostring of the number). Returns -1/0/1.
gawk_str_cmp_num(Str, NumText, Sign) :-
    atomic_list_concat(
        ['BEGIN{s="', Str, '"; n=("', NumText,
         '"+0); if (s<n) print -1; else if (s>n) print 1; else print 0}'],
        Prog),
    gawk_run([Prog], Out),
    atom_number(Out, Sign).

%% gawk_str_cmp_num_expr(+Str, +NumExpr, +ExpectedSign)
%  Like gawk_str_cmp_num but NumExpr is a raw gawk numeric expression
%  (e.g. 1e300, 1.7976931348623157e+308) — avoids ("big"+0) parsing issues
%  for values that do not round-trip through decimal string +0.
gawk_str_cmp_num_expr(Str, NumExpr, ExpectedSign) :-
    format(string(Prog),
           'BEGIN{s="~w"; n=(~w); if (s<n) print -1; else if (s>n) print 1; else print 0}',
           [Str, NumExpr]),
    gawk_run([Prog], Out),
    atom_number(Out, Sign),
    assertion(Sign == ExpectedSign).

%% gawk_negzero_sign_and_lex(-SignProbe, -Cmp0, -CmpM0, -Cmp00)
%  Construct genuine negative zero as (-1)*0 (NOT ("-0"+0), which erases the
%  sign). SignProbe is sprintf("%+g") without the leading '+' expectation —
%  we print with %+g and take the raw token (expected "-0"). Then lexical
%  string-vs-number compares for "0", "-0", "0.0".
gawk_negzero_sign_and_lex(SignProbe, Cmp0, CmpM0, Cmp00) :-
    Prog = 'BEGIN{nz=(-1)*0; printf "SIGN=%+g\\n", nz; s="0"; if (s<nz) r=-1; else if (s>nz) r=1; else r=0; printf "C0=%d\\n", r; s="-0"; if (s<nz) r=-1; else if (s>nz) r=1; else r=0; printf "CM0=%d\\n", r; s="0.0"; if (s<nz) r=-1; else if (s>nz) r=1; else r=0; printf "C00=%d\\n", r}',
    gawk_env(Env),
    process_create(path(gawk), [Prog],
                   [stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    split_string(OutStr, "\n", "\n", Lines),
    member(SignLine, Lines),
    sub_string(SignLine, 0, _, _, "SIGN="),
    !,
    sub_string(SignLine, 5, _, 0, SignProbe),
    gawk_parse_tagged(Lines, "C0=", Cmp0),
    gawk_parse_tagged(Lines, "CM0=", CmpM0),
    gawk_parse_tagged(Lines, "C00=", Cmp00).

gawk_parse_tagged(Lines, Tag, Num) :-
    member(Line, Lines),
    atom_string(Tag, TagS),
    sub_string(Line, 0, _, _, TagS),
    !,
    atom_length(Tag, TL),
    sub_string(Line, TL, _, 0, Rest),
    atom_number(Rest, Num).

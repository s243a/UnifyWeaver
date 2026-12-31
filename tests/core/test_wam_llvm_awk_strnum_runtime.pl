:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A2a compatibility tests for the C-string numeric/strnum cluster:
%   @wam_awk_numeric_start/1
%   @wam_awk_strtod/1
%   @wam_looks_numeric/1
%   @wam_strnum_truth/1
%   @wam_strnum_cmp/4
%
% Emission is OPT-IN via emit_awk_strnum_runtime(true). Default main modules
% omit the helpers. The opt-in fragment REQUIRES the host module's existing
% @strtod / @strcmp declarations (write_wam_llvm_project/3 externals).
%
% Kind tags for @wam_strnum_cmp are caller-decided provenance (0=number,
% 1=strnum/input-derived, 2=string literal) - not inferred by these helpers.
%
% Live gawk oracle probes (type/coercion/truth) run under LC_ALL=C with
% FS="\n" so the whole record is $1 (spaces/tabs preserved). The cmp-kind
% matrix is PINNED helper behavior (caller provenance), not a live oracle.
% Inherited divergences (signed specials +inf/-nan) are asserted as plawk
% behavior, not widened. Test C-string fixtures are ASCII-only; LLVM \\XX
% escapes are hexadecimal.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_strnum_runtime_ir/1,
      llvm_awk_fatal_runtime_ir/1
    ]).

:- dynamic user:awk_strnum_marker/0.
user:awk_strnum_marker.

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

strnum_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_strnum'),
                    emit_awk_strnum_runtime(true)
                  ],
                  Opts).

:- begin_tests(wam_llvm_awk_strnum_runtime, [condition(tools_available)]).

test(fragment_defines_required_symbols_and_documents_host_decls) :-
    llvm_awk_strnum_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_looks_numeric')),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_strnum_truth')),
    assertion(sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp')),
    assertion(sub_atom(IR, _, _, _, 'define i1 @wam_awk_numeric_start')),
    assertion(sub_atom(IR, _, _, _, 'define double @wam_awk_strtod')),
    assertion(sub_atom(IR, _, _, _, 'Host-module requirements')),
    assertion(sub_atom(IR, _, _, _, 'strtod(i8*, i8**)')),
    assertion(sub_atom(IR, _, _, _, 'strcmp(i8*, i8*)')),
    assertion(sub_atom(IR, _, _, _, 'Pointer preconditions')),
    % Fragment does not declare @strtod/@strcmp - host module must provide them.
    assertion(\+ sub_atom(IR, _, _, _, 'declare double @strtod')),
    assertion(\+ sub_atom(IR, _, _, _, 'declare i32 @strcmp')),
    % Deferred symbols must not sneak in.
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_slices')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i64 @wam_sv_set')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i8* @wam_awk_num_text')).

test(opt_in_module_provides_host_strtod_and_strcmp_decls) :-
    with_tmp_ll('uw_awk_strnum_host_decls', LLPath,
        [emit_awk_strnum_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "declare double @strtod(i8*, i8**)")),
            assertion(sub_string(Text, _, _, _, "declare i32 @strcmp(i8*, i8*)")),
            assertion(sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")),
            assertion(sub_string(Text, _, _, _, "define double @wam_awk_strtod"))
        )).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_strnum_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_strnum_truth")),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp")),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_awk_numeric_start")),
            assertion(\+ sub_string(Text, _, _, _, "define double @wam_awk_strtod"))
        )).

test(opt_in_project_emit_includes_helpers) :-
    with_tmp_ll('uw_awk_strnum_opt_in', LLPath,
        [emit_awk_strnum_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            assertion(sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")),
            assertion(sub_string(Text, _, _, _, "define double @wam_awk_strtod")),
            assertion(sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    with_tmp_ll('uw_awk_strnum_eq_default', LLDef,
        [module_name('awk_strnum_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_strnum_eq_false', LLFalse,
        [module_name('awk_strnum_eq'), emit_awk_strnum_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

test(a1_and_a2a_together_no_duplicate_decls_or_defines) :-
    with_tmp_ll('uw_awk_strnum_a1_a2a', LLPath,
        [emit_awk_fatal_runtime(true), emit_awk_strnum_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define void @wam_awk_div_zero_fatal", DZ),
            count_substr(Text, "declare i32 @fflush(i8*)", FF),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i32 @strcmp(i8*, i8*)", SC),
            assertion(LN == 1),
            assertion(DZ == 1),
            assertion(FF == 1),
            assertion(ST == 1),
            assertion(SC == 1)
        )).

test(default_emit_fails_to_link_with_undefined_looks_numeric_symbol) :-
    Driver = '
define i32 @main() {
entry:
  %p = getelementptr [4 x i8], [4 x i8]* @.s, i64 0, i64 0
  %b = call i1 @wam_looks_numeric(i8* %p)
  %z = zext i1 %b to i32
  ret i32 %z
}
@.s = private constant [4 x i8] c"123\\00"
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_strnum_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_strnum.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_marker/0],
        [module_name('awk_strnum_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_strnum_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_looks_numeric")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(clang_argv_handles_paths_with_spaces) :-
    tmp_root(Root),
    directory_file_path(Root, 'uw awk strnum spaces', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk strnum.ll', LLPath),
    strnum_opts([module_name('awk_strnum_spaces')], Opts),
    write_wam_llvm_project([user:awk_strnum_marker/0], Opts, LLPath),
    Driver = '
@.s = private constant [2 x i8] c"1\\00"
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.s, i64 0, i64 0
  %b = call i1 @wam_looks_numeric(i8* %p)
  %ok = icmp eq i1 %b, 1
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
    directory_file_path(Dir, 'awk strnum bin', BinPath),
    clang_compile(LLPath, BinPath, COut, CErr, CStatus),
    ( CStatus == exit(0)
    ->  true
    ;   format(user_error, "~n[spaces clang]~n~w~n~w~n", [COut, CErr]),
        throw(awk_strnum_spaces_clang_failed(CStatus))
    ),
    run_bin_separate_streams(BinPath, exit(0), Bout, Berr),
    assertion(Bout == ""),
    assertion(Berr == "").

test(port_define_bodies_identical_to_hybrid_fixture) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2a/compare_awk_strnum_bodies.py'],
        [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    ->  assertion(sub_string(OutStr, _, _, _, "IDENTICAL"))
    ;   format(user_error, "~n[body compare]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(awk_strnum_body_mismatch(Status))
    ).

test(hybrid_reference_fragment_matches_port_behavior) :-
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2a/hybrid_awk_strnum_numeric.ll', HybridIR, []),
    Driver = '
@.a = private constant [3 x i8] c"10\\00"
@.b = private constant [3 x i8] c"9x\\00"
@.c = private constant [4 x i8] c"0xA\\00"
@.fmt = private constant [11 x i8] c"%d %d %.1f\\00"
define i32 @main() {
entry:
  %pa = getelementptr [3 x i8], [3 x i8]* @.a, i64 0, i64 0
  %pb = getelementptr [3 x i8], [3 x i8]* @.b, i64 0, i64 0
  %pc = getelementptr [4 x i8], [4 x i8]* @.c, i64 0, i64 0
  %ln = call i1 @wam_looks_numeric(i8* %pa)
  %lni = zext i1 %ln to i32
  %cmp = call i32 @wam_strnum_cmp(i8* %pa, i8 1, i8* %pb, i8 1)
  %v = call double @wam_awk_strtod(i8* %pc)
  %fmt = getelementptr [11 x i8], [11 x i8]* @.fmt, i64 0, i64 0
  %pr = call i32 (i8*, ...) @printf(i8* %fmt, i32 %lni, i32 %cmp, double %v)
  ret i32 0
}
',
    % Expected: "10" looks numeric; strnum vs "9x" is lexical ("10"<"9x" -> -1);
    % "0xA" rejected by numeric_start -> awk_strtod 0.0.
    Expected = "1 -1 0.0",
    atomic_list_concat([HybridIR, '\ndeclare i32 @printf(i8*, ...)\n'], HybridMod),
    run_standalone_ir_smoke('uw_awk_strnum_hybrid_beh', HybridMod, Driver,
                            exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    atom_string(Expected, ExpectedS),
    assertion(sub_string(OutH, 0, _, 0, ExpectedS)),
    llvm_awk_strnum_runtime_ir(PortIR),
    PortMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @printf(i8*, ...)
',
    atomic_list_concat([PortMod, '\n', PortIR], PortStandalone),
    run_standalone_ir_smoke('uw_awk_strnum_port_beh', PortStandalone, Driver,
                            exit(0), OutP, ErrP),
    assertion(ErrP == ""),
    assertion(sub_string(OutP, 0, _, 0, ExpectedS)).

test(null_safe_helpers_honor_documented_preconditions) :-
    % looks_numeric(null)=false; strnum_truth(null)=false.
    % numeric_start/strtod require non-null - not called with null here.
    Driver = '
define i32 @main() {
entry:
  %ln = call i1 @wam_looks_numeric(i8* null)
  %st = call i1 @wam_strnum_truth(i8* null)
  %a = or i1 %ln, %st
  %ok = icmp eq i1 %a, 0
  br i1 %ok, label %pass, label %fail
pass:
  ret i32 0
fail:
  ret i32 1
}
',
    run_strnum_smoke('uw_awk_strnum_null', Driver, exit(0), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

test(gawk_oracle_looks_numeric_and_strtod_aligned_cases) :-
    % Live gawk under LC_ALL=C with FS="\n" so the whole record is $1 and
    % padding (spaces/tabs) is preserved — matching raw C-string helpers.
    % typeof==strnum iff looks_numeric for the aligned cases below.
    Cases = [
        "123", " 123 ", "+12", "-0", "-0.0", "0.0", "1e2", "1E2",
        ".5", "+.5", "  +3.14  ", "", " ", "123x", "x123", "0x1A",
        "nan", "inf", "-", "00",
        "\t123", "123\t", "\t123\t", "\t12.5\t"
    ],
    maplist(assert_looks_and_strtod_vs_gawk, Cases).

test(gawk_oracle_strnum_truth_aligned_cases) :-
    % FS="\n" preserves raw bytes. Empty record is unassigned/false; bare
    % whitespace is a non-empty string (true) under both gawk and helpers.
    Cases = ["0", " 0 ", "0.0", "1", "x", "0x", "123x", "", "\t123\t"],
    maplist(assert_truth_vs_gawk, Cases).

test(pinned_cmp_matrix_kinds_caller_decided) :-
    % PINNED matrix (not a live gawk oracle). Kind tags are caller provenance
    % (0=number, 1=strnum, 2=string literal). The helpers do not infer
    % provenance; cells below pin helper behavior for those explicit tags.
    % Live gawk type/coercion/truth claims live in the gawk_oracle_* tests.
    %
    % strnum vs strnum: numeric iff BOTH look numeric.
    assert_cmp_call("10", 1, "9", 1, 1),
    assert_cmp_call("10", 1, "9x", 1, -1),
    assert_cmp_call("10", 1, "10", 1, 0),
    assert_cmp_call("abc", 1, "abd", 1, -1),
    assert_cmp_call("0", 1, "-0", 1, 0),
    % string literal kind 2 never numeric-typed -> lexical even if digits.
    assert_cmp_call("10", 2, "9", 2, -1),
    % number vs string literal: lexical (caller marked B as literal).
    assert_cmp_call("10", 0, "9", 2, -1),
    % number vs numeric strnum: numeric compare.
    assert_cmp_call("10", 0, "9", 1, 1),
    % number vs non-numeric strnum: lexical ("10" vs "9x").
    assert_cmp_call("10", 0, "9x", 1, -1).

test(cstring_escape_encodes_tab_as_llvm_hex_09) :-
    % LLVM c"..." \XX escapes are hexadecimal. A tab must be \09 (not octal).
    cstring_global("\t", Name, IR, Len),
    assertion(Len == 2),
    assertion(sub_string(IR, _, _, _, "\\09")),
    assertion(\+ sub_string(IR, _, _, _, "\\11")),
    % Leading/trailing tabs around a valid number encode as \09 and classify
    % as numeric (pinned here; live gawk coverage is in the oracle suite).
    cstring_global("\t123\t", _, IR2, Len2),
    assertion(Len2 == 6),
    assertion(sub_string(IR2, _, _, _, "\\09")),
    assert_looks_numeric("\t123", 1),
    assert_looks_numeric("123\t", 1),
    assert_looks_numeric("\t123\t", 1),
    assert_awk_strtod("\t123\t", "123.0").

test(inherited_divergence_signed_specials_not_widened) :-
    % gawk fields "+inf"/"-nan" are strnum; plawk numeric_start rejects them.
    % Document + pin plawk behavior; do not widen to match gawk specials.
    gawk_field_typeof("+inf", TypeInf),
    assertion(TypeInf == "strnum"),
    gawk_field_typeof("-nan", TypeNan),
    assertion(TypeNan == "strnum"),
    assert_looks_numeric("+inf", 0),
    assert_looks_numeric("-nan", 0),
    assert_awk_strtod("+inf", "0.0"),
    assert_awk_strtod("-nan", "0.0"),
    % unsigned "inf"/"nan" align with gawk (string / not looks-numeric).
    gawk_field_typeof("inf", TypeInf2),
    assertion(TypeInf2 == "string"),
    assert_looks_numeric("inf", 0),
    assert_looks_numeric("nan", 0).

test(empty_and_whitespace_and_signed_zero) :-
    assert_looks_numeric("", 0),
    assert_looks_numeric(" ", 0),
    assert_looks_numeric("\t", 0),
    assert_looks_numeric("-0", 1),
    assert_looks_numeric(" -0.0 ", 1),
    % Signed-zero bit pattern preserved by strtod (see inherited divergence).
    assert_awk_strtod("-0", "-0.0"),
    assert_awk_strtod_is_zero("-0"),
    assert_truth("0", 0),
    assert_truth(" 0.0 ", 0),
    assert_truth("", 0),
    assert_truth("x", 1).

:- end_tests(wam_llvm_awk_strnum_runtime).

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
    write_wam_llvm_project([user:awk_strnum_marker/0], Opts, LLPath),
    call(Goal).

run_strnum_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_strnum.ll', LLPath),
    strnum_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_strnum_marker/0], Opts, LLPath),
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
    ;   format(user_error, "~n[awk strnum clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_strnum_clang_failed(CStatus))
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

%% gawk_field_typeof(+FieldText, -TypeAtomString)
%  FS="\n" so $1 is the whole record (spaces/tabs preserved), matching the
%  raw C-string inputs passed to the helpers.
gawk_env(Env) :-
    getenv('PATH', Path),
    Env = ['LC_ALL'='C', 'PATH'=Path].

gawk_field_typeof(FieldText, Type) :-
    % Prolog "\\n" yields the two chars \ n for gawk's FS="\n".
    gawk_env(Env),
    process_create(path(gawk),
                   ['BEGIN{FS="\\n"}{print typeof($1)}'],
                   [stdin(pipe(In)), stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    format(In, '~s~n', [FieldText]),
    close(In),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    split_string(OutStr, "\n", "\n", [Type|_]).

gawk_field_plus0(FieldText, NumText) :-
    gawk_env(Env),
    process_create(path(gawk),
                   ['BEGIN{FS="\\n"}{printf "%.17g", ($1+0)}'],
                   [stdin(pipe(In)), stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    format(In, '~s~n', [FieldText]),
    close(In),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    NumText = OutStr.

gawk_field_truth(FieldText, Bit) :-
    gawk_env(Env),
    process_create(path(gawk),
                   ['BEGIN{FS="\\n"}{print ($1?1:0)}'],
                   [stdin(pipe(In)), stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    format(In, '~s~n', [FieldText]),
    close(In),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    split_string(OutStr, "\n", "\n", [BitS|_]),
    atom_number(BitS, Bit).

assert_looks_numeric(Text, ExpectBit) :-
    cstring_global(Text, GlobName, GlobIR, Len),
    format(string(Driver),
'~w
define i32 @main() {
entry:
  %p = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %b = call i1 @wam_looks_numeric(i8* %p)
  %z = zext i1 %b to i32
  ret i32 %z
}
', [GlobIR, Len, Len, GlobName]),
    atomic_list_concat(['uw_ln_', GlobName], Name),
    run_strnum_smoke(Name, Driver, exit(ExpectBit), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

assert_awk_strtod(Text, ExpectPrinted) :-
    cstring_global(Text, GlobName, GlobIR, Len),
    format(string(Driver),
'~w
@.fmt = private constant [5 x i8] c"%.1f\\00"
define i32 @main() {
entry:
  %p = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %v = call double @wam_awk_strtod(i8* %p)
  %fmt = getelementptr [5 x i8], [5 x i8]* @.fmt, i64 0, i64 0
  %pr = call i32 (i8*, ...) @printf(i8* %fmt, double %v)
  ret i32 0
}
', [GlobIR, Len, Len, GlobName]),
    atomic_list_concat(['uw_st_', GlobName], Name),
    run_strnum_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(ExpectPrinted, ExpectS),
    assertion(sub_string(Out, 0, _, 0, ExpectS)).

assert_truth(Text, ExpectBit) :-
    cstring_global(Text, GlobName, GlobIR, Len),
    format(string(Driver),
'~w
define i32 @main() {
entry:
  %p = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %b = call i1 @wam_strnum_truth(i8* %p)
  %z = zext i1 %b to i32
  ret i32 %z
}
', [GlobIR, Len, Len, GlobName]),
    atomic_list_concat(['uw_tr_', GlobName], Name),
    run_strnum_smoke(Name, Driver, exit(ExpectBit), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

assert_looks_and_strtod_vs_gawk(Text) :-
    gawk_field_typeof(Text, Type),
    ( Type == "strnum" -> ExpectLN = 1 ; ExpectLN = 0 ),
    assert_looks_numeric(Text, ExpectLN),
    (   signed_zero_text(Text)
    ->  % Inherited divergence: libc strtod preserves signed zero in the
        % bit pattern (printf "%.1f" -> "-0.0"); gawk ($1+0) normalizes to
        % +0 ("0.0"). Pin plawk/strtod behavior; do not widen.
        assert_awk_strtod_is_zero(Text)
    ;   % awk_strtod parses a leading number even when looks_numeric is false
        % ("123x" -> 123); align with gawk ($1+0) under LC_ALL=C.
        gawk_env(Env),
        process_create(path(gawk),
                       ['BEGIN{FS="\\n"}{printf "%.1f", ($1+0)}'],
                       [stdin(pipe(In)), stdout(pipe(Out)), stderr(pipe(Err)),
                        process(Pid), environment(Env)]),
        format(In, '~s~n', [Text]),
        close(In),
        read_string(Out, _, GOut),
        read_string(Err, _, GErr),
        close(Out),
        close(Err),
        process_wait(Pid, exit(0)),
        assertion(GErr == ""),
        assert_awk_strtod(Text, GOut)
    ).

signed_zero_text("-0").
signed_zero_text("-0.0").
signed_zero_text(" -0.0 ").
signed_zero_text("-0.00").

assert_awk_strtod_is_zero(Text) :-
    cstring_global(Text, GlobName, GlobIR, Len),
    format(string(Driver),
'~w
define i32 @main() {
entry:
  %p = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %v = call double @wam_awk_strtod(i8* %p)
  %z = fcmp oeq double %v, 0.0
  %ok = icmp eq i1 %z, 1
  br i1 %ok, label %pass, label %fail
pass:
  ret i32 0
fail:
  ret i32 1
}
', [GlobIR, Len, Len, GlobName]),
    atomic_list_concat(['uw_stz_', GlobName], Name),
    run_strnum_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

assert_truth_vs_gawk(Text) :-
    gawk_field_truth(Text, Bit),
    assert_truth(Text, Bit).

assert_cmp_call(A, AKind, B, BKind, Expect) :-
    % Distinct global suffixes so equal texts (e.g. "10" vs "10") do not
    % redefine the same @.sNNNN symbol in one module.
    cstring_global_named(A, a, GA, GIRA, LA),
    cstring_global_named(B, b, GB, GIRB, LB),
    format(string(Driver),
'~w
~w
define i32 @main() {
entry:
  %pa = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %pb = getelementptr [~d x i8], [~d x i8]* @.~w, i64 0, i64 0
  %c = call i32 @wam_strnum_cmp(i8* %pa, i8 ~d, i8* %pb, i8 ~d)
  ret i32 %c
}
', [GIRA, GIRB, LA, LA, GA, LB, LB, GB, AKind, BKind]),
    % exit status is unsigned 8-bit; map -1 -> 255.
    ( Expect =:= -1 -> Status = exit(255)
    ; Expect =:= 0  -> Status = exit(0)
    ; Expect =:= 1  -> Status = exit(1)
    ; throw(bad_expect(Expect))
    ),
    atomic_list_concat(['uw_cmp_', GA, '_', GB], Name),
    run_strnum_smoke(Name, Driver, Status, Out, Err),
    assertion(Out == ""),
    assertion(Err == "").

%% cstring_global(+Text, -Name, -IR, -LenWithNul)
%  ASCII-only test fixture helper. Non-ASCII codes are rejected (this suite
%  does not exercise UTF-8 lengths/encodings). LLVM c"..." escapes use
%  two-digit hexadecimal \\XX (not octal).
cstring_global(Text, Name, IR, Len) :-
    cstring_global_named(Text, '', Name, IR, Len).

cstring_global_named(Text, Suffix, Name, IR, Len) :-
    atom_codes(Text, Codes),
    maplist(ascii_byte, Codes),
    length(Codes, N),
    Len is N + 1,
    maplist(code_hex2, Codes, HexParts),
    (   Suffix == ''
    ->  atomic_list_concat(['s'|HexParts], Name)
    ;   atomic_list_concat(['s', Suffix|HexParts], Name)
    ),
    maplist(code_esc, Codes, EscParts),
    atomic_list_concat(EscParts, Body),
    format(string(IR),
'@.~w = private constant [~d x i8] c"~w\\00"
', [Name, Len, Body]).

ascii_byte(C) :-
    integer(C),
    C >= 0,
    C =< 127.

code_hex2(C, H) :- format(atom(H), '~|~`0t~16r~2+', [C]).
code_esc(C, E) :-
    (   C >= 32, C =< 126, \+ memberchk(C, [0'\\, 0'"])
    ->  char_code(Ch, C), atom_string(Ch, E)
    ;   % LLVM string escapes are hex: \09 is TAB, \0A is LF, etc.
        format(string(E), '\\~|~`0t~16r~2+', [C])
    ).

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused Stage A2d (Option 2) compatibility tests for @wam_strnum_cmp_int.
%
% Emission is OPT-IN via emit_awk_strnum_cmp_int_runtime(true), which IMPLIES
% Stage A2c (and thus A2a+A2b) so the module never emits unresolved
% @wam_strnum_cmp_double / @wam_looks_numeric / @wam_awk_num_text. The body is
% a thin sitofp + call @wam_strnum_cmp_double -- one lexical formatter (A2b via
% A2c). Native drivers and gawk oracles run under LC_ALL=C.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(option)).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3,
      llvm_awk_strnum_cmp_int_runtime_ir/1,
      llvm_awk_strnum_cmp_runtime_ir/1,
      llvm_awk_numfmt_runtime_ir/1,
      llvm_awk_strnum_runtime_ir/1,
      llvm_awk_fatal_runtime_ir/1,
      wam_llvm_last_compile_counts/2,
      clear_llvm_foreign_kernel_specs/0
    ]).

:- dynamic user:awk_strnum_cmp_int_marker/0.
user:awk_strnum_cmp_int_marker.

% Native Integer =:= path used by John's exact-i64 regression (not the AWK
% adapter). Lives in user: so write_wam_llvm_project can compile it.
:- dynamic user:a2d_i64_eq/2.
user:a2d_i64_eq(X, Y) :- X =:= Y.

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

cmpi_opts(Extra, Opts) :-
    merge_options(Extra,
                  [ module_name('awk_strnum_cmp_int'),
                    emit_awk_strnum_cmp_int_runtime(true)
                  ],
                  Opts).

:- begin_tests(wam_llvm_awk_strnum_cmp_int_runtime, [condition(tools_available)]).

test(fragment_defines_thin_wrapper_and_documents_prereqs) :-
    llvm_awk_strnum_cmp_int_runtime_ir(IR),
    assertion(sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_int')),
    assertion(sub_atom(IR, _, _, _, 'emit_awk_strnum_cmp_int_runtime(true)')),
    assertion(sub_atom(IR, _, _, _, 'Deliberate deviation from hybrid')),
    assertion(sub_atom(IR, _, _, _, 'Pointer / buffer preconditions')),
    % Exact body pin (comments/labels stripped): only the three Option-2 ops.
    wrapper_body_instructions(IR, Instrs),
    assertion(Instrs == [
        'sitofp i64 %bval to double',
        'call i32 @wam_strnum_cmp_double(i8* %as, i8 %akind, double %ci.bv)',
        'ret i32 %ci.r'
    ]),
    assertion(\+ sub_atom(IR, _, _, _, '@.wam_strnum_int_fmt')),
    assertion(\+ sub_atom(IR, _, _, _, 'alloca [32 x i8]')),
    assertion(\+ sub_atom(IR, _, _, _, 'call i32 (i8*, i64, i8*, ...) @snprintf')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare double @strtod')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare i32 @strcmp')),
    assertion(\+ sub_atom(IR, _, _, _, '\ndeclare i32 @snprintf')),
    assertion(\+ sub_atom(IR, _, _, _, 'define i32 @wam_strnum_cmp_slices')).

test(default_project_emit_omits_helpers) :-
    with_tmp_ll('uw_awk_scmpi_default_omit', LLPath, [],
        (   read_file_to_string(LLPath, Text, []),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_int")),
            assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_double")),
            assertion(\+ sub_string(Text, _, _, _, "define i8* @wam_awk_num_text")),
            assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric"))
        )).

test(default_and_explicit_false_emit_equivalent_output) :-
    with_tmp_ll('uw_awk_scmpi_eq_default', LLDef,
        [module_name('awk_scmpi_eq')],
        read_file_to_string(LLDef, DefText, [])),
    with_tmp_ll('uw_awk_scmpi_eq_false', LLFalse,
        [module_name('awk_scmpi_eq'), emit_awk_strnum_cmp_int_runtime(false)],
        read_file_to_string(LLFalse, FalseText, [])),
    assertion(DefText == FalseText).

test(opt_in_implies_a2c_a2a_a2b_no_unresolved_and_no_dupes) :-
    with_tmp_ll('uw_awk_scmpi_a2d_alone', LLPath,
        [emit_awk_strnum_cmp_int_runtime(true)],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_int", CI),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            count_substr(Text, "define i8* @wam_awk_num_fmt", NF),
            count_substr(Text, "declare double @strtod(i8*, i8**)", ST),
            count_substr(Text, "declare i32 @strcmp(i8*, i8*)", SC),
            count_substr(Text, "declare i32 @snprintf(i8*, i64, i8*, ...)", SN),
            assertion(CI == 1),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(NT == 1),
            assertion(NF == 1),
            assertion(ST == 1),
            assertion(SC == 1),
            assertion(SN == 1)
        )).

test(a2d_with_explicit_false_prereqs_still_includes_and_runs) :-
    Opts = [ module_name('awk_scmpi_explicit_false_prereqs'),
             emit_awk_strnum_cmp_int_runtime(true),
             emit_awk_strnum_cmp_runtime(false),
             emit_awk_strnum_runtime(false),
             emit_awk_numfmt_runtime(false)
           ],
    with_tmp_ll('uw_awk_scmpi_explicit_false_prereqs', LLPath, Opts,
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_int", CI),
            count_substr(Text, "define i32 @wam_strnum_cmp_double", CD),
            count_substr(Text, "define i1 @wam_looks_numeric", LN),
            count_substr(Text, "define i8* @wam_awk_num_text", NT),
            assertion(CI == 1),
            assertion(CD == 1),
            assertion(LN == 1),
            assertion(NT == 1)
        )),
    Driver = '
@.sc_s = private constant [2 x i8] c"1\\00"
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_int(i8* %p, i8 0, i64 1)
  ret i32 %r
}
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmpi_explicit_false_run', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmpi.ll', LLPath2),
    write_wam_llvm_project([user:awk_strnum_cmp_int_marker/0], Opts, LLPath2),
    setup_call_cleanup(
        open(LLPath2, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    clang_link_and_run(LLPath2, Dir, exit(0), OutStr, ErrStr),
    assertion(ErrStr == ""),
    assertion(OutStr == "").

test(a1_a2a_a2b_a2c_a2d_together_no_duplicate_decls_or_defines) :-
    with_tmp_ll('uw_awk_scmpi_all', LLPath,
        [ emit_awk_fatal_runtime(true),
          emit_awk_strnum_runtime(true),
          emit_awk_numfmt_runtime(true),
          emit_awk_strnum_cmp_runtime(true),
          emit_awk_strnum_cmp_int_runtime(true)
        ],
        (   read_file_to_string(LLPath, Text, []),
            count_substr(Text, "define i32 @wam_strnum_cmp_int", CI),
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
            assertion(CI == 1),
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

test(default_emit_fails_to_link_with_undefined_cmp_int) :-
    Driver = '
define i32 @main() {
entry:
  %p = getelementptr [2 x i8], [2 x i8]* @.sc_s, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_int(i8* %p, i8 2, i64 1)
  ret i32 %r
}
@.sc_s = private constant [2 x i8] c"x\\00"
',
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmpi_default_link', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmpi.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_cmp_int_marker/0],
        [module_name('awk_scmpi_default')],
        LLPath),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'awk_scmpi_bin', BinPath),
    clang_compile(LLPath, BinPath, ClangOut, ClangErr, Status),
    assertion(Status \== exit(0)),
    atomic_list_concat([ClangOut, ClangErr], Combined),
    assertion(sub_string(Combined, _, _, _, "wam_strnum_cmp_int")),
    assertion(( sub_string(Combined, _, _, _, "undefined")
              ; sub_string(Combined, _, _, _, "Undefined")
              ; sub_string(Combined, _, _, _, "not found")
              )).

test(llvm_as_and_opt_accept_opt_in_module) :-
    with_tmp_ll('uw_awk_scmpi_llvm_tools', LLPath,
        [emit_awk_strnum_cmp_int_runtime(true)],
        (   llvm_tool('llvm-as', LlvmAs),
            llvm_tool('opt', Opt),
            tmp_root(Root),
            directory_file_path(Root, 'uw_awk_scmpi_llvm_tools', Dir),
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

test(former_hybrid_lexical_disagreements_now_match_gawk) :-
    % The six Phase-1 kind-2 disagreements + kind-1 nonnumeric discriminator
    % must now equal live gawk (Option 2: rounded-double lexical text).
    Pow53 is 1 << 53,
    Pow53p1 is Pow53 + 1,
    Pow53m1 is Pow53 - 1,
    NegPow53p1 is -Pow53p1,
    IMax is (1 << 63) - 1,
    IMaxM1 is IMax - 1,
    Two63 is 1 << 63,
    NegTwo63 is -Two63,
    assert_cmp_int_gawk("9007199254740993", 2, Pow53p1),
    assert_cmp_int_gawk("9007199254740992", 2, Pow53p1),
    assert_cmp_int_gawk("-9007199254740993", 2, NegPow53p1),
    assert_cmp_int_gawk("9223372036854775807", 2, IMax),
    assert_cmp_int_gawk("9223372036854775807", 2, IMaxM1),
    assert_cmp_int_gawk("9223372036854775808", 2, IMax),
    assert_cmp_int_gawk("9007199254740992x", 1, Pow53p1),
    % Ordinary nonnumeric field control
    assert_cmp_int_gawk("abc", 1, 5),
    assert_cmp_int_gawk("9x", 1, 9),
    % Boundaries (numeric + lexical)
    assert_cmp_int_gawk("9007199254740992", 0, Pow53),
    assert_cmp_int_gawk("9007199254740991", 0, Pow53m1),
    assert_cmp_int_gawk("9007199254740993", 0, Pow53p1),
    assert_cmp_int_gawk("9007199254740993", 1, Pow53p1),
    assert_cmp_int_gawk("9223372036854775807", 0, IMax),
    assert_cmp_int_gawk("9223372036854775806", 0, IMaxM1),
    assert_cmp_int_gawk("-9223372036854775808", 0, NegTwo63),
    assert_cmp_int_gawk("9223372036854775808", 0, IMax),
    assert_cmp_int_gawk("-9223372036854775808", 2, NegTwo63).

test(numeric_branch_caller_kinds_and_small_controls) :-
    assert_cmp_int("5", 0, 5, 0),
    assert_cmp_int("5", 0, 6, -1),
    assert_cmp_int("6", 0, 5, 1),
    assert_cmp_int("5", 1, 5, 0),
    assert_cmp_int("10", 0, 9, 1),
    assert_cmp_int("10", 1, 9, 1),
    assert_cmp_int("10", 2, 9, -1),   % lexical "10" vs "9"
    assert_cmp_int("abc", 2, 5, 1),
    % Precision loss on numeric branch (aligned with gawk / sitofp)
    Pow53 is 1 << 53,
    Pow53p1 is Pow53 + 1,
    Pow53p2 is Pow53 + 2,
    assert_cmp_int("9007199254740993", 0, Pow53p1, 0),
    assert_cmp_int("9007199254740992", 0, Pow53p1, 0),
    assert_cmp_int("9007199254740994", 0, Pow53p1, 1),
    assert_cmp_int("9007199254740993", 0, Pow53p2, -1),
    assert_cmp_int("9007199254740993", 1, Pow53p1, 0).

test(native_i64_keeps_pow53_neighbors_distinct_default_and_a2d) :-
    % John's exact-integer condition: 2^53 and 2^53+1 remain DISTINCT on the
    % generated native Integer =:= path (icmp i64), both with default emit and
    % with A2d enabled (identical results). The AWK adapter @wam_strnum_cmp_int
    % meanwhile equates them numerically via sitofp -- that collapse is confined
    % to the AWK-compatible compare path.
    Pow53 is 1 << 53,
    Pow53p1 is Pow53 + 1,
    native_i64_eq_exit(Pow53, Pow53p1, [], ExitDefNe),
    assertion(ExitDefNe == 255),   % miss: not equal
    native_i64_eq_exit(Pow53, Pow53p1,
                       [emit_awk_strnum_cmp_int_runtime(true),
                        foreign_lowering(true)],
                       ExitA2dNe),
    assertion(ExitA2dNe == 255),
    assertion(ExitDefNe == ExitA2dNe),
    native_i64_eq_exit(Pow53, Pow53, [], ExitDefEq),
    assertion(ExitDefEq == 0),
    native_i64_eq_exit(Pow53, Pow53,
                       [emit_awk_strnum_cmp_int_runtime(true),
                        foreign_lowering(true)],
                       ExitA2dEq),
    assertion(ExitA2dEq == 0),
    assertion(ExitDefEq == ExitA2dEq),
    % AWK adapter (numeric kind) collapses the pair under double semantics.
    assert_cmp_int("9007199254740992", 0, Pow53p1, 0),
    assert_cmp_int("9007199254740993", 0, Pow53, 0).

test(hybrid_exact_lld_disagrees_port_matches_gawk_on_discriminator) :-
    % Receipt: hybrid %lld path vs port on the kind-1 nonnumeric discriminator.
    Left = "9007199254740992x",
    BVal is (1 << 53) + 1,
    gawk_field_cmp_int(Left, BVal, GawkSign),
    assertion(GawkSign == 1),
    assert_cmp_int(Left, 1, BVal, 1),   % port
    % Hybrid standalone
    llvm_awk_strnum_runtime_ir(A2a),
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll',
        HybridDef, []),
    HybridMod = '
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @snprintf(i8*, i64, i8*, ...)
declare i32 @printf(i8*, ...)
declare i32 @isdigit(i32)
',
    cstring_global(Left, 'sc_as', AsIR, AsLen),
    format(string(Driver),
'~w
@.sc_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %pa = getelementptr [~d x i8], [~d x i8]* @.sc_as, i64 0, i64 0
  %fmt = getelementptr [3 x i8], [3 x i8]* @.sc_fmt, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_int(i8* %pa, i8 1, i64 ~d)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r)
  ret i32 0
}
', [AsIR, AsLen, AsLen, BVal]),
    atomic_list_concat([HybridMod, '\n', A2a, '\n', HybridDef], HybridStandalone),
    run_standalone_ir_smoke('uw_awk_scmpi_hybrid_disc', HybridStandalone,
                            Driver, exit(0), OutH, ErrH),
    assertion(ErrH == ""),
    assertion(OutH == "-1").

:- end_tests(wam_llvm_awk_strnum_cmp_int_runtime).

% ---- helpers ---------------------------------------------------------------

%% wrapper_body_instructions(+IR, -InstrAtoms)
%  Extract @wam_strnum_cmp_int define body, drop comments and labels, keep
%  instruction lines with SSA names stripped of leading "%name = ".
wrapper_body_instructions(IR, Instrs) :-
    sub_atom(IR, Start, _, _, 'define i32 @wam_strnum_cmp_int'),
    !,
    sub_atom(IR, Start, _, 0, FromDef),
    sub_atom(FromDef, _, _, AfterBrace, '{'),
    sub_atom(FromDef, _, AfterBrace, 0, AfterOpen),
    sub_atom(AfterOpen, EndBody, _, _, '\n}'),
    !,
    sub_atom(AfterOpen, 0, EndBody, _, Body),
    atomic_list_concat(Lines0, '\n', Body),
    findall(Instr,
            (   member(Line0, Lines0),
                normalize_space(atom(Line), Line0),
                Line \== '',
                \+ sub_atom(Line, 0, 1, _, ';'),
                \+ ( sub_atom(Line, _, 1, 0, ':'),
                     \+ sub_atom(Line, _, _, _, ' ') ),
                (   sub_atom(Line, EqPos, _, _, ' = ')
                ->  AfterEq is EqPos + 3,
                    sub_atom(Line, AfterEq, _, 0, Instr0),
                    normalize_space(atom(Instr), Instr0)
                ;   Instr = Line
                )
            ),
            Instrs).

%% native_i64_eq_exit(+LeftI64, +RightI64, +ExtraOpts, -ExitCode)
%  Compile user:a2d_i64_eq/2 (X =:= Y) via write_wam_llvm_project, seed both
%  args as Integer %Value payloads, run_loop, exit 0 on hit / 255 on miss.
native_i64_eq_exit(Left, Right, ExtraOpts, ExitCode) :-
    clear_llvm_foreign_kernel_specs,
    tmp_root(Root),
    format(atom(Name0), 'uw_awk_scmpi_i64_~w_~w', [Left, Right]),
    sanitize_name(Name0, Name),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'i64_eq.ll', LLPath),
    merge_options(ExtraOpts,
                  [ module_name(Name),
                    foreign_lowering(true),
                    target_datalayout('')
                  ],
                  Opts),
    write_wam_llvm_project([user:a2d_i64_eq/2], Opts, LLPath),
    wam_llvm_last_compile_counts(IC, LC),
    format(string(Driver),
'define i32 @main() {
entry:
  %a1_0 = insertvalue %Value undef, i32 1, 0
  %a1 = insertvalue %Value %a1_0, i64 ~d, 1
  %a2_0 = insertvalue %Value undef, i32 1, 0
  %a2 = insertvalue %Value %a2_0, i64 ~d, 1
  %vm = call %WamState* @wam_state_new(
      %Instruction* getelementptr ([~d x %Instruction], [~d x %Instruction]* @module_code, i32 0, i32 0),
      i32 ~d,
      i32* getelementptr ([~d x i32], [~d x i32]* @module_labels, i32 0, i32 0),
      i32 ~d)
  call void @wam_set_reg(%WamState* %vm, i32 0, %Value %a1)
  call void @wam_set_reg(%WamState* %vm, i32 1, %Value %a2)
  %ok = call i1 @run_loop(%WamState* %vm)
  br i1 %ok, label %hit, label %miss
hit:
  ret i32 0
miss:
  ret i32 255
}
', [Left, Right, IC, IC, IC, LC, LC, LC]),
    setup_call_cleanup(
        open(LLPath, append, Out, [encoding(utf8)]),
        ( nl(Out), write(Out, Driver) ),
        close(Out)),
    directory_file_path(Dir, 'i64_eq.o', OPath),
    directory_file_path(Dir, 'i64_eq.bin', BinPath),
    llvm_tool('llc', Llc),
    process_create(Llc,
                   ['-filetype=obj', '-relocation-model=pic', LLPath, '-o', OPath],
                   [stdout(pipe(O1)), stderr(pipe(E1)), process(P1)]),
    read_string(O1, _, _), read_string(E1, _, E1s),
    close(O1), close(E1), process_wait(P1, S1),
    ( S1 == exit(0)
    ->  true
    ;   format(user_error, '~n[a2d i64 llc]~n~w~n', [E1s]),
        throw(a2d_i64_llc_failed(S1))
    ),
    process_create(path(clang), [OPath, '-o', BinPath, '-lm'],
                   [stdout(pipe(O2)), stderr(pipe(E2)), process(P2)]),
    read_string(O2, _, _), read_string(E2, _, E2s),
    close(O2), close(E2), process_wait(P2, S2),
    ( S2 == exit(0)
    ->  true
    ;   format(user_error, '~n[a2d i64 clang]~n~w~n', [E2s]),
        throw(a2d_i64_clang_failed(S2))
    ),
    native_c_locale_env(Env),
    process_create(BinPath, [],
                   [stdout(null), stderr(null), process(BP), environment(Env)]),
    process_wait(BP, exit(ExitCode0)),
    ExitCode = ExitCode0,
    clear_llvm_foreign_kernel_specs,
    garbage_collect.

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
    write_wam_llvm_project([user:awk_strnum_cmp_int_marker/0], Opts, LLPath),
    call(Goal).

run_scmpi_smoke(Name, DriverIR, ExpectedStatus, OutStr, ErrStr) :-
    tmp_root(Root),
    directory_file_path(Root, Name, Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'awk_scmpi.ll', LLPath),
    cmpi_opts([module_name(Name)], Opts),
    write_wam_llvm_project([user:awk_strnum_cmp_int_marker/0], Opts, LLPath),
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
    ;   format(user_error, "~n[awk scmpi clang]~n~w~n~w~n", [ClangOut, ClangErr]),
        throw(awk_scmpi_clang_failed(CStatus))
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

assert_cmp_int(AsText, AKind, BVal, Expected) :-
    cstring_global(AsText, 'sc_as', AsIR, AsLen),
    format(string(Driver),
'~w
@.sc_fmt = private constant [3 x i8] c"%d\\00"
define i32 @main() {
entry:
  %pa = getelementptr [~d x i8], [~d x i8]* @.sc_as, i64 0, i64 0
  %fmt = getelementptr [3 x i8], [3 x i8]* @.sc_fmt, i64 0, i64 0
  %r = call i32 @wam_strnum_cmp_int(i8* %pa, i8 ~d, i64 ~d)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r)
  ret i32 0
}
', [AsIR, AsLen, AsLen, AKind, BVal]),
    atomic_list_concat(['uw_awk_scmpi_cell_', AsText, '_', AKind, '_', BVal], Name0),
    sanitize_name(Name0, Name),
    run_scmpi_smoke(Name, Driver, exit(0), Out, Err),
    assertion(Err == ""),
    atom_string(Expected, ExpS),
    assertion(Out == ExpS).

assert_cmp_int_gawk(AsText, AKind, BVal) :-
    (   AKind == 2
    ->  gawk_str_cmp_int(AsText, BVal, G)
    ;   AKind == 1
    ->  gawk_field_cmp_int(AsText, BVal, G)
    ;   gawk_num_cmp_int(AsText, BVal, G)
    ),
    assert_cmp_int(AsText, AKind, BVal, G).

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

gawk_num_cmp_int(Left, BVal, Sign) :-
    number_string(BVal, BDec),
    format(string(Prog),
           'BEGIN{ln=("~w")+0;rn=("~w")+0;if(ln<rn)print -1;else if(ln>rn)print 1;else print 0}',
           [Left, BDec]),
    gawk_run([Prog], Out),
    atom_number(Out, Sign).

gawk_str_cmp_int(Left, BVal, Sign) :-
    number_string(BVal, BDec),
    format(string(Prog),
           'BEGIN{ls="~w";rn=("~w")+0;if(ls<rn)print -1;else if(ls>rn)print 1;else print 0}',
           [Left, BDec]),
    gawk_run([Prog], Out),
    atom_number(Out, Sign).

gawk_field_cmp_int(Left, BVal, Sign) :-
    number_string(BVal, BDec),
    format(string(Prog),
           '{rn=("~w")+0;if($1<rn)print -1;else if($1>rn)print 1;else print 0}',
           [BDec]),
    gawk_env(Env),
    process_create(path(gawk), [Prog],
                   [stdin(pipe(In)), stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid), environment(Env)]),
    format(In, '~w~n', [Left]),
    close(In),
    read_string(Out, _, OutStr0),
    read_string(Err, _, ErrStr),
    close(Out),
    close(Err),
    process_wait(Pid, Status),
    assertion(Status == exit(0)),
    assertion(ErrStr == ""),
    split_string(OutStr0, "\n", "\n", [OutStr|_]),
    atom_number(OutStr, Sign).

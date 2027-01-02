:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Stage A2d Phase-1 characterization (hybrid body vs gawk). Remains valid
% after the Option-2 port: it drives the *hybrid extract*, not the product
% fragment. Default-emission isolation checks that opt-in symbols stay out of
% default LLVM output (suite stays runnable with the port present).

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3
    ]).

:- dynamic user:awk_strnum_cmp_int_invest_marker/0.
user:awk_strnum_cmp_int_invest_marker.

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

:- begin_tests(wam_llvm_awk_strnum_cmp_int_investigation, [condition(tools_available)]).

test(hybrid_extract_present_and_documents_sitofp_and_32_buf) :-
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll',
        Text, []),
    assertion(sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_int")),
    assertion(sub_string(Text, _, _, _, "sitofp i64 %bval to double")),
    assertion(sub_string(Text, _, _, _, "alloca [32 x i8]")),
    assertion(sub_string(Text, _, _, _, "%lld")),
    assertion(sub_string(Text, _, _, _, "@.wam_strnum_int_fmt")).

test(default_emission_isolation_omits_a2d_symbols) :-
    % Remains valid after the product fragment exists: default emit must stay
    % byte-free of A2d/A2c/A2b/A2a opt-in symbols.
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmpi_invest_default', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'module.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_cmp_int_invest_marker/0],
        [module_name('awk_scmpi_invest_default')],
        LLPath),
    read_file_to_string(LLPath, Text, []),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_int")),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_double")),
    assertion(\+ sub_string(Text, _, _, _, "define i8* @wam_awk_num_text")),
    assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")),
    assertion(\+ sub_string(Text, _, _, _, "@.wam_strnum_int_fmt")).

test(pinned_gawk_vs_hybrid_characterization) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py'],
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
    ->  assertion(sub_string(OutStr, _, _, _, "CHARACTERIZATION_OK")),
        assertion(sub_string(OutStr, _, _, _, "EVIDENCE_SCOPE=helper_level_only")),
        assertion(sub_string(OutStr, _, _, _, "DISTINCT_FROM=wam_atom_field_strnum_cmp_int")),
        assertion(sub_string(OutStr, _, _, _, "RHS_ALIGN_OK lit")),
        assertion(sub_string(OutStr, _, _, _, "RHS_ALIGN_OK arith")),
        assertion(sub_string(OutStr, _, _, _, "RHS_ALIGN_OK plus0")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK pos_2p53p1_eq_lex")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK imax_eq_lex")),
        assertion(sub_string(OutStr, _, _, _,
                             "DISAGREE_OK pos_2p53_x_vs_2p53p1_strnum_nonnum")),
        assertion(sub_string(OutStr, _, _, _, "PINNED_DISAGREE_COUNT=7")),
        assertion(sub_string(OutStr, _, _, _, "AGREE_OK"))
    ;   format(user_error, "~n[a2d characterization]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(a2d_characterization_failed(Status))
    ).

test(design_notes_record_option2_and_helper_scope) :-
    read_file_to_string('docs/design/PLAWK_STAGE_A2D_INVESTIGATION.md', Inv, []),
    assertion(sub_string(Inv, _, _, _, "Helper-level")),
    assertion(sub_string(Inv, _, _, _, "wam_atom_field_strnum_cmp_int")),
    assertion(sub_string(Inv, _, _, _, "numeric branch")),
    assertion(sub_string(Inv, _, _, _, "Option 2")),
    read_file_to_string('docs/design/PLAWK_STAGE_A2D_RUNTIME_PORT.md', Port, []),
    assertion(sub_string(Port, _, _, _, "sitofp")),
    assertion(sub_string(Port, _, _, _, "@wam_strnum_cmp_double")),
    assertion(sub_string(Port, _, _, _, "Deliberate deviation")),
    assertion(sub_string(Port, _, _, _, "emit_awk_strnum_cmp_int_runtime(true)")).

:- end_tests(wam_llvm_awk_strnum_cmp_int_investigation).

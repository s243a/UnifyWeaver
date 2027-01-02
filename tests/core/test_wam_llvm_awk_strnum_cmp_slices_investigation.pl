:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Stage A2e Phase-1 characterization (hybrid @wam_strnum_cmp_slices vs gawk).
% Dot Round-1 revise + owner Option 2 port. Local receipt only -- NOT in hosted
% CI (the port suite is CI). After the port, default emission must still omit
% the helpers (isolation), and the hybrid oracle must remain runnable.

:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../helpers/smoke_paths', [tmp_root/1, clean_dir/1]).
:- use_module('../../src/unifyweaver/targets/wam_llvm_target',
    [ write_wam_llvm_project/3
    ]).

:- dynamic user:awk_strnum_cmp_slices_invest_marker/0.
user:awk_strnum_cmp_slices_invest_marker.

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

:- begin_tests(wam_llvm_awk_strnum_cmp_slices_investigation, [condition(tools_available)]).

test(hybrid_extract_present_and_documents_scratch_and_kind1) :-
    read_file_to_string(
        'tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll',
        Text, []),
    assertion(sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_slices")),
    assertion(sub_string(Text, _, _, _, "@wam_strnum_slice_buf")),
    assertion(sub_string(Text, _, _, _, "@wam_strnum_slice_cap")),
    assertion(sub_string(Text, _, _, _, "call i8* @realloc")),
    assertion(sub_string(Text, _, _, _,
                         "call i32 @wam_strnum_cmp(i8* %ss.buf, i8 1, i8* %ss.b_dst, i8 1)")),
    assertion(sub_string(Text, _, _, _, "ret i32 2")).

test(default_emission_isolation_omits_slice_cmp_symbols) :-
    % Remains valid after the port: option absent must not emit A2e/A2a helpers.
    tmp_root(Root),
    directory_file_path(Root, 'uw_awk_scmps_invest_default', Dir),
    clean_dir(Dir),
    make_directory_path(Dir),
    directory_file_path(Dir, 'module.ll', LLPath),
    write_wam_llvm_project(
        [user:awk_strnum_cmp_slices_invest_marker/0],
        [module_name('awk_scmps_invest_default')],
        LLPath),
    read_file_to_string(LLPath, Text, []),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_slices")),
    assertion(\+ sub_string(Text, _, _, _, "@wam_strnum_slice_buf")),
    assertion(\+ sub_string(Text, _, _, _, "@wam_strnum_slice_cap")),
    assertion(\+ sub_string(Text, _, _, _, "@wam_strnum_slice_alloc_fail")),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_int")),
    assertion(\+ sub_string(Text, _, _, _, "define i32 @wam_strnum_cmp_double")),
    assertion(\+ sub_string(Text, _, _, _, "define i1 @wam_looks_numeric")).

test(pinned_gawk_vs_hybrid_characterization_readonly) :-
    process_create(
        path(python3),
        ['tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py'],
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
        assertion(sub_string(OutStr, _, _, _, "RECEIPT_OK")),
        assertion(sub_string(OutStr, _, _, _, "EVIDENCE_SCOPE=helper_level_only")),
        assertion(sub_string(OutStr, _, _, _,
                             "GAWK_PROVENANCE=field_vs_field_stdin_FS_colon")),
        assertion(sub_string(OutStr, _, _, _, "TYPEOF_OK")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK pinf_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK pnan_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK nnan_vs_1")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK ninf_vs_nm5")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK embed_nul_12x003_vs_12")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK embed_nul_12_vs_12x003")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK embed_nul_trailing_12x00_vs_12")),
        assertion(sub_string(OutStr, _, _, _, "PINNED_DISAGREE_COUNT=8")),
        assertion(sub_string(OutStr, _, _, _, "AGREE_COUNT=43")),
        assertion(sub_string(OutStr, _, _, _, "API_FAIL_OK_COUNT=6")),
        assertion(sub_string(OutStr, _, _, _, "API_FAIL_OK api_size_overflow")),
        assertion(sub_string(OutStr, _, _, _, "API_FAIL_OK api_alloc_fail")),
        assertion(sub_string(OutStr, _, _, _, "HYBRID_RL_OK"))
    ;   format(user_error, "~n[a2e characterization]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(a2e_characterization_failed(Status))
    ).

test(design_notes_record_option2_port_and_deferred_scalar_caller) :-
    read_file_to_string('docs/design/PLAWK_STAGE_A2E_INVESTIGATION.md', Inv, []),
    assertion(sub_string(Inv, _, _, _, "Option 2")),
    assertion(sub_string(Inv, _, _, _, "Dot Round 1")),
    assertion(sub_string(Inv, _, _, _, "wam_strnum_cmp_slices")),
    assertion(sub_string(Inv, _, _, _, "PINNED_DISAGREE_COUNT=8")),
    assertion(sub_string(Inv, _, _, _, "unordered")),
    assertion(sub_string(Inv, _, _, _, "field_scalar_str_resolved")),
    assertion(sub_string(Inv, _, _, _, "scalar_string")),
    assertion(sub_string(Inv, _, _, _, "not reentrant")),
    assertion(sub_string(Inv, _, _, _, "one-past")),
    assertion(sub_string(Inv, _, _, _, "separate project")),
    assertion(sub_string(Inv, _, _, _, "default emission")),
    read_file_to_string('docs/design/PLAWK_STAGE_A2E_RUNTIME_PORT.md', Port, []),
    assertion(sub_string(Port, _, _, _, "Refusal policy")),
    assertion(sub_string(Port, _, _, _, "No emitter callers")),
    assertion(sub_string(Port, _, _, _, "WAM_STRNUM_SLICE_SCRATCH_CAP")),
    read_file_to_string('tests/fixtures/plawk_stage_a2e/phase1_signed_specials.md', Sp, []),
    assertion(sub_string(Sp, _, _, _, "unordered")),
    assertion(sub_string(Sp, _, _, _, "`-inf`")),
    assertion(sub_string(Sp, _, _, _, "vs `-5`")).

:- end_tests(wam_llvm_awk_strnum_cmp_slices_investigation).

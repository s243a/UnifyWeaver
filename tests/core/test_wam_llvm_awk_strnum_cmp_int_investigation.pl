:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Stage A2d Phase-1 characterization only — NO runtime port.
% Re-runs tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py
% under LC_ALL=C and asserts the pinned gawk-vs-hybrid disagreement set.

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).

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
    assertion(sub_string(Text, _, _, _, "@.wam_strnum_int_fmt")),
    % Investigation PR must not ship a product runtime fragment yet.
    assertion(\+ exists_file(
        'templates/targets/llvm_wam/runtime/awk_strnum_cmp_int.ll.mustache')).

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
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK pos_2p53p1_eq_lex")),
        assertion(sub_string(OutStr, _, _, _, "DISAGREE_OK imax_eq_lex")),
        assertion(sub_string(OutStr, _, _, _, "PINNED_DISAGREE_COUNT=6")),
        assertion(sub_string(OutStr, _, _, _, "AGREE_OK"))
    ;   format(user_error, "~n[a2d characterization]~n~w~n~w~n", [OutStr, ErrStr]),
        throw(a2d_characterization_failed(Status))
    ).

test(design_note_records_decision_branch) :-
    read_file_to_string('docs/design/PLAWK_STAGE_A2D_INVESTIGATION.md', Text, []),
    assertion(sub_string(Text, _, _, _, "DISAGREE")),
    assertion(sub_string(Text, _, _, _, "Do not port in this PR")),
    assertion(sub_string(Text, _, _, _, "sitofp")),
    assertion(sub_string(Text, _, _, _, "Option 1")),
    assertion(sub_string(Text, _, _, _, "Option 2")).

:- end_tests(wam_llvm_awk_strnum_cmp_int_investigation).

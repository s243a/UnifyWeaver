:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Missing gawk (LC_ALL=C) oracle pins that the foundation suites did not yet
% hold as a single checklist. Documentation companion:
% docs/design/PLAWK_AWK_FEATURE_AUDIT.md (Still-open / deliberate-divergence
% refresh), PLAWK_SCALAR_VALUE_MODEL.md, PLAWK_ARRAY_VALUE_MODEL.md §3 / §8.
%
% EXPECTATIONS ARE FIXED gawk-DERIVED PINS, NOT LIVE ORACLES.
% Each ExpectedOut / ExpectedLines value below was captured once from
% gawk 5.2.1 under LC_ALL=C (or is an intentional PLAWK divergence /
% refusal status), then hard-coded. These tests do NOT invoke gawk at
% run time; a later gawk change will not silently retarget them. Where
% plawk deliberately diverges (no-autovivification; constant 1/0 exit
% status elsewhere), the pin records PLAWK's chosen answer and names the
% divergence in the comment.
%
% Covered here:
%   1. Empty-input exit statuses and absent-key edge cases.
%   2. Missing text-element length(): stored "" vs absent key (both length 0),
%      confirming the absent key is NOT autovivified (deliberate PLAWK
%      extension; gawk would create the key on the read).
%   3. Empty SUBSEP (BEGIN { SUBSEP = "" }) and explicit literal/field-key
%      collisions.
%   4. Boundary refusals: intentional declines / parse errors
%      (END element concat, while (length($N)/length(a[k])), bare
%      length($N) > K pattern).
%   5. run_sorted/3 blank-line hygiene (preserve interior blanks; reject
%      spurious extras).
%
% Discovery: named tests/test_plawk_gawk_oracle_pins.pl so the normal PLAWK
% baseline glob (examples/plawk/scripts/ir_corpus.pl:
% expand_file_name('tests/test_plawk_*.pl', ...)) picks it up. No separate
% runner list.
%
% Run with: LC_ALL=C PLAWK_CLANG_OPT=-O0 TMPDIR=<sandbox>
%   swipl -q -t halt -g "working_directory(_,'.'),
%     consult('tests/test_plawk_gawk_oracle_pins.pl'),
%     run_tests([plawk_gawk_oracle_pins])"
% Clang-gated tests use condition(clang_available): without clang they are
% SKIPPED (not silent passes). Decline / parse-error pins, the run_sorted
% blank-line unit tests, and suite_inventory_counts do not need clang
% (9 ungated / 17 gated / 26 total — see suite_inventory/3).

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex), [make_directory_path/1]).
:- use_module(library(lists), [append/3]).

clang_available :-
    catch(( process_create(path(clang), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

% Inventory (kept in sync with the test/1 clauses below):
%   26 total · 17 gated on condition(clang_available) · 9 always executed.
% Without clang, plunit SKIPS the 17 gated tests (condition fails) — they are
% not silent passes. With clang: 26 executed, 0 skipped.
suite_inventory(26, 17, 9).

report_clang_gate :-
    suite_inventory(Total, Gated, Always),
    ( clang_available -> Clang = available, Exec = Total, Skip = 0
    ; Clang = missing, Exec = Always, Skip = Gated
    ),
    format(user_error,
        "~n[plawk_gawk_oracle_pins] clang=~w; expected executed=~w skipped=~w (total=~w, clang-gated=~w, ungated=~w)~n",
        [Clang, Exec, Skip, Total, Gated, Always]).

:- begin_tests(plawk_gawk_oracle_pins, [setup(report_clang_gate)]).

% Inventory pin (no clang): the counts above must match the clause set, so a
% missing clang cannot be mistaken for a full green suite of Total passes.
test(suite_inventory_counts) :-
    suite_inventory(Total, Gated, Always),
    assertion(Total =:= Gated + Always),
    assertion(Total =:= 26),
    assertion(Gated =:= 17),
    assertion(Always =:= 9),
    !.


% ---------------------------------------------------------------------------
% 0. run_sorted blank-line hygiene (no clang)
% ---------------------------------------------------------------------------

% Interior / leading blank records survive sorting, with multiplicity.
% "b\n\na\n" -> lines b, "", a (trailing terminator dropped) -> sorted
% "", a, b.
test(sorted_lines_preserves_interior_blank_records) :-
    sorted_output_lines("b\n\na\n", Got),
    assertion(Got == ["", "a", "b"]),
    !.

% Leading blank preserved.
test(sorted_lines_preserves_leading_blank_record) :-
    sorted_output_lines("\nx\n", Got),
    assertion(Got == ["", "x"]),
    !.

% Multiplicity of blank records is kept (two interior blanks -> two "").
test(sorted_lines_preserves_blank_multiplicity) :-
    sorted_output_lines("a\n\n\nb\n", Got),
    assertion(Got == ["", "", "a", "b"]),
    !.

% Pin: a spurious extra blank line must NOT compare equal to a no-blank
% expectation. Before the fix, exclude(==("")) discarded every blank and
% this would have passed.
test(run_sorted_rejects_spurious_blank_line) :-
    sorted_output_lines("[ab] 2\n\n", GotWithBlank),
    ExpectedNoBlank = ["[ab] 2"],
    assertion(GotWithBlank \== ExpectedNoBlank),
    assertion(GotWithBlank == ["", "[ab] 2"]),
    sorted_output_lines("[ab] 2\n", GotClean),
    assertion(GotClean == ExpectedNoBlank),
    !.

% ---------------------------------------------------------------------------
% 1. Empty-input exit statuses and absent-key edges
% ---------------------------------------------------------------------------

% Canonical unset counter on empty input: the increment never runs, print is
% string context, so the line is empty. Exit 0 (fixed gawk-derived pin).
test(empty_input_unset_counter_prints_nothing, [condition(clang_available)]) :-
    run_status("", "{ n++ } END { print n }\n", "\n", 0),
    !.

% Numeric context of the same unset counter is 0; still exit 0.
test(empty_input_unset_counter_numeric_is_zero, [condition(clang_available)]) :-
    run_status("", "{ n++ } END { print n+0 }\n", "0\n", 0),
    !.

% BEGIN-only on empty input still runs and exits 0.
test(empty_input_begin_only_exits_zero, [condition(clang_available)]) :-
    run_status("", "BEGIN { print \"hi\" }\n", "hi\n", 0),
    !.

% An END for-in over a never-written table on empty input prints nothing from
% the loop and still reaches a following print; exit 0.
test(empty_input_empty_assoc_end_exits_zero, [condition(clang_available)]) :-
    run_status("", "{ c[$1]++ } END { for (k in c) print k, c[k]; print \"done\" }\n",
        "done\n", 0),
    !.

% Absent END literal-key print: empty line (string context), exit 0.
test(absent_end_literal_key_prints_empty, [condition(clang_available)]) :-
    run_status("a\n", "{ c[$1]++ } END { print c[\"nope\"] }\n", "\n", 0),
    !.

% Absent key in numeric context is 0 (awk's dual), exit 0.
test(absent_end_literal_key_numeric_is_zero, [condition(clang_available)]) :-
    run_status("a\n", "{ c[$1]++ } END { print c[\"nope\"]+0 }\n", "0\n", 0),
    !.

% ---------------------------------------------------------------------------
% 2. length() of stored empty string vs absent key (no autovivification)
% ---------------------------------------------------------------------------

% Both length(c["a"]) after c[$1]="" and length(c["b"]) on a missing key are 0.
% The for-in cardinality stays 1: the absent-key length read must NOT insert
% (gawk would show n=2 — deliberate PLAWK divergence, fixed pin).
test(length_stored_empty_vs_absent_no_autovivify, [condition(clang_available)]) :-
    run_status("a\n",
        "{ c[$1] = \"\"; print length(c[\"a\"]), length(c[\"b\"]); n=0; for (k in c) n++; print n }\n",
        "0 0\n1\n", 0),
    !.

% Same pin when the present element holds non-empty text: length of the missing
% key is 0 and the table still has exactly one entry.
test(length_absent_text_element_no_autovivify, [condition(clang_available)]) :-
    run_status("a\n",
        "{ c[$1] = \"x\"; print length(c[\"b\"]); n=0; for (k in c) n++; print n }\n",
        "0\n1\n", 0),
    !.

% A stored empty string is present: for-in sees it, length is 0.
test(stored_empty_string_is_present_length_zero, [condition(clang_available)]) :-
    run_status("x\n",
        "{ a[$1] = \"\"; print length(a[$1]); n=0; for (k in a) n++; print n }\n",
        "0\n1\n", 0),
    !.

% ---------------------------------------------------------------------------
% 3. Empty SUBSEP and literal/field-key collisions
% ---------------------------------------------------------------------------

% BEGIN { SUBSEP = "" } joins components adjacent: (a,b) -> "ab", (x,y) -> "xy".
% Fixed gawk-derived expectation (not a live gawk compare).
test(empty_subsep_joins_adjacent, [condition(clang_available)]) :-
    run_sorted("a b\nx y\n",
        "BEGIN { SUBSEP = \"\" } { c[$1,$2]++ } END { for (k in c) print \"[\" k \"]\" }\n",
        ["[ab]", "[xy]"]),
    !.

% With empty SUBSEP, c[$1,$2]++ on "a b" and c["ab"]++ collide on one key.
% Fixed gawk-derived pin: [ab] 2.
test(empty_subsep_collides_with_literal_key, [condition(clang_available)]) :-
    run_sorted("a b\n",
        "BEGIN { SUBSEP = \"\" } { c[$1,$2]++; c[\"ab\"]++ } END { for (k in c) print \"[\" k \"]\", c[k] }\n",
        ["[ab] 2"]),
    !.

% Field key "ab" and literal SUBSEP pair ("a","b") also collide under empty SUBSEP.
test(empty_subsep_collides_field_with_literal_pair, [condition(clang_available)]) :-
    run_sorted("ab\n",
        "BEGIN { SUBSEP = \"\" } { c[$1]++; c[\"a\",\"b\"]++ } END { for (k in c) print \"[\" k \"]\", c[k] }\n",
        ["[ab] 2"]),
    !.

% Non-empty SUBSEP keeps (a,b) distinct from the literal "ab".
test(default_subsep_keeps_pair_distinct_from_literal, [condition(clang_available)]) :-
    run_sorted("a b\n",
        "{ c[$1,$2]++; c[\"ab\"]++ } END { n=0; for (k in c) n++; print n }\n",
        ["2"]),
    !.

% ---------------------------------------------------------------------------
% 4. Boundary refusals (intentional declines / parse errors)
% ---------------------------------------------------------------------------

% An element INSIDE an END concatenation declines (exit 3). The comma form works
% (pinned next) — this is the carried-over gap named in the feature audit.
test(end_element_inside_concat_declines) :-
    build_status("{ c[$1]++ } END { print \"a=\" c[\"a\"] }\n", 3),
    !.

% The comma form of the same END print is admitted (fixed gawk-derived pin).
test(end_element_comma_print_works, [condition(clang_available)]) :-
    run_status("a\na\n", "{ c[$1]++ } END { print \"a=\", c[\"a\"] }\n", "a= 2\n", 0),
    !.

% while (length($N) …) for N > 0 declines (exit 3). Bare length / length($0) in
% while already work (tests/test_plawk_cond_specials.pl covers the if form).
test(while_length_of_positive_field_declines) :-
    build_status("{ while (length($1) > 1) { print $1; break } }\n", 3),
    !.

% while (length(a[k]) …) declines (exit 3); if (length(a[k]) …) already works
% (tests/test_plawk_subsep_read_length_cond.pl).
test(while_length_of_element_declines) :-
    build_status("{ a[$1] = $2; while (length(a[$1]) > 1) { print a[$1]; break } }\n", 3),
    !.

% Bare pattern length($N) > K for N > 0 is still a PARSE ERROR (exit 2).
% length / length($0) patterns work. Also pinned in test_plawk_cond_specials.pl;
% repeated here so the oracle-pin checklist stays self-contained.
test(bare_pattern_length_of_positive_field_is_parse_error) :-
    build_status("length($1) > 3 { print }\n", 2),
    !.

% Positive control: bare length / length($0) patterns still compile
% (fixed gawk-derived pins).
test(bare_pattern_length_and_length0_still_work, [condition(clang_available)]) :-
    run_status("hello\nhi\n", "length > 3 { print }\n", "hello\n", 0),
    run_status("hello\nhi\n", "length($0) > 3 { print }\n", "hello\n", 0),
    !.

% Positive control: while (length) / while (length($0)) still compile.
test(while_bare_length_and_length0_still_work, [condition(clang_available)]) :-
    run_status("hello\n", "{ while (length > 1) { print; break } }\n", "hello\n", 0),
    run_status("hello\n", "{ while (length($0) > 1) { print; break } }\n", "hello\n", 0),
    !.

% Landed 2026-09-28 gaps: element assign and element condition compile
% (fixed gawk-derived pins). Smoke so the audit refresh cannot silently regress.
test(landed_element_assign_and_condition_match_gawk, [condition(clang_available)]) :-
    run_sorted("a 5\nb 7\n",
        "{ c[$1] = $2 } END { for (k in c) print k, c[k] }\n",
        ["a 5", "b 7"]),
    run_status("a\nb\na\n", "{ c[$1]++; if (c[$1] > 1) print $1 }\n", "a\n", 0),
    !.

:- end_tests(plawk_gawk_oracle_pins).

% --- helpers ---------------------------------------------------------------

odir(Dir) :-
    current_prolog_flag(tmp_dir, Tmp),
    directory_file_path(Tmp, 'uw_plawk_gawk_oracle_pins', Dir),
    ( exists_directory(Dir) -> true ; make_directory_path(Dir) ).

write_prog(Src, Stem, Prog, Bin) :-
    odir(Dir),
    directory_file_path(Dir, Stem, Prog0),
    atom_concat(Prog0, '.plawk', Prog),
    setup_call_cleanup(open(Prog, write, S, [encoding(utf8)]),
        write(S, Src), close(S)),
    atom_concat(Prog0, '_bin', Bin),
    ( exists_file(Bin) -> delete_file(Bin) ; true ).

build_status_of(Prog, Bin, Status) :-
    process_create(path(swipl),
        ['examples/plawk/bin/plawk', build, Prog, '-o', Bin],
        [stdout(null), stderr(null), process(Pid)]),
    process_wait(Pid, exit(Status)).

build_status(Src, Expected) :-
    write_prog(Src, 'op_st', Prog, Bin),
    build_status_of(Prog, Bin, Status),
    (   Status == Expected
    ->  true
    ;   format(user_error, "~n~w~n  build status ~w, expected ~w~n",
            [Src, Status, Expected]),
        fail
    ).

run_status(Input, Src, ExpectedOut, ExpectedStatus) :-
    write_prog(Src, 'op_run', Prog, Bin),
    odir(Dir),
    directory_file_path(Dir, 'op_run_in.txt', In),
    setup_call_cleanup(open(In, write, SI, [encoding(utf8)]),
        write(SI, Input), close(SI)),
    build_status_of(Prog, Bin, BuildStatus),
    assertion(BuildStatus == 0),
    process_create(Bin, [In],
        [stdout(pipe(PS)), stderr(pipe(ES)), process(Pid)]),
    read_string(PS, _, Out),
    close(PS),
    read_string(ES, _, _Err),
    close(ES),
    process_wait(Pid, Exit),
    (   Exit == exit(ExpectedStatus),
        Out == ExpectedOut
    ->  true
    ;   format(user_error, "~n~w~n  got      ~q ~w~n  expected ~q exit(~w)~n",
            [Src, Out, Exit, ExpectedOut, ExpectedStatus]),
        fail
    ).

% Split stdout into records for order-insensitive compare.
% split_string/4 leaves a trailing "" iff Out ends with "\n". Drop ONLY that
% terminator artifact. Interior and leading blank records (and their
% multiplicity) are preserved — exclude(==("")) is deliberately NOT used, so a
% spurious blank cannot silently match a no-blank expectation.
sorted_output_lines(Out, Sorted) :-
    split_string(Out, "\n", "", Parts0),
    drop_trailing_split_terminator(Out, Parts0, Parts),
    msort(Parts, Sorted).

drop_trailing_split_terminator(Out, Parts0, Parts) :-
    (   sub_string(Out, _, 1, 0, "\n"),
        append(Kept, [""], Parts0)
    ->  Parts = Kept
    ;   Parts = Parts0
    ).

run_sorted(Input, Src, ExpectedLines) :-
    write_prog(Src, 'op_sort', Prog, Bin),
    odir(Dir),
    directory_file_path(Dir, 'op_sort_in.txt', In),
    setup_call_cleanup(open(In, write, SI, [encoding(utf8)]),
        write(SI, Input), close(SI)),
    build_status_of(Prog, Bin, BuildStatus),
    assertion(BuildStatus == 0),
    process_create(Bin, [In],
        [stdout(pipe(PS)), stderr(std), process(Pid)]),
    read_string(PS, _, Out),
    close(PS),
    process_wait(Pid, exit(0)),
    sorted_output_lines(Out, Sorted),
    (   Sorted == ExpectedLines
    ->  true
    ;   format(user_error, "~n~w~n  got      ~q~n  expected ~q~n",
            [Src, Sorted, ExpectedLines]),
        fail
    ).

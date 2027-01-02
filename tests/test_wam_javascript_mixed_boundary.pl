% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Mixed-mode interpreter/lowered boundary: a T5/T6 clause-chain callee
% whose first clause fails must search its own alternatives, return to
% the owning alt rather than an outer meta continuation, and leave
% caller choice points intact. Complete ordered answers are compared
% with SWI-Prolog in interpreter, functions, mixed, and both
% selective-mixed directions.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_mixed_boundary.pl

:- module(test_wam_javascript_mixed_boundary,
          [test_wam_javascript_mixed_boundary/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_lowerable/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).
% CI already runs this file. Load the same-key chain pins here so they
% execute without a further workflow edit.
:- ensure_loaded('test_wam_javascript_same_key_chain.pl').

:- dynamic user:mb_c/2.
:- dynamic user:mb_p/2.
:- dynamic user:mb_q/2.
:- dynamic user:mb_t6/2.
:- dynamic user:mb_n/2.
:- dynamic user:mb_w/2.
:- dynamic user:mb_nw/2.
:- dynamic user:mb_print_none/0.
:- dynamic user:mb_print_second/0.
:- dynamic user:mb_print_all/0.
:- dynamic user:mb_print_loop/0.
:- dynamic user:mb_print_cut/0.
:- dynamic user:mb_print_p_bag/0.
:- dynamic user:mb_print_p_loop/0.
:- dynamic user:mb_print_after/0.
:- dynamic user:mb_print_blank/0.
:- dynamic user:mb_print_repeat/0.
:- dynamic user:mb_print_meta/0.
:- dynamic user:mb_print_meta_cut/0.
:- dynamic user:mb_print_nested_meta/0.
:- dynamic user:mb_print_q/0.
:- dynamic user:mb_print_q_or/0.
:- dynamic user:mb_print_t6/0.
:- dynamic user:mb_none_empty/0.
:- dynamic user:mb_second_ok/0.
:- dynamic user:mb_cut_keeps_n/0.
:- dynamic user:mb_ok/1.
:- dynamic user:mb_call_second/0.
:- dynamic user:mb_call_all/0.
:- dynamic user:mb_q_first/0.
:- dynamic user:mb_q_none/0.
:- dynamic user:mb_t6_last/0.
:- dynamic user:mb_meta_cut_ok/0.

user:mb_c(1, one).
user:mb_c(2, two).
user:mb_p(1, a).
user:mb_p(2, x).
user:mb_p(3, x).
user:mb_q(1, a).
user:mb_q(2, b).
user:mb_q(3, x).
user:mb_t6(k1, a).
user:mb_t6(k2, b).
user:mb_t6(k3, c).
user:mb_t6(k4, d).
user:mb_t6(k5, e).
user:mb_t6(k6, f).
user:mb_t6(k7, g).
user:mb_t6(k8, h).
user:mb_n(1, a).
user:mb_n(2, x) :- call(true).
user:mb_n(3, x).
user:mb_w(N, V) :- user:mb_p(N, V).
user:mb_nw(N, V) :- user:mb_n(N, V).

user:mb_print_none :-
    findall(X, user:mb_c(X, three), L),
    write(L), nl.
user:mb_print_second :-
    findall(X, user:mb_c(X, two), L),
    write(L), nl.
user:mb_print_all :-
    findall(X, user:mb_c(X, _), L),
    write(L), nl.
user:mb_print_loop :-
    user:mb_c(X, two),
    write(X), nl,
    fail.
user:mb_print_loop.
user:mb_print_cut :-
    user:mb_p(N, x),
    !,
    write(N), nl.
user:mb_print_p_bag :-
    findall(N, user:mb_p(N, x), L),
    write(L), nl.
user:mb_print_p_loop :-
    user:mb_p(N, x),
    write(N), nl,
    fail.
user:mb_print_p_loop.
user:mb_print_after :-
    user:mb_p(N, x),
    user:mb_c(M, one),
    write(N-M), nl,
    fail.
user:mb_print_after.
user:mb_print_blank :-
    write(a), nl, nl, write(b), nl.
user:mb_print_repeat :-
    write(2), nl,
    write(2), nl.
user:mb_print_meta :-
    call((user:mb_w(N, x), Y = ok)),
    write(N-Y), nl,
    fail.
user:mb_print_meta.
user:mb_print_meta_cut :-
    call((user:mb_w(N, x), !, Y = ok)),
    write(N-Y), nl.
user:mb_print_nested_meta :-
    call((user:mb_nw(N, x), Y = ok)),
    write(N-Y), nl,
    fail.
user:mb_print_nested_meta.
user:mb_print_q :-
    user:mb_q(N, x),
    write(N), nl,
    fail.
user:mb_print_q.
user:mb_print_q_or :-
    (   user:mb_q(N, x)
    ->  true
    ;   N = 0
    ),
    write(N), nl.
user:mb_print_t6 :-
    user:mb_t6(K, V),
    write(K-V), nl,
    fail.
user:mb_print_t6.

user:mb_none_empty :-
    findall(X, user:mb_c(X, three), L),
    L == [].
user:mb_second_ok :-
    findall(X, user:mb_c(X, two), L),
    L == [2].
user:mb_cut_keeps_n :-
    user:mb_p(N, x),
    !,
    N == 2.
user:mb_q_first :-
    user:mb_q(N, x),
    N == 3.
user:mb_q_none :-
    user:mb_q(_, z).
user:mb_t6_last :-
    user:mb_t6(K, h),
    K == k8.
user:mb_meta_cut_ok :-
    call((user:mb_w(N, x), !, Y = ok)),
    N == 2,
    Y == ok.

% Indexed caller: SwitchOnConstant leaves indexed_entry set. A lowered
% T5 callee must clear that flag or Retry/Trust in the alt treats the
% caller's indexed jump as its own.
user:mb_ok(second) :-
    findall(X, user:mb_c(X, two), L),
    L == [2].
user:mb_ok(all) :-
    findall(X, user:mb_c(X, _), L),
    L == [1, 2].
user:mb_ok(none) :-
    findall(X, user:mb_c(X, three), L),
    L == [].
user:mb_call_second :- user:mb_ok(second).
user:mb_call_all :- user:mb_ok(all).

mixed_boundary_preds([
    user:mb_c/2, user:mb_p/2, user:mb_q/2, user:mb_t6/2, user:mb_n/2,
    user:mb_w/2, user:mb_nw/2,
    user:mb_print_none/0, user:mb_print_second/0, user:mb_print_all/0,
    user:mb_print_loop/0, user:mb_print_cut/0, user:mb_print_p_bag/0,
    user:mb_print_p_loop/0, user:mb_print_after/0, user:mb_print_blank/0,
    user:mb_print_repeat/0, user:mb_print_meta/0, user:mb_print_meta_cut/0,
    user:mb_print_nested_meta/0, user:mb_print_q/0, user:mb_print_q_or/0,
    user:mb_print_t6/0,
    user:mb_none_empty/0, user:mb_second_ok/0, user:mb_cut_keeps_n/0,
    user:mb_ok/1, user:mb_call_second/0, user:mb_call_all/0,
    user:mb_q_first/0, user:mb_q_none/0, user:mb_t6_last/0,
    user:mb_meta_cut_ok/0
]).

sel_callee_preds([mb_c/2, mb_p/2, mb_q/2, mb_t6/2, mb_n/2]).

sel_caller_preds([
    mb_print_none/0, mb_print_second/0, mb_print_all/0,
    mb_print_loop/0, mb_print_cut/0, mb_print_p_bag/0,
    mb_print_p_loop/0, mb_print_after/0, mb_print_blank/0,
    mb_print_repeat/0, mb_print_meta/0, mb_print_meta_cut/0,
    mb_print_nested_meta/0, mb_print_q/0, mb_print_q_or/0,
    mb_print_t6/0, mb_none_empty/0, mb_second_ok/0,
    mb_cut_keeps_n/0, mb_ok/1, mb_call_second/0, mb_call_all/0,
    mb_q_first/0, mb_q_none/0, mb_t6_last/0, mb_meta_cut_ok/0,
    mb_w/2, mb_nw/2
]).

emit_modes([
    interpreter,
    functions,
    mixed,
    mixed(Callees),
    mixed(Callers)
]) :-
    sel_callee_preds(Callees),
    sel_caller_preds(Callers).

mode_dir(interpreter, 'output/js_wam_mixed_boundary_interpreter').
mode_dir(functions, 'output/js_wam_mixed_boundary_functions').
mode_dir(mixed, 'output/js_wam_mixed_boundary_mixed').
mode_dir(mixed(Callees), 'output/js_wam_mixed_boundary_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_mixed_boundary_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    mb_print_none, mb_print_second, mb_print_all, mb_print_loop,
    mb_print_cut, mb_print_p_bag, mb_print_p_loop, mb_print_after,
    mb_print_blank, mb_print_repeat, mb_print_meta, mb_print_meta_cut,
    mb_print_nested_meta, mb_print_q, mb_print_q_or, mb_print_t6
]).

bool_queries([
    mb_none_empty, mb_second_ok, mb_cut_keeps_n,
    mb_call_second, mb_call_all, mb_q_first, mb_t6_last,
    mb_meta_cut_ok
]).

fail_queries([mb_q_none]).

cli_first_success([
    'mb_q/2'-['_', x],
    'mb_t6/2'-['_', h],
    'mb_p/2'-['_', x]
]).

setup_mixed_boundary :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    mixed_boundary_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Args, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js'|Args],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)).

stdout_lines(Text, Lines) :-
    split_string(Text, "\n", "", Raw),
    drop_trailing_empty(Raw, Lines).

drop_trailing_empty(Lines, Lines) :-
    (   Lines == []
    ->  true
    ;   last(Lines, Last),
        Last \== ""
    ),
    !.
drop_trailing_empty(Lines0, Lines) :-
    append(Lines, [""], Lines0).

% Strip only the exact CLI trailer: optional A<n> = ... dump lines
% followed by true, or a final false. Remaining records stay ordered
% and keep repeats and empty lines.
cli_stdout_records(Stdout, Records, Result) :-
    stdout_lines(Stdout, Lines),
    (   append(Body, ["true"], Lines)
    ->  strip_cli_reg_dumps(Body, Records),
        Result = true
    ;   append(Records, ["false"], Lines)
    ->  Result = false
    ;   fail
    ).

strip_cli_reg_dumps(Lines, Records) :-
    reverse(Lines, Rev),
    strip_cli_reg_dumps_rev(Rev, RestRev),
    reverse(RestRev, Records).

strip_cli_reg_dumps_rev([Line|Lines], Rest) :-
    is_cli_reg_dump(Line),
    !,
    strip_cli_reg_dumps_rev(Lines, Rest).
strip_cli_reg_dumps_rev(Lines, Lines).

is_cli_reg_dump(Line) :-
    string_concat("A", Rest, Line),
    string_codes(Rest, Codes),
    take_digits(Codes, Digits, After),
    Digits \== [],
    After = [0' , 0'=, 0'  |_].

take_digits([C|Cs], [C|Ds], Rest) :-
    C >= 0'0, C =< 0'9,
    !,
    take_digits(Cs, Ds, Rest).
take_digits(Rest, [], Rest).

swi_printer_records(Pred, Records) :-
    with_output_to(string(Stdout),
        once((   call(user:Pred)
             ->  true
             ;   true
             ))),
    stdout_lines(Stdout, Records).

parse_answer_records([], []).
parse_answer_records([""|Lines], [''|Terms]) :-
    !,
    parse_answer_records(Lines, Terms).
parse_answer_records([Line|Lines], [Term|Terms]) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, []),
    parse_answer_records(Lines, Terms).

reject_stderr(Stderr) :-
    assertion(Stderr == "").

% assertion/1 uses \+ \+, so it cannot bind Records or Result.
must_cli_stdout_records(Stdout, Records, Result) :-
    (   cli_stdout_records(Stdout, Records, Result)
    ->  true
    ;   format(atom(Msg), 'CLI stdout did not match the known trailer: ~q', [Stdout]),
        assertion(cli_stdout_trailer(Msg))
    ).

check_printer_mode(Mode, Pred) :-
    swi_printer_records(Pred, SwiRecords),
    parse_answer_records(SwiRecords, SwiTerms),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, JsRecords, true),
    parse_answer_records(JsRecords, JsTerms),
    assertion(JsTerms == SwiTerms),
    length(JsRecords, Count),
    length(SwiRecords, SwiCount),
    assertion(Count =:= SwiCount),
    assertion(Exit =:= 0).

check_bool_mode(Mode, Pred) :-
    (   call(user:Pred)
    ->  Swi = true
    ;   Swi = false
    ),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, Records, Js),
    assertion(Records == []),
    assertion(Js == Swi),
    (   Swi == true
    ->  assertion(Exit =:= 0),
        assertion(Stdout \== "")
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ).

check_fail_mode(Mode, Pred) :-
    assertion(\+ call(user:Pred)),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, Records, false),
    assertion(Records == []),
    assertion(Stdout == "false\n"),
    assertion(Exit =:= 1).

check_cli_first_success(Mode, Key-Args) :-
    mode_dir(Mode, Dir),
    run_node(Dir, [Key|Args], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, _Records, true),
    assertion(Exit =:= 0).

generated_program(Mode, Text) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js/generated_program.js', Path),
    read_file_to_string(Path, Text, []).

lowered_comment(Pred, Kind, Comment) :-
    format(string(Comment), '// Lowered: ~w (~w)', [Pred, Kind]).

mode_should_lower_callees(interpreter, false).
mode_should_lower_callees(functions, true).
mode_should_lower_callees(mixed, true).
mode_should_lower_callees(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_should_lower_callees(mixed(Callers), false) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_should_lower_callees(Mode, ExpectLower),
    lowered_comment('mb_q/2', 'T5 first-argument dispatch', QT5),
    lowered_comment('mb_t6/2', 'T6 first-argument indexing', T6),
    lowered_comment('mb_p/2', 'T5 first-argument dispatch', PT5),
    (   sub_string(Text, _, _, _, QT5) -> QSel = t5 ; QSel = interpreter ),
    (   sub_string(Text, _, _, _, T6) -> TSel = t6 ; TSel = interpreter ),
    (   sub_string(Text, _, _, _, PT5) -> PSel = t5 ; PSel = interpreter ),
    printers(Preds),
    findall(Pred-Count,
            ( member(Pred, Preds),
              swi_printer_records(Pred, Recs),
              length(Recs, Count)
            ),
            Counts),
    format('mixed-boundary mode ~w lowering mb_p=~w mb_q=~w mb_t6=~w answers ~w~n',
           [Mode, PSel, QSel, TSel, Counts]),
    (   ExpectLower == true
    ->  assertion(PSel == t5),
        assertion(QSel == t5),
        assertion(TSel == t6)
    ;   assertion(PSel == interpreter),
        assertion(QSel == interpreter),
        assertion(TSel == interpreter)
    ).

test_wam_javascript_mixed_boundary :-
    run_tests(js_wam_mixed_boundary).

:- begin_tests(js_wam_mixed_boundary).

test(callees_lower_as_clause_chain) :-
    compile_predicate_to_wam_text(user:mb_c/2, [], WamC),
    wam_javascript_lowerable(user:mb_c/2, WamC, ReasonC),
    assertion(ReasonC == clause_chain),
    compile_predicate_to_wam_text(user:mb_p/2, [], WamP),
    wam_javascript_lowerable(user:mb_p/2, WamP, ReasonP),
    assertion(ReasonP == clause_chain),
    compile_predicate_to_wam_text(user:mb_q/2, [], WamQ),
    wam_javascript_lowerable(user:mb_q/2, WamQ, ReasonQ),
    assertion(ReasonQ == clause_chain),
    compile_predicate_to_wam_text(user:mb_t6/2, [], WamT),
    wam_javascript_lowerable(user:mb_t6/2, WamT, ReasonT),
    assertion(ReasonT == clause_chain),
    % call/1 is a naked nondet builtin, so mb_n/2 stays interpreted.
    % Nested metacall answers are still pinned below.
    compile_predicate_to_wam_text(user:mb_n/2, [], WamN),
    assertion(\+ wam_javascript_lowerable(user:mb_n/2, WamN, _)).

test(compile_all_modes, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection_and_answer_counts, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_wrappers_match_swi, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(fail_wrappers_match_swi, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    fail_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_fail_mode(Mode, Pred))).

test(cli_first_success_matches_interpreter, [setup(setup_mixed_boundary)]) :-
    emit_modes(Modes),
    cli_first_success(Queries),
    forall(member(Mode, Modes),
           forall(member(Query, Queries),
                  check_cli_first_success(Mode, Query))).

test(harness_keeps_repeats_and_empty_records) :-
    must_cli_stdout_records("2\n2\ntrue\n", Recs, true),
    assertion(Recs == ["2", "2"]),
    must_cli_stdout_records("a\n\nb\ntrue\n", BlankRecs, true),
    assertion(BlankRecs == ["a", "", "b"]),
    must_cli_stdout_records("A1 = 3\nA2 = x\ntrue\n", DumpRecs, true),
    assertion(DumpRecs == []),
    must_cli_stdout_records("false\n", FailRecs, false),
    assertion(FailRecs == []).

test(harness_rejects_spurious_output) :-
    must_cli_stdout_records("[]\nnoise\ntrue\n", Recs, true),
    assertion(Recs == ["[]", "noise"]),
    assertion(Recs \== ["[]"]),
    assertion(\+ cli_stdout_records("[]\ntrue\nextra\n", _, _)),
    assertion(\+ ( cli_stdout_records("[]\nnoise\ntrue\n", Spurious, true),
                  Spurious == ["[]"]
                )).

test(swi_expected_answers) :-
    once(swi_expected_answers_body).

swi_expected_answers_body :-
    swi_printer_records(mb_print_none, NoneLines),
    assertion(NoneLines == ["[]"]),
    swi_printer_records(mb_print_second, SecondLines),
    assertion(SecondLines == ["[2]"]),
    swi_printer_records(mb_print_cut, CutLines),
    assertion(CutLines == ["2"]),
    swi_printer_records(mb_print_p_bag, BagLines),
    parse_answer_records(BagLines, BagTerms),
    assertion(BagTerms == [[2, 3]]),
    swi_printer_records(mb_print_blank, BlankLines),
    assertion(BlankLines == ["a", "", "b"]),
    swi_printer_records(mb_print_repeat, RepeatLines),
    assertion(RepeatLines == ["2", "2"]),
    swi_printer_records(mb_print_meta, MetaLines),
    parse_answer_records(MetaLines, MetaTerms),
    assertion(MetaTerms == [2-ok, 3-ok]),
    swi_printer_records(mb_print_meta_cut, MetaCutLines),
    parse_answer_records(MetaCutLines, MetaCutTerms),
    assertion(MetaCutTerms == [2-ok]),
    swi_printer_records(mb_print_nested_meta, NestedLines),
    parse_answer_records(NestedLines, NestedTerms),
    assertion(NestedTerms == [2-ok, 3-ok]),
    swi_printer_records(mb_print_q, QLines),
    assertion(QLines == ["3"]),
    swi_printer_records(mb_print_q_or, QOrLines),
    assertion(QOrLines == ["3"]),
    swi_printer_records(mb_print_t6, T6Lines),
    parse_answer_records(T6Lines, T6Terms),
    assertion(T6Terms == [k1-a, k2-b, k3-c, k4-d, k5-e, k6-f, k7-g, k8-h]),
    assertion(once(mb_none_empty)),
    assertion(once(mb_second_ok)),
    assertion(once(mb_cut_keeps_n)),
    assertion(once(mb_call_second)),
    assertion(once(mb_call_all)),
    assertion(once(mb_q_first)),
    assertion(once(mb_t6_last)),
    assertion(once(mb_meta_cut_ok)),
    assertion(\+ mb_q_none).

:- end_tests(js_wam_mixed_boundary).

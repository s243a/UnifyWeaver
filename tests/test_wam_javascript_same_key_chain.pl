% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Same-key T5/T6 clause chains must keep every source answer.
% Bound A1 dispatch returns the first matching clause and pushes no
% choice point, so overlapping source A1 keys cannot lower.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_same_key_chain.pl

:- module(test_wam_javascript_same_key_chain,
          [test_wam_javascript_same_key_chain/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_lowerable/3,
               wam_javascript_explain_lower/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).

:- dynamic user:sk_dup/2.
:- dynamic user:sk_diff/2.
:- dynamic user:sk_t5/2.
:- dynamic user:sk_t6/2.
:- dynamic user:sk_memo/1.
:- dynamic user:sk_print_dup_bound/0.
:- dynamic user:sk_print_dup_unbound/0.
:- dynamic user:sk_print_diff_bound/0.
:- dynamic user:sk_print_diff_unbound/0.
:- dynamic user:sk_print_retry_dup/0.
:- dynamic user:sk_print_retry_diff/0.
:- dynamic user:sk_print_t5_bound/0.
:- dynamic user:sk_print_t6_unbound/0.
:- dynamic user:sk_print_memo/0.
:- dynamic user:sk_retry_diff_ok/0.

user:sk_dup(a, 1).
user:sk_dup(a, 1).
user:sk_dup(b, 2).
user:sk_diff(a, 1).
user:sk_diff(a, 2).
user:sk_diff(b, 3).
user:sk_t5(1, a).
user:sk_t5(2, x).
user:sk_t5(3, x).
user:sk_t6(k1, a).
user:sk_t6(k2, b).
user:sk_t6(k3, c).
user:sk_t6(k4, d).
user:sk_t6(k5, e).
user:sk_t6(k6, f).
user:sk_t6(k7, g).
user:sk_t6(k8, h).
user:sk_memo(g(a, [1, 2, 3])).

user:sk_print_dup_bound :-
    findall(Y, user:sk_dup(a, Y), L),
    write(L), nl.
user:sk_print_dup_unbound :-
    findall(X-Y, user:sk_dup(X, Y), L),
    write(L), nl.
user:sk_print_diff_bound :-
    findall(Y, user:sk_diff(a, Y), L),
    write(L), nl.
user:sk_print_diff_unbound :-
    findall(X-Y, user:sk_diff(X, Y), L),
    write(L), nl.
user:sk_print_retry_dup :-
    user:sk_dup(a, Y),
    Y =:= 1,
    write(Y), nl,
    fail.
user:sk_print_retry_dup.
user:sk_print_retry_diff :-
    user:sk_diff(a, Y),
    Y =:= 2,
    write(Y), nl.
user:sk_print_t5_bound :-
    findall(Y, user:sk_t5(2, Y), L),
    write(L), nl.
user:sk_print_t6_unbound :-
    findall(K-V, user:sk_t6(K, V), L),
    write(L), nl.
user:sk_print_memo :-
    user:sk_memo(X),
    write(X), nl.

user:sk_retry_diff_ok :-
    user:sk_diff(a, Y),
    Y =:= 2.

same_key_preds([
    user:sk_dup/2, user:sk_diff/2, user:sk_t5/2, user:sk_t6/2, user:sk_memo/1,
    user:sk_print_dup_bound/0, user:sk_print_dup_unbound/0,
    user:sk_print_diff_bound/0, user:sk_print_diff_unbound/0,
    user:sk_print_retry_dup/0, user:sk_print_retry_diff/0,
    user:sk_print_t5_bound/0, user:sk_print_t6_unbound/0, user:sk_print_memo/0,
    user:sk_retry_diff_ok/0
]).

sel_callee_preds([sk_dup/2, sk_diff/2, sk_t5/2, sk_t6/2, sk_memo/1]).

sel_caller_preds([
    sk_print_dup_bound/0, sk_print_dup_unbound/0,
    sk_print_diff_bound/0, sk_print_diff_unbound/0,
    sk_print_retry_dup/0, sk_print_retry_diff/0,
    sk_print_t5_bound/0, sk_print_t6_unbound/0, sk_print_memo/0,
    sk_retry_diff_ok/0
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

mode_dir(interpreter, 'output/js_wam_same_key_interpreter').
mode_dir(functions, 'output/js_wam_same_key_functions').
mode_dir(mixed, 'output/js_wam_same_key_mixed').
mode_dir(mixed(Callees), 'output/js_wam_same_key_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_same_key_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    sk_print_dup_bound, sk_print_dup_unbound,
    sk_print_diff_bound, sk_print_diff_unbound,
    sk_print_retry_dup, sk_print_retry_diff,
    sk_print_t5_bound, sk_print_t6_unbound, sk_print_memo
]).

setup_same_key_chain :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    same_key_preds(Preds),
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
    ->  assertion(Exit =:= 0)
    ;   assertion(Exit =:= 1),
        assertion(Stdout == "false\n")
    ).

generated_program(Mode, Text) :-
    mode_dir(Mode, Dir),
    directory_file_path(Dir, 'js/generated_program.js', Path),
    read_file_to_string(Path, Text, []).

dispatch_lowered(Text, Key) :-
    format(atom(Needle), 'lowered_dispatch["~w"]', [Key]),
    sub_string(Text, _, _, _, Needle).

lowered_comment(Pred, Kind, Comment) :-
    format(string(Comment), '// Lowered: ~w (~w)', [Pred, Kind]).

mode_lowers_distinct(interpreter, false).
mode_lowers_distinct(functions, true).
mode_lowers_distinct(mixed, true).
mode_lowers_distinct(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_distinct(mixed(Callers), false) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_distinct(Mode, ExpectDistinct),
    (   dispatch_lowered(Text, 'sk_dup/2') -> DupSel = lowered ; DupSel = interpreter ),
    (   dispatch_lowered(Text, 'sk_diff/2') -> DiffSel = lowered ; DiffSel = interpreter ),
    (   dispatch_lowered(Text, 'sk_t5/2') -> T5Sel = lowered ; T5Sel = interpreter ),
    (   dispatch_lowered(Text, 'sk_t6/2') -> T6Sel = lowered ; T6Sel = interpreter ),
    (   dispatch_lowered(Text, 'sk_memo/1') -> MemoSel = lowered ; MemoSel = interpreter ),
    lowered_comment('sk_t5/2', 'T5 first-argument dispatch', T5Comment),
    lowered_comment('sk_t6/2', 'T6 first-argument indexing', T6Comment),
    printers(Preds),
    findall(Pred-Count,
            ( member(Pred, Preds),
              swi_printer_records(Pred, Recs),
              length(Recs, Count)
            ),
            Counts),
    format('same-key-chain mode ~w lowering sk_dup=~w sk_diff=~w sk_t5=~w sk_t6=~w sk_memo=~w answers ~w~n',
           [Mode, DupSel, DiffSel, T5Sel, T6Sel, MemoSel, Counts]),
    assertion(DupSel == interpreter),
    assertion(DiffSel == interpreter),
    (   ExpectDistinct == true
    ->  assertion(T5Sel == lowered),
        assertion(T6Sel == lowered),
        assertion(MemoSel == lowered),
        assertion(sub_string(Text, _, _, _, T5Comment)),
        assertion(sub_string(Text, _, _, _, T6Comment))
    ;   assertion(T5Sel == interpreter),
        assertion(T6Sel == interpreter),
        assertion(MemoSel == interpreter)
    ).

test_wam_javascript_same_key_chain :-
    run_tests(js_wam_same_key_chain).

:- begin_tests(js_wam_same_key_chain).

test(same_key_chains_are_not_lowered) :-
    compile_predicate_to_wam_text(user:sk_dup/2, [], WamDup),
    assertion(\+ wam_javascript_lowerable(user:sk_dup/2, WamDup, _)),
    wam_javascript_explain_lower(user:sk_dup/2, WamDup, DecDup),
    assertion(DecDup == fallback('clause_chain source A1 discriminators are not distinct')),
    compile_predicate_to_wam_text(user:sk_diff/2, [], WamDiff),
    assertion(\+ wam_javascript_lowerable(user:sk_diff/2, WamDiff, _)),
    wam_javascript_explain_lower(user:sk_diff/2, WamDiff, DecDiff),
    assertion(DecDiff == fallback('clause_chain source A1 discriminators are not distinct')).

test(distinct_key_and_memo_controls_still_lower) :-
    compile_predicate_to_wam_text(user:sk_t5/2, [], WamT5),
    wam_javascript_lowerable(user:sk_t5/2, WamT5, ReasonT5),
    assertion(ReasonT5 == clause_chain),
    wam_javascript_explain_lower(user:sk_t5/2, WamT5, DecT5),
    assertion(DecT5 == lower(clause_chain)),
    compile_predicate_to_wam_text(user:sk_t6/2, [], WamT6),
    wam_javascript_lowerable(user:sk_t6/2, WamT6, ReasonT6),
    assertion(ReasonT6 == clause_chain),
    wam_javascript_explain_lower(user:sk_t6/2, WamT6, DecT6),
    assertion(DecT6 == lower(clause_chain)),
    compile_predicate_to_wam_text(user:sk_memo/1, [], WamMemo),
    wam_javascript_lowerable(user:sk_memo/1, WamMemo, ReasonMemo),
    assertion(ReasonMemo == deterministic),
    wam_javascript_explain_lower(user:sk_memo/1, WamMemo, DecMemo),
    assertion(DecMemo == lower(deterministic)).

test(compile_all_modes, [setup(setup_same_key_chain)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection_and_answer_counts, [setup(setup_same_key_chain)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi, [setup(setup_same_key_chain)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(retry_caller_matches_swi, [setup(setup_same_key_chain)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           check_bool_mode(Mode, sk_retry_diff_ok)).

test(swi_expected_answers) :-
    once(swi_expected_answers_body).

swi_expected_answers_body :-
    swi_printer_records(sk_print_dup_bound, DupBound),
    parse_answer_records(DupBound, DupBoundTerms),
    assertion(DupBoundTerms == [[1, 1]]),
    swi_printer_records(sk_print_dup_unbound, DupUnbound),
    parse_answer_records(DupUnbound, DupUnboundTerms),
    assertion(DupUnboundTerms == [[a-1, a-1, b-2]]),
    swi_printer_records(sk_print_diff_bound, DiffBound),
    parse_answer_records(DiffBound, DiffBoundTerms),
    assertion(DiffBoundTerms == [[1, 2]]),
    swi_printer_records(sk_print_diff_unbound, DiffUnbound),
    parse_answer_records(DiffUnbound, DiffUnboundTerms),
    assertion(DiffUnboundTerms == [[a-1, a-2, b-3]]),
    swi_printer_records(sk_print_retry_dup, RetryDup),
    assertion(RetryDup == ["1", "1"]),
    swi_printer_records(sk_print_retry_diff, RetryDiff),
    assertion(RetryDiff == ["2"]),
    swi_printer_records(sk_print_t5_bound, T5Bound),
    parse_answer_records(T5Bound, T5Terms),
    assertion(T5Terms == [[x]]),
    swi_printer_records(sk_print_t6_unbound, T6Unbound),
    parse_answer_records(T6Unbound, T6Terms),
    assertion(T6Terms == [[k1-a, k2-b, k3-c, k4-d, k5-e, k6-f, k7-g, k8-h]]),
    assertion(once(user:sk_retry_diff_ok)).

:- end_tests(js_wam_same_key_chain).

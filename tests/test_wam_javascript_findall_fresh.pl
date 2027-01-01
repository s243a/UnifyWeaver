% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% findall_fresh and aggregate variable identity for the JavaScript WAM.
% Two identical review_two/2 clauses must both contribute answers.
% Compiled findall/3 copies each answer with a fresh variable; repeated
% variables inside one solution stay shared, and the two solutions stay
% distinct. Checks use ==/2 and unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_findall_fresh.pl

:- module(test_wam_javascript_findall_fresh,
          [test_wam_javascript_findall_fresh/0]).

:- ensure_loaded('test_wam_javascript_call_findall_fresh.pl').
:- ensure_loaded('test_wam_javascript_witnessed_bagof.pl').
:- ensure_loaded('test_wam_javascript_witness_group_next.pl').
:- ensure_loaded('test_wam_javascript_catch_throw.pl').
:- ensure_loaded('test_wam_javascript_forall_runtime.pl').
:- ensure_loaded('test_wam_javascript_uncaught_ball.pl').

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

:- dynamic user:review_link/2.
:- dynamic user:review_two/2.
:- dynamic user:ff_pair/3.
:- dynamic user:ff_print_enum/0.
:- dynamic user:ff_print_find/0.
:- dynamic user:ff_print_bag/0.
:- dynamic user:ff_print_set/0.
:- dynamic user:ff_print_nested/0.
:- dynamic user:ff_print_retry/0.
:- dynamic user:ff_print_after/0.
:- dynamic user:ff_share_ok/0.
:- dynamic user:ff_distinct_ok/0.
:- dynamic user:ff_bind_ok/0.
:- dynamic user:ff_count_ok/0.
:- dynamic user:ff_bag_share/0.
:- dynamic user:ff_set_share/0.
:- dynamic user:ff_nested_ok/0.
:- dynamic user:ff_fail_retry/0.
:- dynamic user:ff_after_bind/0.
:- dynamic user:ff_none/0.

user:review_link(A, B) :- A = B.
user:review_two(A, B) :- user:review_link(A, B).
user:review_two(A, B) :- user:review_link(A, B).
user:ff_pair(w1, X, Y) :- user:review_two(X, Y).
user:ff_pair(w2, X, Y) :- user:review_two(X, Y).

user:ff_print_enum :-
    user:review_two(X, Y),
    write(X-Y), nl,
    fail.
user:ff_print_enum.
user:ff_print_find :-
    findall(X-Y, user:review_two(X, Y), L),
    write(L), nl.
user:ff_print_bag :-
    bagof(X-Y, W^(user:ff_pair(W, X, Y)), L),
    write(L), nl,
    fail.
user:ff_print_bag.
user:ff_print_set :-
    setof(X-Y, W^(user:ff_pair(W, X, Y)), L),
    write(L), nl,
    fail.
user:ff_print_set.
user:ff_print_nested :-
    findall(L, ( between(1, 2, _), findall(X-Y, user:review_two(X, Y), L) ), Outer),
    write(Outer), nl.
user:ff_print_retry :-
    findall(X-Y, user:review_two(X, Y), L),
    member(P-Q, L),
    write(P-Q), nl,
    fail.
user:ff_print_retry.
user:ff_print_after :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-Q, R-S],
    write(shared), nl,
    P = bound,
    write(Q-R-S), nl.

user:ff_share_ok :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-Q, R-S],
    P == Q,
    R == S.
user:ff_distinct_ok :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-_, R-_],
    P \== R.
user:ff_bind_ok :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-Q, R-S],
    P = bound,
    Q == bound,
    var(R),
    var(S),
    R \== P.
user:ff_count_ok :-
    findall(X-Y, user:review_two(X, Y), L),
    length(L, 2).
user:ff_bag_share :-
    bagof(X-Y, W^(user:ff_pair(W, X, Y)), L),
    L = [A-B, C-D, E-F, G-H],
    A == B, C == D, E == F, G == H,
    A \== C, A \== E, A \== G,
    C \== E, C \== G, E \== G.
user:ff_set_share :-
    setof(X-Y, W^(user:ff_pair(W, X, Y)), L),
    length(L, N),
    N >= 2,
    L = [A-B|_],
    A == B.
user:ff_nested_ok :-
    findall(L, ( between(1, 2, _), findall(X-Y, user:review_two(X, Y), L) ), Outer),
    Outer = [L1, L2],
    L1 = [P-Q, R-S],
    L2 = [T-U, V-W],
    P == Q, R == S, T == U, V == W,
    P \== R, T \== V, P \== T.
user:ff_fail_retry :-
    findall(X-Y, user:review_two(X, Y), L),
    \+ ( member(A-_, L), A == none ),
    member(P-Q, L),
    P == Q.
user:ff_after_bind :-
    findall(X-Y, user:review_two(X, Y), L),
    L = [P-Q, R-S],
    P = bound,
    Q == bound,
    var(R),
    var(S).
user:ff_none :-
    findall(X-Y, ( user:review_two(X, Y), fail ), L),
    L == [].

findall_fresh_preds([
    user:review_link/2, user:review_two/2, user:ff_pair/3,
    user:ff_print_enum/0, user:ff_print_find/0, user:ff_print_bag/0,
    user:ff_print_set/0, user:ff_print_nested/0, user:ff_print_retry/0,
    user:ff_print_after/0,
    user:ff_share_ok/0, user:ff_distinct_ok/0, user:ff_bind_ok/0,
    user:ff_count_ok/0, user:ff_bag_share/0, user:ff_set_share/0,
    user:ff_nested_ok/0, user:ff_fail_retry/0, user:ff_after_bind/0,
    user:ff_none/0
]).

sel_callee_preds([review_link/2, review_two/2, ff_pair/3]).

sel_caller_preds([
    ff_print_enum/0, ff_print_find/0, ff_print_bag/0, ff_print_set/0,
    ff_print_nested/0, ff_print_retry/0, ff_print_after/0,
    ff_share_ok/0, ff_distinct_ok/0, ff_bind_ok/0, ff_count_ok/0,
    ff_bag_share/0, ff_set_share/0, ff_nested_ok/0, ff_fail_retry/0,
    ff_after_bind/0, ff_none/0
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

mode_dir(interpreter, 'output/js_wam_findall_fresh_interpreter').
mode_dir(functions, 'output/js_wam_findall_fresh_functions').
mode_dir(mixed, 'output/js_wam_findall_fresh_mixed').
mode_dir(mixed(Callees), 'output/js_wam_findall_fresh_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_findall_fresh_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    ff_print_enum, ff_print_find, ff_print_bag, ff_print_set,
    ff_print_nested, ff_print_retry, ff_print_after
]).

bool_queries([
    ff_share_ok, ff_distinct_ok, ff_bind_ok, ff_count_ok,
    ff_bag_share, ff_set_share, ff_nested_ok, ff_fail_retry,
    ff_after_bind, ff_none
]).

setup_findall_fresh :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    findall_fresh_preds(Preds),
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

reject_stderr(Stderr) :-
    assertion(Stderr == "").

must_cli_stdout_records(Stdout, Records, Result) :-
    (   cli_stdout_records(Stdout, Records, Result)
    ->  true
    ;   format(atom(Msg), 'CLI stdout did not match the known trailer: ~q', [Stdout]),
        assertion(cli_stdout_trailer(Msg))
    ).

% Printed unbound names are not identity. Compare multiplicity and
% sharing with SWI by running the boolean probes; printers only check
% ordered ground structure after replacing variables with == groups.
share_pattern(Term, Pattern) :-
    term_variables(Term, Vars),
    share_pattern_(Term, Vars, Pattern).

share_pattern_(Term, Vars, Pattern) :-
    (   var(Term)
    ->  nth0(I, Vars, V),
        Term == V,
        Pattern = v(I)
    ;   Term =.. [F|Args],
        maplist(share_pattern_list(Vars), Args, Pats),
        Pattern =.. [F|Pats]
    ).

share_pattern_list(Vars, Term, Pattern) :-
    share_pattern_(Term, Vars, Pattern).

records_share_patterns(Records, Patterns) :-
    maplist(record_share_pattern, Records, Patterns).

record_share_pattern('', '') :- !.
record_share_pattern(Line, Pattern) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, [variable_names(_)]),
    share_pattern(Term, Pattern).

check_printer_mode(Mode, Pred) :-
    swi_printer_records(Pred, SwiRecords),
    records_share_patterns(SwiRecords, SwiPats),
    mode_dir(Mode, Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, [KeyStr], Exit, Stdout, Stderr),
    reject_stderr(Stderr),
    must_cli_stdout_records(Stdout, JsRecords, true),
    records_share_patterns(JsRecords, JsPats),
    assertion(JsPats == SwiPats),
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

mode_lowers_link(interpreter, false).
mode_lowers_link(functions, true).
mode_lowers_link(mixed, true).
mode_lowers_link(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_link(mixed(Callers), false) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_link(Mode, ExpectLink),
    (   dispatch_lowered(Text, 'review_link/2') -> LinkSel = lowered ; LinkSel = interpreter ),
    (   dispatch_lowered(Text, 'review_two/2') -> TwoSel = lowered ; TwoSel = interpreter ),
    (   dispatch_lowered(Text, 'ff_print_find/0') -> FindSel = lowered ; FindSel = interpreter ),
    printers(Preds),
    findall(Pred-Count,
            ( member(Pred, Preds),
              swi_printer_records(Pred, Recs),
              length(Recs, Count)
            ),
            Counts),
    format('findall-fresh mode ~w lowering review_link=~w review_two=~w ff_print_find=~w answers ~w~n',
           [Mode, LinkSel, TwoSel, FindSel, Counts]),
    assertion(TwoSel == interpreter),
    assertion(FindSel == interpreter),
    (   ExpectLink == true
    ->  assertion(LinkSel == lowered)
    ;   assertion(LinkSel == interpreter)
    ).

test_wam_javascript_findall_fresh :-
    run_tests(js_wam_findall_fresh).

:- begin_tests(js_wam_findall_fresh).

test(review_two_is_not_first_solution_lowered) :-
    compile_predicate_to_wam_text(user:review_two/2, [], Wam),
    assertion(\+ wam_javascript_lowerable(user:review_two/2, Wam, _)).

test(compile_all_modes, [setup(setup_findall_fresh)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection_and_answer_counts, [setup(setup_findall_fresh)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi_sharing, [setup(setup_findall_fresh)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_identity_probes_match_swi, [setup(setup_findall_fresh)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(harness_keeps_repeats_and_empty_records) :-
    must_cli_stdout_records("2\n2\ntrue\n", Recs, true),
    assertion(Recs == ["2", "2"]),
    must_cli_stdout_records("a\n\nb\ntrue\n", BlankRecs, true),
    assertion(BlankRecs == ["a", "", "b"]),
    must_cli_stdout_records("A1 = 3\nA2 = x\ntrue\n", DumpRecs, true),
    assertion(DumpRecs == []),
    must_cli_stdout_records("false\n", FailRecs, false),
    assertion(FailRecs == []).

test(swi_expected_identity) :-
    assertion(once(user:ff_share_ok)),
    assertion(once(user:ff_distinct_ok)),
    assertion(once(user:ff_bind_ok)),
    assertion(once(user:ff_count_ok)),
    assertion(once(user:ff_bag_share)),
    assertion(once(user:ff_set_share)),
    assertion(once(user:ff_nested_ok)),
    assertion(once(user:ff_fail_retry)),
    assertion(once(user:ff_after_bind)),
    assertion(once(user:ff_none)),
    once(( swi_printer_records(ff_print_enum, EnumLines),
           length(EnumLines, 2)
         )).

:- end_tests(js_wam_findall_fresh).

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Witness-group continuation for JavaScript WAM bagof/3 and setof/3.
% A caller that rejects the first group must resume the next group.
% Checks use ==/2, \==/2 and unification, not printed variable names.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_witness_group_next.pl

:- module(test_wam_javascript_witness_group_next,
          [test_wam_javascript_witness_group_next/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(http/json), [atom_json_dict/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).
:- use_module('../src/unifyweaver/targets/wam_javascript_lowered_emitter',
              [wam_javascript_explain_lower/3]).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_text/3]).
:- ensure_loaded('wam_conformance_fixtures.pl').

:- dynamic user:wgc_link/2.
:- dynamic user:wgc_row/3.
:- dynamic user:wgc_src/3.
:- dynamic user:wgc_pair/3.
:- dynamic user:wgc_free/2.
:- dynamic user:wgc_extra/3.
:- dynamic user:wgc_tag/2.
:- dynamic user:wgc_n/2.
:- dynamic user:wgc_p/1.
:- dynamic user:wgc_q/2.
:- dynamic user:wgc_bag/2.
:- dynamic user:wgc_set/2.
:- dynamic user:wgc_share/3.
:- dynamic user:wgc_locals/2.
:- dynamic user:wgc_hat/2.
:- dynamic user:wgc_after/3.
:- dynamic user:wgc_nest/2.
:- dynamic user:wgc_print_bag/0.
:- dynamic user:wgc_print_set/0.
:- dynamic user:wgc_print_after/0.
:- dynamic user:wgc_print_share/0.
:- dynamic user:wgc_print_locals/0.
:- dynamic user:wgc_print_findall_bag/0.
:- dynamic user:wgc_orig_bag/0.
:- dynamic user:wgc_orig_bag_next/0.
:- dynamic user:wgc_orig_set/0.
:- dynamic user:wgc_orig_set_next/0.
:- dynamic user:wgc_orig_find_next/0.
:- dynamic user:wgc_orig_setr_next/0.
:- dynamic user:wgc_orig_count_next/0.
:- dynamic user:wgc_orig_own_next/0.
:- dynamic user:wgc_orig_nested_next/0.
:- dynamic user:wgc_reject_bag/0.
:- dynamic user:wgc_reject_set/0.
:- dynamic user:wgc_exhaust_bag/0.
:- dynamic user:wgc_exhaust_set/0.
:- dynamic user:wgc_direct_bag/0.
:- dynamic user:wgc_direct_set/0.
:- dynamic user:wgc_after_ok/0.
:- dynamic user:wgc_nest_next/0.
:- dynamic user:wgc_hat_ok/0.
:- dynamic user:wgc_share_later/0.
:- dynamic user:wgc_locals_later/0.
:- dynamic user:wgc_roll_bag/0.
:- dynamic user:wgc_force_bag/0.
:- dynamic user:wgc_dup_bag/0.
:- dynamic user:wgc_dup_set/0.
:- dynamic user:wgc_once_first/0.
:- dynamic user:wgc_call_link/0.
:- dynamic user:wgc_profile_goal/0.

% Distinct-key rows. bagof keeps the duplicate a/1 and e/5 rows; setof
% drops them. Three groups, contents unique to each witness.
user:wgc_link(X, X).
user:wgc_row(k1, a, 1).
user:wgc_row(k1, a, 1).
user:wgc_row(k1, b, 2).
user:wgc_row(k2, c, 3).
user:wgc_row(k2, d, 4).
user:wgc_row(k3, e, 5).
user:wgc_row(k3, e, 5).
user:wgc_row(k3, f, 6).
user:wgc_src(K, X, N) :-
    user:wgc_row(K, X0, N),
    user:wgc_link(X0, X).
user:wgc_pair(k1, X, X).
user:wgc_pair(k2, Y, Y).
user:wgc_pair(k3, Z, Z).
user:wgc_free(k1, _).
user:wgc_free(k1, _).
user:wgc_free(k2, _).
user:wgc_free(k3, _).
% Extra is free in the goal and must not become a witness.
user:wgc_extra(k1, a, extra_a).
user:wgc_extra(k1, a, extra_a2).
user:wgc_extra(k1, b, extra_b).
user:wgc_extra(k2, c, extra_c).
user:wgc_extra(k2, d, extra_d).
user:wgc_extra(k3, e, extra_e).
user:wgc_extra(k3, e, extra_e2).
user:wgc_extra(k3, f, extra_f).
user:wgc_tag(k1, t1).
user:wgc_tag(k2, t2).
user:wgc_tag(k3, t3).
user:wgc_p(a).
user:wgc_p(b).
user:wgc_p(c).
user:wgc_q(a, 2).
user:wgc_q(b, 1).
user:wgc_q(c, 2).
user:wgc_n(a, 7).
user:wgc_n(a, 8).
user:wgc_n(b, 7).
user:wgc_n(c, 8).
user:wgc_n(c, 9).

user:wgc_bag(K, L) :-
    bagof(row(X, N), user:wgc_src(K, X, N), L).
user:wgc_set(K, L) :-
    setof(row(X, N), user:wgc_src(K, X, N), L).
user:wgc_share(K, A, B) :-
    bagof(A-B, user:wgc_pair(K, A, B), L),
    L = [A-B].
user:wgc_locals(K, L) :-
    bagof(X, user:wgc_free(K, X), L).
user:wgc_hat(K, L) :-
    bagof(X, Extra^(user:wgc_extra(K, X, Extra)), L).
user:wgc_after(K, L, Tag) :-
    user:wgc_bag(K, L),
    user:wgc_tag(K, Tag).
user:wgc_nest(K, L) :-
    bagof(X, ( user:wgc_p(X), findall(Y, user:wgc_q(X, Y), K) ), L).

user:wgc_print_bag :-
    user:wgc_bag(K, L), write(bag(K, L)), nl, fail.
user:wgc_print_bag.
user:wgc_print_set :-
    user:wgc_set(K, L), write(set(K, L)), nl, fail.
user:wgc_print_set.
user:wgc_print_after :-
    user:wgc_after(K, L, Tag), write(after(K, Tag, L)), nl, fail.
user:wgc_print_after.
user:wgc_print_share :-
    user:wgc_share(K, A, B), write(share(K, A, B)), nl, fail.
user:wgc_print_share.
user:wgc_print_locals :-
    user:wgc_locals(K, L), write(locals(K, L)), nl, fail.
user:wgc_print_locals.
user:wgc_print_findall_bag :-
    findall(K-L, user:wgc_bag(K, L), Groups),
    write(Groups), nl.

user:wgc_orig_bag :- user:bgs_ok(bag).
user:wgc_orig_bag_next :- user:bgs_ok(bag_next).
user:wgc_orig_set :- user:bgs_ok(set).
user:wgc_orig_set_next :- user:bgs_ok(set_next).
user:wgc_orig_find_next :- user:bgr_ok(find_next).
user:wgc_orig_setr_next :- user:bgr_ok(set_next).
user:wgc_orig_count_next :- user:bgr_ok(count_next).
user:wgc_orig_own_next :- user:bgr_ok(own_next).
user:wgc_orig_nested_next :- user:bgr_ok(nested_next).

user:wgc_reject_bag :-
    user:wgc_bag(K, L),
    (   K == k1
    ->  fail
    ;   K == k2,
        L = [row(X1, N1), row(X2, N2)],
        X1 == c, N1 =:= 3, X2 == d, N2 =:= 4
    ).
user:wgc_reject_set :-
    user:wgc_set(K, L),
    (   K == k1
    ->  fail
    ;   K == k2,
        L = [row(X1, N1), row(X2, N2)],
        X1 == c, N1 =:= 3, X2 == d, N2 =:= 4
    ).
user:wgc_exhaust_bag :-
    findall(K, user:wgc_bag(K, _), Ks),
    Ks = [k1, k2, k3],
    \+ ( user:wgc_bag(K, _), K == k4 ).
user:wgc_exhaust_set :-
    findall(K, user:wgc_set(K, _), Ks),
    Ks = [k1, k2, k3],
    \+ ( user:wgc_set(K, _), K == k4 ).
% Direct retry outside findall: reject k1, then reject k2, take k3.
user:wgc_direct_bag :-
    user:wgc_bag(K, L),
    (   K == k1
    ->  fail
    ;   K == k2
    ->  fail
    ;   K == k3,
        L = [row(e, 5), row(e, 5), row(f, 6)]
    ).
user:wgc_direct_set :-
    user:wgc_set(K, L),
    (   K == k1
    ->  fail
    ;   K == k2
    ->  fail
    ;   K == k3,
        L = [row(e, 5), row(f, 6)]
    ).
user:wgc_after_ok :-
    user:wgc_after(K, L, Tag),
    K == k3,
    Tag == t3,
    L = [row(e, 5), row(e, 5), row(f, 6)].
user:wgc_nest_next :-
    user:wgc_nest(K, L),
    K = [V], V =:= 2,
    L = [A, B], A == a, B == c.
user:wgc_hat_ok :-
    findall(K-L, user:wgc_hat(K, L), Groups),
    Groups = [k1-L1, k2-L2, k3-L3],
    L1 = [a, a, b],
    L2 = [c, d],
    L3 = [e, e, f].
user:wgc_dup_bag :-
    user:wgc_bag(K, L),
    K == k1,
    L = [row(A1, N1), row(A2, N2), row(B, N3)],
    A1 == a, N1 =:= 1, A2 == a, N2 =:= 1, B == b, N3 =:= 2.
user:wgc_dup_set :-
    user:wgc_set(K, L),
    K == k1,
    L = [row(A, N1), row(B, N2)],
    A == a, N1 =:= 1, B == b, N2 =:= 2.
user:wgc_share_later :-
    user:wgc_share(K, A, B),
    (   K == k1
    ->  fail
    ;   K == k2,
        A == B,
        A \== k2,
        A = shared,
        B == shared
    ).
user:wgc_locals_later :-
    user:wgc_locals(K, L),
    (   K == k1
    ->  L = [X, Y],
        X \== Y,
        X = left,
        Y \== left,
        fail
    ;   K == k2,
        L = [Z],
        var(Z),
        Z \== left
    ).
user:wgc_roll_bag :-
    Mark = start,
    user:wgc_bag(K, L),
    (   K == k1
    ->  Mark = leaked,
        L = [_|_],
        fail
    ;   K == k2,
        Mark == start,
        L = [row(c, 3), row(d, 4)]
    ).
user:wgc_force_bag :-
    (   user:wgc_bag(K, L),
        K == k1,
        L = [row(a, 1)|_],
        fail
    ;   true
    ),
    user:wgc_bag(K2, L2),
    K2 == k1,
    L2 = [row(a, 1), row(a, 1), row(b, 2)].
user:wgc_once_first :-
    once(( user:wgc_bag(K, L), K == k1, L = [row(a, 1)|_] )).
user:wgc_call_link :-
    user:wgc_link(ok, X),
    X == ok.
user:wgc_profile_goal :-
    user:wgc_reject_bag,
    user:wgc_call_link.

witness_group_preds([
    user:bgs_w/2, user:bgs_q/2, user:bgs_bag/3, user:bgs_set/3,
    user:bgs_all/2, user:bgs_ok/1,
    user:bgr_p/1, user:bgr_q/2, user:bgr_n/2, user:bgr_find/2, user:bgr_set/2,
    user:bgr_count/2, user:bgr_own/1, user:bgr_nested/2, user:bgr_hat/1,
    user:bgr_ok/1,
    user:wgc_link/2, user:wgc_row/3, user:wgc_src/3, user:wgc_pair/3,
    user:wgc_free/2, user:wgc_extra/3, user:wgc_tag/2, user:wgc_n/2,
    user:wgc_p/1, user:wgc_q/2, user:wgc_bag/2, user:wgc_set/2,
    user:wgc_share/3, user:wgc_locals/2, user:wgc_hat/2, user:wgc_after/3,
    user:wgc_nest/2, user:wgc_print_bag/0, user:wgc_print_set/0,
    user:wgc_print_after/0, user:wgc_print_share/0, user:wgc_print_locals/0,
    user:wgc_print_findall_bag/0,
    user:wgc_orig_bag/0, user:wgc_orig_bag_next/0, user:wgc_orig_set/0,
    user:wgc_orig_set_next/0, user:wgc_orig_find_next/0,
    user:wgc_orig_setr_next/0, user:wgc_orig_count_next/0,
    user:wgc_orig_own_next/0, user:wgc_orig_nested_next/0,
    user:wgc_reject_bag/0, user:wgc_reject_set/0, user:wgc_exhaust_bag/0,
    user:wgc_exhaust_set/0, user:wgc_direct_bag/0, user:wgc_direct_set/0,
    user:wgc_after_ok/0, user:wgc_nest_next/0, user:wgc_hat_ok/0,
    user:wgc_share_later/0, user:wgc_locals_later/0, user:wgc_roll_bag/0,
    user:wgc_force_bag/0, user:wgc_dup_bag/0, user:wgc_dup_set/0,
    user:wgc_once_first/0, user:wgc_call_link/0, user:wgc_profile_goal/0
]).

sel_callee_preds([
    wgc_link/2, wgc_row/3, wgc_src/3, wgc_pair/3, wgc_free/2, wgc_extra/3,
    wgc_tag/2, wgc_p/1, wgc_q/2, wgc_n/2, bgs_w/2, bgs_q/2, bgr_p/1,
    bgr_q/2, bgr_n/2
]).
sel_caller_preds([
    wgc_once_first/0, wgc_call_link/0, wgc_profile_goal/0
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

mode_dir(interpreter, 'output/js_wam_witness_group_interpreter').
mode_dir(functions, 'output/js_wam_witness_group_functions').
mode_dir(mixed, 'output/js_wam_witness_group_mixed').
mode_dir(mixed(Callees), 'output/js_wam_witness_group_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_witness_group_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    wgc_print_bag, wgc_print_set, wgc_print_after, wgc_print_share,
    wgc_print_locals, wgc_print_findall_bag
]).

bool_queries([
    wgc_orig_bag, wgc_orig_bag_next, wgc_orig_set, wgc_orig_set_next,
    wgc_orig_find_next, wgc_orig_setr_next, wgc_orig_count_next,
    wgc_orig_own_next, wgc_orig_nested_next,
    wgc_reject_bag, wgc_reject_set, wgc_exhaust_bag, wgc_exhaust_set,
    wgc_direct_bag, wgc_direct_set, wgc_after_ok, wgc_nest_next,
    wgc_hat_ok, wgc_share_later, wgc_locals_later, wgc_roll_bag,
    wgc_force_bag, wgc_dup_bag, wgc_dup_set, wgc_once_first, wgc_call_link
]).

setup_witness_group_next :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    witness_group_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

run_node(Dir, Args, Exit, Stdout, Stderr) :-
    run_node_env(Dir, Args, [], Exit, Stdout, Stderr).

run_node_env(Dir, Args, Env, Exit, Stdout, Stderr) :-
    directory_file_path(Dir, 'js', JsDir),
    (   getenv('PATH', Path)
    ->  true
    ;   Path = '/usr/bin:/bin'
    ),
    (   memberchk('PATH'=_ , Env)
    ->  Env1 = Env
    ;   Env1 = ['PATH'=Path|Env]
    ),
    process_create(path(node), ['generated_program.js'|Args],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
         environment(Env1)]),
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

explain_pred(PI, Decision) :-
    compile_predicate_to_wam_text(PI, [ite_use_y_level(true), inline_bagof_setof(true)], Wam),
    wam_javascript_explain_lower(PI, Wam, Decision).

mode_lowers_link(interpreter, false).
mode_lowers_link(functions, true).
mode_lowers_link(mixed, true).
mode_lowers_link(mixed(Callees), true) :-
    sel_callee_preds(Callees).
mode_lowers_link(mixed(Callers), false) :-
    sel_caller_preds(Callers).

mode_lowers_once(interpreter, false).
mode_lowers_once(functions, true).
mode_lowers_once(mixed, true).
mode_lowers_once(mixed(Callees), false) :-
    sel_callee_preds(Callees).
mode_lowers_once(mixed(Callers), true) :-
    sel_caller_preds(Callers).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_link(Mode, ExpectLink),
    mode_lowers_once(Mode, ExpectOnce),
    (   dispatch_lowered(Text, 'wgc_link/2') -> LinkSel = lowered ; LinkSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_once_first/0') -> OnceSel = lowered ; OnceSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_call_link/0') -> CallSel = lowered ; CallSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_reject_bag/0') -> RejectSel = lowered ; RejectSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_orig_bag_next/0') -> OrigSel = lowered ; OrigSel = interpreter ),
    (   dispatch_lowered(Text, 'bgs_ok/1') -> BgsSel = lowered ; BgsSel = interpreter ),
    (   dispatch_lowered(Text, 'bgr_ok/1') -> BgrSel = lowered ; BgrSel = interpreter ),
    (   dispatch_lowered(Text, 'wgc_bag/2') -> BagSel = lowered ; BagSel = interpreter ),
    format('witness-group mode ~w link=~w once=~w call_link=~w reject=~w orig_next=~w bgs_ok=~w bgr_ok=~w bag=~w~n',
           [Mode, LinkSel, OnceSel, CallSel, RejectSel, OrigSel, BgsSel, BgrSel, BagSel]),
    assertion(RejectSel == interpreter),
    assertion(OrigSel == interpreter),
    assertion(BgsSel == interpreter),
    assertion(BgrSel == interpreter),
    assertion(BagSel == interpreter),
    (   ExpectLink == true
    ->  assertion(LinkSel == lowered)
    ;   assertion(LinkSel == interpreter)
    ),
    (   ExpectOnce == true
    ->  assertion(OnceSel == lowered),
        assertion(CallSel == lowered)
    ;   assertion(OnceSel == interpreter),
        assertion(CallSel == interpreter)
    ).

profile_json(Stderr, Prof) :-
    split_string(Stderr, "\n", "\n", Lines),
    include(is_json_object_line, Lines, JsonLines),
    JsonLines = [Json|_],
    atom_json_dict(Json, Prof, []).

is_json_object_line(Line) :-
    string_concat("{", _, Line).

profile_calls(Prof, Pred, Calls, Lowered) :-
    atom_string(Pred, PredStr),
    (   once((member(Row, Prof.predicates),
             row_pred_string(Row.pred, PredStr)))
    ->  Calls = Row.calls,
        (   Row.lowered == true -> Lowered = true ; Lowered = false )
    ;   Calls = 0,
        Lowered = false
    ).

row_pred_string(Pred, Pred) :- string(Pred), !.
row_pred_string(Pred, Str) :- atom_string(Pred, Str).

:- begin_tests(js_wam_witness_group_next).

test(swi_expected_groups) :-
    assertion(once(user:wgc_orig_bag)),
    assertion(once(user:wgc_orig_bag_next)),
    assertion(once(user:wgc_orig_set)),
    assertion(once(user:wgc_orig_set_next)),
    assertion(once(user:wgc_orig_find_next)),
    assertion(once(user:wgc_orig_setr_next)),
    assertion(once(user:wgc_orig_count_next)),
    assertion(once(user:wgc_orig_own_next)),
    assertion(once(user:wgc_orig_nested_next)),
    assertion(once(user:wgc_reject_bag)),
    assertion(once(user:wgc_reject_set)),
    assertion(once(user:wgc_exhaust_bag)),
    assertion(once(user:wgc_exhaust_set)),
    assertion(once(user:wgc_direct_bag)),
    assertion(once(user:wgc_direct_set)),
    assertion(once(user:wgc_after_ok)),
    assertion(once(user:wgc_nest_next)),
    assertion(once(user:wgc_hat_ok)),
    assertion(once(user:wgc_share_later)),
    assertion(once(user:wgc_locals_later)),
    assertion(once(user:wgc_roll_bag)),
    assertion(once(user:wgc_force_bag)),
    assertion(once(user:wgc_dup_bag)),
    assertion(once(user:wgc_dup_set)),
    assertion(once(user:wgc_once_first)),
    assertion(once(user:wgc_call_link)).

test(retry_callers_need_choice_points) :-
    explain_pred(user:wgc_reject_bag/0, Reject),
    explain_pred(user:bgs_ok/1, Bgs),
    explain_pred(user:bgr_ok/1, Bgr),
    explain_pred(user:wgc_link/2, Link),
    format('witness-group explain reject=~w bgs_ok=~w bgr_ok=~w link=~w~n',
           [Reject, Bgs, Bgr, Link]),
    assertion(Reject = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Bgs = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Bgr = fallback('naked member/2 (or callee) needs interpreter choice points')),
    assertion(Link = lower(_)).

test(compile_all_modes, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi_groups, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_group_probes_match_swi, [setup(setup_witness_group_next)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(profile_dispatch_live_link_and_retry, [setup(setup_witness_group_next)]) :-
    mode_dir(functions, FunDir),
    profile_query(FunDir, 'wgc_reject_bag/0', FunRejectProf),
    profile_query(FunDir, 'wgc_call_link/0', FunCallProf),
    profile_calls(FunRejectProf, 'wgc_link/2', FunLinkCalls, FunLinkLowered),
    profile_calls(FunRejectProf, 'wgc_reject_bag/0', FunRejectCalls, FunRejectLowered),
    profile_calls(FunRejectProf, 'wgc_bag/2', FunBagCalls, FunBagLowered),
    profile_calls(FunCallProf, 'wgc_call_link/0', FunCallCalls, FunCallLowered),
    format('witness-group functions profile link_calls=~w link_lowered=~w reject_calls=~w reject_lowered=~w call_link_calls=~w call_link_lowered=~w bag_calls=~w bag_lowered=~w~n',
           [FunLinkCalls, FunLinkLowered, FunRejectCalls, FunRejectLowered,
            FunCallCalls, FunCallLowered, FunBagCalls, FunBagLowered]),
    assertion(FunLinkCalls > 0),
    assertion(FunLinkLowered == true),
    assertion(FunRejectCalls > 0),
    assertion(FunRejectLowered == false),
    assertion(FunCallCalls > 0),
    assertion(FunCallLowered == true),
    assertion(FunBagCalls > 0),
    assertion(FunBagLowered == false),
    sel_callee_preds(Callees),
    mode_dir(mixed(Callees), CalleeDir),
    profile_query(CalleeDir, 'wgc_reject_bag/0', CalleeRejectProf),
    profile_query(CalleeDir, 'wgc_call_link/0', CalleeCallProf),
    profile_calls(CalleeRejectProf, 'wgc_link/2', CalleeLinkCalls, CalleeLinkLowered),
    profile_calls(CalleeCallProf, 'wgc_call_link/0', CalleeCallCalls, CalleeCallLowered),
    format('witness-group selective-callee profile link_calls=~w link_lowered=~w call_link_calls=~w call_link_lowered=~w~n',
           [CalleeLinkCalls, CalleeLinkLowered, CalleeCallCalls, CalleeCallLowered]),
    assertion(CalleeLinkCalls > 0),
    assertion(CalleeLinkLowered == true),
    assertion(CalleeCallLowered == false),
    sel_caller_preds(Callers),
    mode_dir(mixed(Callers), CallerDir),
    profile_query(CallerDir, 'wgc_reject_bag/0', CallerRejectProf),
    profile_query(CallerDir, 'wgc_call_link/0', CallerCallProf),
    profile_calls(CallerRejectProf, 'wgc_link/2', CallerLinkCalls, CallerLinkLowered),
    profile_calls(CallerRejectProf, 'wgc_reject_bag/0', CallerRejectCalls, CallerRejectLowered),
    profile_calls(CallerCallProf, 'wgc_call_link/0', CallerCallCalls, CallerCallLowered),
    format('witness-group selective-caller profile link_calls=~w link_lowered=~w call_link_calls=~w call_link_lowered=~w reject_calls=~w reject_lowered=~w~n',
           [CallerLinkCalls, CallerLinkLowered, CallerCallCalls, CallerCallLowered,
            CallerRejectCalls, CallerRejectLowered]),
    assertion(CallerLinkLowered == false),
    assertion(CallerCallCalls > 0),
    assertion(CallerCallLowered == true),
    assertion(CallerRejectCalls > 0),
    assertion(CallerRejectLowered == false),
    !.

profile_query(Dir, Key, Prof) :-
    run_node_env(Dir, [Key], ['UW_PROFILE'='json'], Exit, Stdout, Stderr),
    assertion(Exit =:= 0),
    must_cli_stdout_records(Stdout, _Records, true),
    profile_json(Stderr, Prof).

:- end_tests(js_wam_witness_group_next).

test_wam_javascript_witness_group_next :-
    run_tests(js_wam_witness_group_next).

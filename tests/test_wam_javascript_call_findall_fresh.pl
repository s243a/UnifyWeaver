% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Meta-called findall/3 variable identity for the JavaScript WAM.
% call(findall(T,G,L)) must copy each answer with a fresh variable, as
% compiled findall/3 already does. Sharing inside one solution is kept;
% answers stay distinct. Checks use ==/2, \==/2 and unification, not
% printed variable names.
%
% No-witness bagof/setof (all free variables existentially quantified)
% take the same fresh path. Witnessed bagof/setof keep witness names so
% the template stays identical to the witness, and freshen every other
% template-local unbound.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_call_findall_fresh.pl

:- module(test_wam_javascript_call_findall_fresh,
          [test_wam_javascript_call_findall_fresh/0]).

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

:- dynamic user:cfm_link/2.
:- dynamic user:cfm_two/2.
:- dynamic user:cfm_qq/2.
:- dynamic user:cfm_p_ba/2.
:- dynamic user:cfm_p_ab/2.
:- dynamic user:cfm_p_many/2.
:- dynamic user:cfm_nest/1.
:- dynamic user:cfm_print_compiled/0.
:- dynamic user:cfm_print_meta/0.
:- dynamic user:cfm_print_nest/0.
:- dynamic user:cfm_print_retry/0.
:- dynamic user:cfm_print_after/0.
:- dynamic user:cfm_print_nested_cc/0.
:- dynamic user:cfm_print_nested_cm/0.
:- dynamic user:cfm_print_nested_mc/0.
:- dynamic user:cfm_print_nested_mm/0.
:- dynamic user:cfm_compiled_ok/0.
:- dynamic user:cfm_meta_ok/0.
:- dynamic user:cfm_meta_share/0.
:- dynamic user:cfm_meta_distinct/0.
:- dynamic user:cfm_meta_bind/0.
:- dynamic user:cfm_meta_unify/0.
:- dynamic user:cfm_meta_count/0.
:- dynamic user:cfm_meta_nest/0.
:- dynamic user:cfm_meta_callvar/0.
:- dynamic user:cfm_nested_cc/0.
:- dynamic user:cfm_nested_cm/0.
:- dynamic user:cfm_nested_mc/0.
:- dynamic user:cfm_nested_mm/0.
:- dynamic user:cfm_fail_empty/0.
:- dynamic user:cfm_fail_retry/0.
:- dynamic user:cfm_after_bind/0.
:- dynamic user:cfm_around_retry/0.
:- dynamic user:cfm_agg_bag/0.
:- dynamic user:cfm_print_bagof_exist/0.
:- dynamic user:cfm_print_setof_exist/0.
:- dynamic user:cfm_print_bagof_witness/0.
:- dynamic user:cfm_print_setof_witness/0.
:- dynamic user:cfm_print_setof_ba/0.
:- dynamic user:cfm_print_setof_ab/0.
:- dynamic user:cfm_print_setof_many/0.
:- dynamic user:cfm_print_setof_compiled_ba/0.
:- dynamic user:cfm_print_setof_compiled_ab/0.
:- dynamic user:cfm_print_setof_compiled_many/0.
:- dynamic user:cfm_setof_ba_order/0.
:- dynamic user:cfm_setof_ab_order/0.
:- dynamic user:cfm_setof_many_order/0.
:- dynamic user:cfm_bagof_exist_ok/0.
:- dynamic user:cfm_bagof_exist_share/0.
:- dynamic user:cfm_bagof_exist_distinct/0.
:- dynamic user:cfm_bagof_exist_count/0.
:- dynamic user:cfm_bagof_exist_unify/0.
:- dynamic user:cfm_setof_exist_ok/0.
:- dynamic user:cfm_setof_exist_share/0.
:- dynamic user:cfm_setof_exist_distinct/0.
:- dynamic user:cfm_setof_exist_count/0.
:- dynamic user:cfm_setof_exist_unify/0.
:- dynamic user:cfm_bagof_witness_ok/0.
:- dynamic user:cfm_setof_witness_ok/0.
:- dynamic user:cfm_nested_identity/1.

user:cfm_link(A, B) :- A = B.
user:cfm_two(A, B) :- user:cfm_link(A, B).
user:cfm_two(A, B) :- user:cfm_link(A, B).
user:cfm_qq(X, X).
% Distinguishable non-ground rows. Clause order is part of the case:
% SWI 9.0.4 setof orders these answers by variable order, and the
% reverse clause order changes the ordered alpha-normalized list.
user:cfm_p_ba(_, b).
user:cfm_p_ba(_, a).
user:cfm_p_ab(_, a).
user:cfm_p_ab(_, b).
% Twelve rows cross FA9/FA10. Lexical FA names would put FA10 before FA2.
user:cfm_p_many(_, t11).
user:cfm_p_many(_, t10).
user:cfm_p_many(_, t09).
user:cfm_p_many(_, t08).
user:cfm_p_many(_, t07).
user:cfm_p_many(_, t06).
user:cfm_p_many(_, t05).
user:cfm_p_many(_, t04).
user:cfm_p_many(_, t03).
user:cfm_p_many(_, t02).
user:cfm_p_many(_, t01).
user:cfm_p_many(_, t00).
user:cfm_nest(f(X, g(X, Y), [X, Y])) :- user:cfm_two(X, Y).

user:cfm_print_compiled :-
    findall(X-Y, user:cfm_two(X, Y), L),
    write(L), nl.
user:cfm_print_meta :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    write(L), nl.
user:cfm_print_nest :-
    call(findall(T, user:cfm_nest(T), L)),
    write(L), nl.
user:cfm_print_retry :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    member(P-Q, L),
    write(P-Q), nl,
    fail.
user:cfm_print_retry.
user:cfm_print_after :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    write(shared), nl,
    P = bound,
    write(Q-R-S), nl.
user:cfm_print_nested_cc :-
    findall(L, ( between(1, 2, _), findall(X-Y, user:cfm_two(X, Y), L) ), Outer),
    write(Outer), nl.
user:cfm_print_nested_cm :-
    findall(L, ( between(1, 2, _), call(findall(X-Y, user:cfm_two(X, Y), L)) ), Outer),
    write(Outer), nl.
user:cfm_print_nested_mc :-
    call(findall(L, ( between(1, 2, _), findall(X-Y, user:cfm_two(X, Y), L) ), Outer)),
    write(Outer), nl.
user:cfm_print_nested_mm :-
    call(findall(L, ( between(1, 2, _), call(findall(X-Y, user:cfm_two(X, Y), L)) ), Outer)),
    write(Outer), nl.
% No-witness bagof/setof: every free variable is existential, so
% collect_witness_cells returns no cells and snapshot_row uses the
% fresh copy. Printed names are not identity; sharing is compared
% with SWI after mapping variables to == groups.
user:cfm_print_bagof_exist :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    write(L), nl.
user:cfm_print_setof_exist :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    write(L), nl.
user:cfm_print_bagof_witness :-
    user:cfm_qq(X, X),
    call(bagof(X, cfm_qq(X, Y), L)),
    write(L), nl,
    (   L = [Z], Z == Y
    ->  write(shared), nl
    ;   write(unshared), nl
    ).
user:cfm_print_setof_witness :-
    user:cfm_qq(X, X),
    call(setof(X, cfm_qq(X, Y), L)),
    write(L), nl,
    (   L = [Z], Z == Y
    ->  write(shared), nl
    ;   write(unshared), nl
    ).
% Ordered alpha-normalized lists are compared with SWI by the printer
% check: share_pattern keeps list order and numbers variables by first
% occurrence. Goals inside setof stay unqualified.
user:cfm_print_setof_ba :-
    call(setof(f(X, T), cfm_p_ba(X, T), L)),
    write(L), nl.
user:cfm_print_setof_ab :-
    call(setof(f(X, T), cfm_p_ab(X, T), L)),
    write(L), nl.
user:cfm_print_setof_many :-
    call(setof(f(X, T), cfm_p_many(X, T), L)),
    write(L), nl.
user:cfm_print_setof_compiled_ba :-
    setof(f(X, T), cfm_p_ba(X, T), L),
    write(L), nl.
user:cfm_print_setof_compiled_ab :-
    setof(f(X, T), cfm_p_ab(X, T), L),
    write(L), nl.
user:cfm_print_setof_compiled_many :-
    setof(f(X, T), cfm_p_many(X, T), L),
    write(L), nl.

user:cfm_compiled_ok :-
    findall(X-Y, user:cfm_two(X, Y), L),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_meta_ok :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_meta_share :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S.
user:cfm_meta_distinct :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-_, R-_],
    P \== R.
user:cfm_meta_bind :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P = bound,
    Q == bound,
    var(R), var(S),
    R \== P.
user:cfm_meta_unify :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P = left,
    R = right,
    P == left,
    Q == left,
    R == right,
    S == right,
    P \== R.
user:cfm_meta_count :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    length(L, 2).
user:cfm_meta_nest :-
    call(findall(T, user:cfm_nest(T), L)),
    L = [f(A, g(A2, B), [A3, B2]), f(C, g(C2, D), [C3, D2])],
    A == A2, A == A3, B == B2,
    C == C2, C == C3, D == D2,
    A \== C, B \== D,
    A = nest_a,
    A2 == nest_a, A3 == nest_a, B2 == B,
    var(C), var(D),
    C \== A.
user:cfm_meta_callvar :-
    Goal = findall(X-Y, user:cfm_two(X, Y), L),
    call(Goal),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_nested_cc :-
    findall(L, ( between(1, 2, _), findall(X-Y, user:cfm_two(X, Y), L) ), Outer),
    user:cfm_nested_identity(Outer).
user:cfm_nested_cm :-
    findall(L, ( between(1, 2, _), call(findall(X-Y, user:cfm_two(X, Y), L)) ), Outer),
    user:cfm_nested_identity(Outer).
user:cfm_nested_mc :-
    call(findall(L, ( between(1, 2, _), findall(X-Y, user:cfm_two(X, Y), L) ), Outer)),
    user:cfm_nested_identity(Outer).
user:cfm_nested_mm :-
    call(findall(L, ( between(1, 2, _), call(findall(X-Y, user:cfm_two(X, Y), L)) ), Outer)),
    user:cfm_nested_identity(Outer).
user:cfm_fail_empty :-
    call(findall(X-Y, ( user:cfm_two(X, Y), fail ), L)),
    L == [].
user:cfm_fail_retry :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    \+ ( member(A-_, L), A == none ),
    member(P-Q, L),
    P == Q.
user:cfm_after_bind :-
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P = bound,
    Q == bound,
    var(R),
    var(S).
user:cfm_around_retry :-
    between(1, 2, _),
    call(findall(X-Y, user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_agg_bag :-
    call(aggregate_all(bag(X-Y), user:cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_bagof_exist_ok :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_bagof_exist_share :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S.
user:cfm_bagof_exist_distinct :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-_, R-_],
    P \== R.
user:cfm_bagof_exist_count :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    length(L, 2).
user:cfm_bagof_exist_unify :-
    call(bagof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P = left,
    R = right,
    P == left, Q == left,
    R == right, S == right,
    P \== R.
user:cfm_setof_exist_ok :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S, P \== R.
user:cfm_setof_exist_share :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P == Q, R == S.
user:cfm_setof_exist_distinct :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-_, R-_],
    P \== R.
user:cfm_setof_exist_count :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    length(L, 2).
user:cfm_setof_exist_unify :-
    call(setof(X-Y, X^Y^cfm_two(X, Y), L)),
    L = [P-Q, R-S],
    P = left,
    R = right,
    P == left, Q == left,
    R == right, S == right,
    P \== R.
% Witnessed control that was already correct on the base: the named
% copy keeps the template variable identical to the witness. Freshening
% the template separately from the witness would make Z \== Y.
user:cfm_bagof_witness_ok :-
    user:cfm_qq(X, X),
    call(bagof(X, cfm_qq(X, Y), L)),
    L = [Z],
    Z == Y.
user:cfm_setof_witness_ok :-
    user:cfm_qq(X, X),
    call(setof(X, cfm_qq(X, Y), L)),
    L = [Z],
    Z == Y.
user:cfm_setof_ba_order :-
    call(setof(f(X, T), cfm_p_ba(X, T), L)),
    L = [f(A, a), f(B, b)],
    A \== B.
user:cfm_setof_ab_order :-
    call(setof(f(X, T), cfm_p_ab(X, T), L)),
    L = [f(A, b), f(B, a)],
    A \== B.
user:cfm_setof_many_order :-
    call(setof(f(X, T), cfm_p_many(X, T), L)),
    findall(T, member(f(_, T), L), Tags),
    Tags == [t00, t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11],
    findall(V, member(f(V, _), L), Vars),
    length(Vars, 12),
    sort(Vars, Unique),
    length(Unique, 12).

user:cfm_nested_identity(Outer) :-
    Outer = [L1, L2],
    L1 = [P-Q, R-S],
    L2 = [T-U, V-W],
    P == Q, R == S, T == U, V == W,
    P \== R, T \== V, P \== T, R \== V.

call_findall_preds([
    user:cfm_link/2, user:cfm_two/2, user:cfm_qq/2,
    user:cfm_p_ba/2, user:cfm_p_ab/2, user:cfm_p_many/2, user:cfm_nest/1,
    user:cfm_print_compiled/0, user:cfm_print_meta/0, user:cfm_print_nest/0,
    user:cfm_print_retry/0, user:cfm_print_after/0,
    user:cfm_print_nested_cc/0, user:cfm_print_nested_cm/0,
    user:cfm_print_nested_mc/0, user:cfm_print_nested_mm/0,
    user:cfm_print_bagof_exist/0, user:cfm_print_setof_exist/0,
    user:cfm_print_bagof_witness/0, user:cfm_print_setof_witness/0,
    user:cfm_print_setof_ba/0, user:cfm_print_setof_ab/0, user:cfm_print_setof_many/0,
    user:cfm_print_setof_compiled_ba/0, user:cfm_print_setof_compiled_ab/0,
    user:cfm_print_setof_compiled_many/0,
    user:cfm_setof_ba_order/0, user:cfm_setof_ab_order/0, user:cfm_setof_many_order/0,
    user:cfm_compiled_ok/0, user:cfm_meta_ok/0, user:cfm_meta_share/0,
    user:cfm_meta_distinct/0, user:cfm_meta_bind/0, user:cfm_meta_unify/0,
    user:cfm_meta_count/0, user:cfm_meta_nest/0, user:cfm_meta_callvar/0,
    user:cfm_nested_cc/0, user:cfm_nested_cm/0, user:cfm_nested_mc/0,
    user:cfm_nested_mm/0, user:cfm_fail_empty/0, user:cfm_fail_retry/0,
    user:cfm_after_bind/0, user:cfm_around_retry/0, user:cfm_agg_bag/0,
    user:cfm_bagof_exist_ok/0, user:cfm_bagof_exist_share/0,
    user:cfm_bagof_exist_distinct/0, user:cfm_bagof_exist_count/0,
    user:cfm_bagof_exist_unify/0,
    user:cfm_setof_exist_ok/0, user:cfm_setof_exist_share/0,
    user:cfm_setof_exist_distinct/0, user:cfm_setof_exist_count/0,
    user:cfm_setof_exist_unify/0,
    user:cfm_bagof_witness_ok/0, user:cfm_setof_witness_ok/0,
    user:cfm_nested_identity/1
]).

sel_callee_preds([cfm_link/2, cfm_two/2, cfm_qq/2, cfm_p_ba/2, cfm_p_ab/2, cfm_p_many/2, cfm_nest/1, cfm_nested_identity/1]).

sel_caller_preds([
    cfm_print_compiled/0, cfm_print_meta/0, cfm_print_nest/0,
    cfm_print_retry/0, cfm_print_after/0,
    cfm_print_nested_cc/0, cfm_print_nested_cm/0,
    cfm_print_nested_mc/0, cfm_print_nested_mm/0,
    cfm_print_bagof_exist/0, cfm_print_setof_exist/0,
    cfm_print_bagof_witness/0, cfm_print_setof_witness/0,
    cfm_print_setof_ba/0, cfm_print_setof_ab/0, cfm_print_setof_many/0,
    cfm_print_setof_compiled_ba/0, cfm_print_setof_compiled_ab/0,
    cfm_print_setof_compiled_many/0,
    cfm_setof_ba_order/0, cfm_setof_ab_order/0, cfm_setof_many_order/0,
    cfm_compiled_ok/0, cfm_meta_ok/0, cfm_meta_share/0,
    cfm_meta_distinct/0, cfm_meta_bind/0, cfm_meta_unify/0,
    cfm_meta_count/0, cfm_meta_nest/0, cfm_meta_callvar/0,
    cfm_nested_cc/0, cfm_nested_cm/0, cfm_nested_mc/0, cfm_nested_mm/0,
    cfm_fail_empty/0, cfm_fail_retry/0, cfm_after_bind/0,
    cfm_around_retry/0, cfm_agg_bag/0,
    cfm_bagof_exist_ok/0, cfm_bagof_exist_share/0,
    cfm_bagof_exist_distinct/0, cfm_bagof_exist_count/0,
    cfm_bagof_exist_unify/0,
    cfm_setof_exist_ok/0, cfm_setof_exist_share/0,
    cfm_setof_exist_distinct/0, cfm_setof_exist_count/0,
    cfm_setof_exist_unify/0,
    cfm_bagof_witness_ok/0, cfm_setof_witness_ok/0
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

mode_dir(interpreter, 'output/js_wam_call_findall_interpreter').
mode_dir(functions, 'output/js_wam_call_findall_functions').
mode_dir(mixed, 'output/js_wam_call_findall_mixed').
mode_dir(mixed(Callees), 'output/js_wam_call_findall_sel_callee') :-
    sel_callee_preds(Callees).
mode_dir(mixed(Callers), 'output/js_wam_call_findall_sel_caller') :-
    sel_caller_preds(Callers).

printers([
    cfm_print_compiled, cfm_print_meta, cfm_print_nest,
    cfm_print_retry, cfm_print_after,
    cfm_print_nested_cc, cfm_print_nested_cm,
    cfm_print_nested_mc, cfm_print_nested_mm,
    cfm_print_bagof_exist, cfm_print_setof_exist,
    cfm_print_bagof_witness, cfm_print_setof_witness,
    cfm_print_setof_ba, cfm_print_setof_ab, cfm_print_setof_many,
    cfm_print_setof_compiled_ba, cfm_print_setof_compiled_ab,
    cfm_print_setof_compiled_many
]).

bool_queries([
    cfm_compiled_ok, cfm_meta_ok, cfm_meta_share, cfm_meta_distinct,
    cfm_meta_bind, cfm_meta_unify, cfm_meta_count, cfm_meta_nest,
    cfm_meta_callvar, cfm_nested_cc, cfm_nested_cm, cfm_nested_mc,
    cfm_nested_mm, cfm_fail_empty, cfm_fail_retry, cfm_after_bind,
    cfm_around_retry, cfm_agg_bag,
    cfm_bagof_exist_ok, cfm_bagof_exist_share, cfm_bagof_exist_distinct,
    cfm_bagof_exist_count, cfm_bagof_exist_unify,
    cfm_setof_exist_ok, cfm_setof_exist_share, cfm_setof_exist_distinct,
    cfm_setof_exist_count, cfm_setof_exist_unify,
    cfm_bagof_witness_ok, cfm_setof_witness_ok,
    cfm_setof_ba_order, cfm_setof_ab_order, cfm_setof_many_order
]).

setup_call_findall :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             compile_mode(Mode, Dir)
           )).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    call_findall_preds(Preds),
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

explain_pred(PI, Decision) :-
    compile_predicate_to_wam_text(PI, [], Wam),
    wam_javascript_explain_lower(PI, Wam, Decision).

report_mode(Mode) :-
    generated_program(Mode, Text),
    mode_lowers_link(Mode, ExpectLink),
    (   dispatch_lowered(Text, 'cfm_link/2') -> LinkSel = lowered ; LinkSel = interpreter ),
    (   dispatch_lowered(Text, 'cfm_two/2') -> TwoSel = lowered ; TwoSel = interpreter ),
    (   dispatch_lowered(Text, 'cfm_print_meta/0') -> MetaSel = lowered ; MetaSel = interpreter ),
    (   dispatch_lowered(Text, 'cfm_print_compiled/0') -> CompSel = lowered ; CompSel = interpreter ),
    printers(Preds),
    findall(Pred-Count,
            ( member(Pred, Preds),
              swi_printer_records(Pred, Recs),
              length(Recs, Count)
            ),
            Counts),
    format('call-findall mode ~w lowering cfm_link=~w cfm_two=~w cfm_print_meta=~w cfm_print_compiled=~w answers ~w~n',
           [Mode, LinkSel, TwoSel, MetaSel, CompSel, Counts]),
    assertion(TwoSel == interpreter),
    assertion(MetaSel == interpreter),
    assertion(CompSel == interpreter),
    (   ExpectLink == true
    ->  assertion(LinkSel == lowered)
    ;   assertion(LinkSel == interpreter)
    ).

test_wam_javascript_call_findall_fresh :-
    run_tests(js_wam_call_findall_fresh).

:- begin_tests(js_wam_call_findall_fresh).

test(cfm_two_is_not_first_solution_lowered) :-
    compile_predicate_to_wam_text(user:cfm_two/2, [], Wam),
    assertion(\+ wam_javascript_lowerable(user:cfm_two/2, Wam, _)),
    explain_pred(user:cfm_two/2, TwoDec),
    assertion(TwoDec = fallback(_)),
    explain_pred(user:cfm_link/2, LinkDec),
    assertion(LinkDec = lower(_)).

test(compile_all_modes, [setup(setup_call_findall)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( mode_dir(Mode, Dir),
             directory_file_path(Dir, 'js/generated_program.js', Path),
             assertion(exists_file(Path))
           )).

test(lowering_selection_and_answer_counts, [setup(setup_call_findall)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), report_mode(Mode)).

test(printers_match_swi_sharing, [setup(setup_call_findall)]) :-
    emit_modes(Modes),
    printers(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_printer_mode(Mode, Pred))).

test(boolean_identity_probes_match_swi, [setup(setup_call_findall)]) :-
    emit_modes(Modes),
    bool_queries(Preds),
    forall(member(Mode, Modes),
           forall(member(Pred, Preds),
                  check_bool_mode(Mode, Pred))).

test(swi_expected_identity) :-
    assertion(once(user:cfm_compiled_ok)),
    assertion(once(user:cfm_meta_ok)),
    assertion(once(user:cfm_meta_share)),
    assertion(once(user:cfm_meta_distinct)),
    assertion(once(user:cfm_meta_bind)),
    assertion(once(user:cfm_meta_unify)),
    assertion(once(user:cfm_meta_count)),
    assertion(once(user:cfm_meta_nest)),
    assertion(once(user:cfm_meta_callvar)),
    assertion(once(user:cfm_nested_cc)),
    assertion(once(user:cfm_nested_cm)),
    assertion(once(user:cfm_nested_mc)),
    assertion(once(user:cfm_nested_mm)),
    assertion(once(user:cfm_fail_empty)),
    assertion(once(user:cfm_fail_retry)),
    assertion(once(user:cfm_after_bind)),
    assertion(once(user:cfm_around_retry)),
    assertion(once(user:cfm_agg_bag)),
    assertion(once(user:cfm_bagof_exist_ok)),
    assertion(once(user:cfm_bagof_exist_share)),
    assertion(once(user:cfm_bagof_exist_distinct)),
    assertion(once(user:cfm_bagof_exist_count)),
    assertion(once(user:cfm_bagof_exist_unify)),
    assertion(once(user:cfm_setof_exist_ok)),
    assertion(once(user:cfm_setof_exist_share)),
    assertion(once(user:cfm_setof_exist_distinct)),
    assertion(once(user:cfm_setof_exist_count)),
    assertion(once(user:cfm_setof_exist_unify)),
    assertion(once(user:cfm_bagof_witness_ok)),
    assertion(once(user:cfm_setof_witness_ok)),
    assertion(once(user:cfm_setof_ba_order)),
    assertion(once(user:cfm_setof_ab_order)),
    assertion(once(user:cfm_setof_many_order)),
    once(( swi_printer_records(cfm_print_meta, MetaLines),
           length(MetaLines, 1)
         )).

:- end_tests(js_wam_call_findall_fresh).

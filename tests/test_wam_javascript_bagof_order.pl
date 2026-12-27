% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Ordered bagof/3 and setof/3 witness-group answers for the JavaScript
% WAM interpreter, compared with SWI-Prolog. Groups must follow Prolog
% standard order of the free-variable witnesses. Answers inside a
% bagof/3 group keep encounter order and duplicates; setof/3 sorts and
% deduplicates inside each group.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_bagof_order.pl

:- module(test_wam_javascript_bagof_order, [test_wam_javascript_bagof_order/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic user:bo_n/2.
:- dynamic user:bo_age/2.
:- dynamic user:bo_w/2.
:- dynamic user:bo_c/2.
:- dynamic user:bo_p/3.
:- dynamic user:bo_t/4.
:- dynamic user:bo_u/2.
:- dynamic user:bo_m/2.
:- dynamic user:bo_rep/2.
:- dynamic user:bo_item/1.
:- dynamic user:bo_q/2.
:- dynamic user:bo_cnt/2.
:- dynamic user:bo_print_num_bag/0.
:- dynamic user:bo_print_num_set/0.
:- dynamic user:bo_print_age_bag/0.
:- dynamic user:bo_print_age_set/0.
:- dynamic user:bo_print_w_bag/0.
:- dynamic user:bo_print_w_set/0.
:- dynamic user:bo_print_comp_bag/0.
:- dynamic user:bo_print_comp_set/0.
:- dynamic user:bo_print_multi_bag/0.
:- dynamic user:bo_print_multi_set/0.
:- dynamic user:bo_print_triple_bag/0.
:- dynamic user:bo_print_unbound_q/0.
:- dynamic user:bo_print_unbound_mix_bag/0.
:- dynamic user:bo_print_unbound_mix_set/0.
:- dynamic user:bo_print_rep_bag/0.
:- dynamic user:bo_print_rep_set/0.
:- dynamic user:bo_print_bt_bag/0.
:- dynamic user:bo_print_bt_set/0.
:- dynamic user:bo_print_nest_bag/0.
:- dynamic user:bo_print_nest_set/0.
:- dynamic user:bo_print_find_first/0.
:- dynamic user:bo_print_count_bag/0.

order_preds([
    user:bo_n/2, user:bo_age/2, user:bo_w/2, user:bo_c/2, user:bo_p/3,
    user:bo_t/4, user:bo_u/2, user:bo_m/2, user:bo_rep/2, user:bo_item/1, user:bo_q/2,
    user:bo_cnt/2,
    user:bo_print_num_bag/0, user:bo_print_num_set/0,
    user:bo_print_age_bag/0, user:bo_print_age_set/0,
    user:bo_print_w_bag/0, user:bo_print_w_set/0,
    user:bo_print_comp_bag/0, user:bo_print_comp_set/0,
    user:bo_print_multi_bag/0, user:bo_print_multi_set/0,
    user:bo_print_triple_bag/0,
    user:bo_print_unbound_q/0, user:bo_print_unbound_mix_bag/0,
    user:bo_print_unbound_mix_set/0,
    user:bo_print_rep_bag/0, user:bo_print_rep_set/0,
    user:bo_print_bt_bag/0, user:bo_print_bt_set/0,
    user:bo_print_nest_bag/0, user:bo_print_nest_set/0,
    user:bo_print_find_first/0, user:bo_print_count_bag/0
]).

install_order_program :-
    maplist(retractall,
            [ user:bo_n(_, _), user:bo_age(_, _), user:bo_w(_, _),
              user:bo_c(_, _), user:bo_p(_, _, _), user:bo_t(_, _, _, _), user:bo_u(_, _),
              user:bo_m(_, _), user:bo_rep(_, _), user:bo_item(_),
              user:bo_q(_, _), user:bo_cnt(_, _),
              user:bo_print_num_bag, user:bo_print_num_set,
              user:bo_print_age_bag, user:bo_print_age_set,
              user:bo_print_w_bag, user:bo_print_w_set,
              user:bo_print_comp_bag, user:bo_print_comp_set,
              user:bo_print_multi_bag, user:bo_print_multi_set,
              user:bo_print_triple_bag,
              user:bo_print_unbound_q, user:bo_print_unbound_mix_bag,
              user:bo_print_unbound_mix_set,
              user:bo_print_rep_bag, user:bo_print_rep_set,
              user:bo_print_bt_bag, user:bo_print_bt_set,
              user:bo_print_nest_bag, user:bo_print_nest_set,
              user:bo_print_find_first, user:bo_print_count_bag
            ]),
    % Encounter order is 10, then 2, then -3, then 2.5. Prolog numeric
    % order is -3, 2, 2.5, 10. Lexicographic string order would put
    % "10" before "2".
    assertz(user:bo_n(10, a)),
    assertz(user:bo_n(2, b)),
    assertz(user:bo_n(-3, c)),
    assertz(user:bo_n(2.5, d)),
    assertz(user:bo_n(2, e)),
    assertz(user:bo_age(carol, 30)),
    assertz(user:bo_age(alice, 30)),
    assertz(user:bo_age(bob, 25)),
    assertz(user:bo_age(alice, 30)),
    assertz(user:bo_w(k2, b)),
    assertz(user:bo_w(k1, c)),
    assertz(user:bo_w(k1, a)),
    assertz(user:bo_c(h, 5)),
    assertz(user:bo_c(f(b), 1)),
    assertz(user:bo_c(g(a), 2)),
    assertz(user:bo_c(f(a), 3)),
    assertz(user:bo_c(f(a, b), 4)),
    assertz(user:bo_c(f(g(a)), 6)),
    assertz(user:bo_p(b, 2, x)),
    assertz(user:bo_p(a, 1, y)),
    assertz(user:bo_p(a, 2, z)),
    assertz(user:bo_p(b, 1, w)),
    assertz(user:bo_t(c, 2, z, 1)),
    assertz(user:bo_t(a, 1, x, 2)),
    assertz(user:bo_t(a, 2, y, 3)),
    assertz(user:bo_t(b, 1, w, 4)),
    assertz(user:bo_u(1, _)),
    assertz(user:bo_u(2, _)),
    assertz(user:bo_u(3, _)),
    assertz(user:bo_m(a, 1)),
    assertz(user:bo_m(_, 2)),
    assertz(user:bo_m(b, 3)),
    assertz(user:bo_rep(k, 3)),
    assertz(user:bo_rep(j, 2)),
    assertz(user:bo_rep(k, 1)),
    assertz(user:bo_rep(k, 3)),
    assertz(user:bo_item(a)),
    assertz(user:bo_item(b)),
    assertz(user:bo_item(c)),
    assertz(user:bo_q(a, 2)),
    assertz(user:bo_q(b, 1)),
    assertz(user:bo_q(c, 2)),
    assertz(user:bo_cnt(a, 7)),
    assertz(user:bo_cnt(a, 8)),
    assertz(user:bo_cnt(b, 7)),
    assertz(user:bo_cnt(c, 8)),
    assertz(user:bo_cnt(c, 9)),
    assertz((user:bo_print_num_bag :-
        bagof(X, user:bo_n(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_num_bag),
    assertz((user:bo_print_num_set :-
        setof(X, user:bo_n(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_num_set),
    assertz((user:bo_print_age_bag :-
        bagof(C, user:bo_age(N, C), L), write(N-L), nl, fail)),
    assertz(user:bo_print_age_bag),
    assertz((user:bo_print_age_set :-
        setof(C, user:bo_age(N, C), L), write(N-L), nl, fail)),
    assertz(user:bo_print_age_set),
    assertz((user:bo_print_w_bag :-
        bagof(X, user:bo_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_w_bag),
    assertz((user:bo_print_w_set :-
        setof(X, user:bo_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_w_set),
    assertz((user:bo_print_comp_bag :-
        bagof(X, user:bo_c(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_comp_bag),
    assertz((user:bo_print_comp_set :-
        setof(X, user:bo_c(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_comp_set),
    assertz((user:bo_print_multi_bag :-
        bagof(X, user:bo_p(A, B, X), L), write(A-B-L), nl, fail)),
    assertz(user:bo_print_multi_bag),
    assertz((user:bo_print_multi_set :-
        setof(X, user:bo_p(A, B, X), L), write(A-B-L), nl, fail)),
    assertz(user:bo_print_multi_set),
    assertz((user:bo_print_triple_bag :-
        bagof(N, user:bo_t(A, B, C, N), L), write(A-B-C-L), nl, fail)),
    assertz(user:bo_print_triple_bag),
    % Distinct unbound witnesses are variants, so SWI makes one group.
    assertz((user:bo_print_unbound_q :-
        bagof(N, user:bo_u(N, W), L),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:bo_print_unbound_q),
    assertz((user:bo_print_unbound_mix_bag :-
        bagof(X, user:bo_m(W, X), L),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:bo_print_unbound_mix_bag),
    assertz((user:bo_print_unbound_mix_set :-
        setof(X, user:bo_m(W, X), L),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:bo_print_unbound_mix_set),
    assertz((user:bo_print_rep_bag :-
        bagof(V, user:bo_rep(K, V), L), write(K-L), nl, fail)),
    assertz(user:bo_print_rep_bag),
    assertz((user:bo_print_rep_set :-
        setof(V, user:bo_rep(K, V), L), write(K-L), nl, fail)),
    assertz(user:bo_print_rep_set),
    assertz((user:bo_print_bt_bag :-
        bagof(X, user:bo_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_bt_bag),
    assertz((user:bo_print_bt_set :-
        setof(X, user:bo_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:bo_print_bt_set),
    assertz((user:bo_print_nest_bag :-
        bagof(X, ( user:bo_item(X), bagof(Y, user:bo_q(X, Y), _) ), L),
        write(L), nl, fail)),
    assertz(user:bo_print_nest_bag),
    assertz((user:bo_print_nest_set :-
        setof(X, ( user:bo_item(X), setof(Y, user:bo_q(X, Y), _) ), L),
        write(L), nl, fail)),
    assertz(user:bo_print_nest_set),
    assertz((user:bo_print_find_first :-
        bagof(X, ( user:bo_item(X), findall(Y, user:bo_q(X, Y), K) ), L),
        write(K-L), nl)),
    assertz((user:bo_print_count_bag :-
        bagof(X, ( user:bo_item(X), aggregate_all(count, user:bo_cnt(X, _), K) ), L),
        write(K-L), nl, fail)),
    assertz(user:bo_print_count_bag).

run_node(Dir, Key, Exit, Out) :-
    directory_file_path(Dir, 'js', JsDir),
    process_create(path(node), ['generated_program.js', Key],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    atomics_to_string([Stdout, Stderr], Out).

answer_lines(Text, Lines) :-
    split_string(Text, "\n", " \t\r", Lines0),
    exclude([L]>>(L == "" ; L == "true" ; L == "false"), Lines0, Lines1),
    exclude(is_reg_dump, Lines1, Lines).

is_reg_dump(Line) :-
    split_string(Line, " ", "", [Reg|_]),
    string_concat("A", _, Reg),
    sub_string(Line, _, _, _, " = ").

swi_printer_stdout(Pred, Stdout) :-
    with_output_to(string(Stdout),
        (   call(user:Pred)
        ->  true
        ;   true
        )).

compile_order_project(Dir) :-
    make_directory_path(Dir),
    order_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(interpreter)], Dir).

parse_answer_terms([], []).
parse_answer_terms([Line|Lines], [Term|Terms]) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, []),
    parse_answer_terms(Lines, Terms).

check_printer(Pred) :-
    swi_printer_stdout(Pred, SwiOut),
    answer_lines(SwiOut, SwiLines),
    parse_answer_terms(SwiLines, SwiTerms),
    Dir = 'output/js_wam_bagof_order',
    compile_order_project(Dir),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, KeyStr, Exit, JsOut),
    answer_lines(JsOut, JsLines),
    parse_answer_terms(JsLines, JsTerms),
    assertion(JsTerms == SwiTerms),
    assertion(Exit =:= 0).

test_wam_javascript_bagof_order :-
    run_tests(js_wam_bagof_order).

:- begin_tests(js_wam_bagof_order).

test(numeric_witness_order, [setup(install_order_program)]) :-
    check_printer(bo_print_num_bag),
    check_printer(bo_print_num_set),
    swi_printer_stdout(bo_print_num_bag, SwiOut),
    answer_lines(SwiOut, Lines),
    assertion(Lines == ["-3-[c]", "2-[b,e]", "2.5-[d]", "10-[a]"]).

test(atom_witness_order, [setup(install_order_program)]) :-
    check_printer(bo_print_age_bag),
    check_printer(bo_print_age_set),
    check_printer(bo_print_w_bag),
    check_printer(bo_print_w_set),
    swi_printer_stdout(bo_print_age_bag, AgeOut),
    answer_lines(AgeOut, AgeLines),
    assertion(AgeLines == ["alice-[30,30]", "bob-[25]", "carol-[30]"]),
    swi_printer_stdout(bo_print_w_bag, WOut),
    answer_lines(WOut, WLines),
    assertion(WLines == ["k1-[c,a]", "k2-[b]"]).

test(compound_witness_order, [setup(install_order_program)]) :-
    check_printer(bo_print_comp_bag),
    check_printer(bo_print_comp_set),
    swi_printer_stdout(bo_print_comp_bag, Out),
    answer_lines(Out, Lines),
    assertion(Lines == ["h-[5]", "f(a)-[3]", "f(b)-[1]", "f(g(a))-[6]",
                        "g(a)-[2]", "f(a,b)-[4]"]).

test(multi_free_witness_order, [setup(install_order_program)]) :-
    check_printer(bo_print_multi_bag),
    check_printer(bo_print_multi_set),
    check_printer(bo_print_triple_bag),
    swi_printer_stdout(bo_print_multi_bag, Out),
    answer_lines(Out, Lines),
    assertion(Lines == ["a-1-[y]", "a-2-[z]", "b-1-[w]", "b-2-[x]"]),
    swi_printer_stdout(bo_print_triple_bag, TripleOut),
    answer_lines(TripleOut, TripleLines),
    assertion(TripleLines == ["a-1-x-[2]", "a-2-y-[3]", "b-1-w-[4]", "c-2-z-[1]"]).

test(unbound_witness_matches_swi, [setup(install_order_program)]) :-
    check_printer(bo_print_unbound_q),
    check_printer(bo_print_unbound_mix_bag),
    check_printer(bo_print_unbound_mix_set),
    swi_printer_stdout(bo_print_unbound_q, QOut),
    answer_lines(QOut, QLines),
    assertion(QLines == ["var-[1,2,3]"]),
    swi_printer_stdout(bo_print_unbound_mix_bag, MixOut),
    answer_lines(MixOut, MixLines),
    assertion(MixLines == ["var-[2]", "a-[1]", "b-[3]"]).

test(repeated_witness_preserves_bagof_answers, [setup(install_order_program)]) :-
    check_printer(bo_print_rep_bag),
    check_printer(bo_print_rep_set),
    swi_printer_stdout(bo_print_rep_bag, BagOut),
    answer_lines(BagOut, BagLines),
    assertion(BagLines == ["j-[2]", "k-[3,1,3]"]),
    swi_printer_stdout(bo_print_rep_set, SetOut),
    answer_lines(SetOut, SetLines),
    assertion(SetLines == ["j-[2]", "k-[1,3]"]).

test(backtrack_nested_and_find_first, [setup(install_order_program)]) :-
    check_printer(bo_print_bt_bag),
    check_printer(bo_print_bt_set),
    check_printer(bo_print_nest_bag),
    check_printer(bo_print_nest_set),
    check_printer(bo_print_find_first),
    check_printer(bo_print_count_bag),
    swi_printer_stdout(bo_print_find_first, FirstOut),
    answer_lines(FirstOut, FirstLines),
    assertion(FirstLines == ["[1]-[b]"]),
    swi_printer_stdout(bo_print_nest_bag, NestOut),
    answer_lines(NestOut, NestLines),
    assertion(NestLines == ["[b]", "[a,c]"]),
    swi_printer_stdout(bo_print_count_bag, CountOut),
    answer_lines(CountOut, CountLines),
    assertion(CountLines == ["1-[b]", "2-[a,c]"]).

:- end_tests(js_wam_bagof_order).

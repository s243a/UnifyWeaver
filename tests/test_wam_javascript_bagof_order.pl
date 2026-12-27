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
:- dynamic user:bo_nf/2.
:- dynamic user:bo_fn/2.
:- dynamic user:bo_repw/2.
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
:- dynamic user:bo_print_nf_bag/0.
:- dynamic user:bo_print_fn_bag/0.
:- dynamic user:bo_print_nf_set/0.
:- dynamic user:bo_print_fn_set/0.
:- dynamic user:bo_print_setof_int_float/0.
:- dynamic user:bo_print_bagof_int_float/0.
:- dynamic user:bo_print_repw_bag/0.
:- dynamic user:bo_print_repw_set/0.
:- dynamic user:bo_print_caret_bag/0.
:- dynamic user:bo_print_caret_set/0.
:- dynamic user:bo_type_tag/2.
:- dynamic user:bo_write_typed/1.

order_preds([
    user:bo_n/2, user:bo_age/2, user:bo_w/2, user:bo_c/2, user:bo_p/3,
    user:bo_t/4, user:bo_u/2, user:bo_m/2, user:bo_rep/2, user:bo_item/1, user:bo_q/2,
    user:bo_cnt/2, user:bo_nf/2, user:bo_fn/2, user:bo_repw/2,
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
    user:bo_print_find_first/0, user:bo_print_count_bag/0,
    user:bo_print_nf_bag/0, user:bo_print_fn_bag/0,
    user:bo_print_nf_set/0, user:bo_print_fn_set/0,
    user:bo_print_setof_int_float/0, user:bo_print_bagof_int_float/0,
    user:bo_print_repw_bag/0, user:bo_print_repw_set/0,
    user:bo_print_caret_bag/0, user:bo_print_caret_set/0,
    user:bo_type_tag/2, user:bo_write_typed/1
]).

install_order_program :-
    maplist(retractall,
            [ user:bo_n(_, _), user:bo_age(_, _), user:bo_w(_, _),
              user:bo_c(_, _), user:bo_p(_, _, _), user:bo_t(_, _, _, _), user:bo_u(_, _),
              user:bo_m(_, _), user:bo_rep(_, _), user:bo_item(_),
              user:bo_q(_, _), user:bo_cnt(_, _),
              user:bo_nf(_, _), user:bo_fn(_, _), user:bo_repw(_, _),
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
              user:bo_print_find_first, user:bo_print_count_bag,
              user:bo_print_nf_bag, user:bo_print_fn_bag,
              user:bo_print_nf_set, user:bo_print_fn_set,
              user:bo_print_setof_int_float, user:bo_print_bagof_int_float,
              user:bo_print_repw_bag, user:bo_print_repw_set,
              user:bo_print_caret_bag, user:bo_print_caret_set,
              user:bo_type_tag(_, _), user:bo_write_typed(_)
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
    assertz(user:bo_print_count_bag),
    % write/1 prints 2 and 2.0 alike, so these printers tag the type.
    % Encounter order 2 then 2.0, and 2.0 then 2. SWI groups the float
    % first: compare(2, 2.0) = >.
    assertz(user:bo_nf(2, a)),
    assertz(user:bo_nf(2.0, b)),
    assertz(user:bo_fn(2.0, b)),
    assertz(user:bo_fn(2, a)),
    assertz((user:bo_type_tag(K, int) :- integer(K))),
    assertz((user:bo_type_tag(K, float) :- float(K))),
    assertz((user:bo_write_typed(L) :-
        findall(Tag, ( member(X, L), user:bo_type_tag(X, Tag) ), Tags),
        write(Tags))),
    assertz((user:bo_print_nf_bag :-
        bagof(X, user:bo_nf(K, X), L),
        user:bo_type_tag(K, Tag),
        write(Tag-L), nl, fail)),
    assertz(user:bo_print_nf_bag),
    assertz((user:bo_print_fn_bag :-
        bagof(X, user:bo_fn(K, X), L),
        user:bo_type_tag(K, Tag),
        write(Tag-L), nl, fail)),
    assertz(user:bo_print_fn_bag),
    assertz((user:bo_print_nf_set :-
        setof(X, user:bo_nf(K, X), L),
        user:bo_type_tag(K, Tag),
        write(Tag-L), nl, fail)),
    assertz(user:bo_print_nf_set),
    assertz((user:bo_print_fn_set :-
        setof(X, user:bo_fn(K, X), L),
        user:bo_type_tag(K, Tag),
        write(Tag-L), nl, fail)),
    assertz(user:bo_print_fn_set),
    assertz((user:bo_print_setof_int_float :-
        setof(X, member(X, [2, 2.0, 2, 2.0]), L),
        user:bo_write_typed(L), nl)),
    assertz((user:bo_print_bagof_int_float :-
        bagof(X, member(X, [2, 2.0, 2]), L),
        user:bo_write_typed(L), nl)),
    % K occurs twice in the goal and is still one witness. bagof keeps
    % encounter order and duplicates inside the group.
    assertz(user:bo_repw(k, 3)),
    assertz(user:bo_repw(j, 2)),
    assertz(user:bo_repw(k, 1)),
    assertz(user:bo_repw(k, 3)),
    assertz((user:bo_print_repw_bag :-
        bagof(V, ( user:bo_repw(K, V), K = K ), L), write(K-L), nl, fail)),
    assertz(user:bo_print_repw_bag),
    assertz((user:bo_print_repw_set :-
        setof(V, ( user:bo_repw(K, V), K = K ), L), write(K-L), nl, fail)),
    assertz(user:bo_print_repw_set),
    % A is existential, so groups follow the remaining witness B.
    assertz((user:bo_print_caret_bag :-
        bagof(X, A^(user:bo_p(A, B, X)), L), write(B-L), nl, fail)),
    assertz(user:bo_print_caret_bag),
    assertz((user:bo_print_caret_set :-
        setof(X, A^(user:bo_p(A, B, X)), L), write(B-L), nl, fail)),
    assertz(user:bo_print_caret_set).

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

test(int_float_witnesses_and_setof, [setup(install_order_program)]) :-
    check_printer(bo_print_nf_bag),
    check_printer(bo_print_fn_bag),
    check_printer(bo_print_nf_set),
    check_printer(bo_print_fn_set),
    check_printer(bo_print_setof_int_float),
    check_printer(bo_print_bagof_int_float),
    swi_printer_stdout(bo_print_nf_bag, NfOut),
    answer_lines(NfOut, NfLines),
    assertion(NfLines == ["float-[b]", "int-[a]"]),
    swi_printer_stdout(bo_print_fn_bag, FnOut),
    answer_lines(FnOut, FnLines),
    assertion(FnLines == ["float-[b]", "int-[a]"]),
    swi_printer_stdout(bo_print_setof_int_float, SetOut),
    answer_lines(SetOut, SetLines),
    assertion(SetLines == ["[float,int]"]),
    swi_printer_stdout(bo_print_bagof_int_float, BagOut),
    answer_lines(BagOut, BagLines),
    assertion(BagLines == ["[int,float,int]"]).

test(repeated_witness_and_caret, [setup(install_order_program)]) :-
    check_printer(bo_print_repw_bag),
    check_printer(bo_print_repw_set),
    check_printer(bo_print_caret_bag),
    check_printer(bo_print_caret_set),
    swi_printer_stdout(bo_print_repw_bag, RepOut),
    answer_lines(RepOut, RepLines),
    assertion(RepLines == ["j-[2]", "k-[3,1,3]"]),
    swi_printer_stdout(bo_print_caret_bag, CareOut),
    answer_lines(CareOut, CareLines),
    assertion(CareLines == ["1-[y,w]", "2-[x,z]"]).

test(called_two_witness_order, [setup(install_order_program)]) :-
    Dir = 'output/js_wam_bagof_order',
    compile_order_project(Dir),
    called_runtime_lines(Dir, bagof, BagLines),
    called_runtime_lines(Dir, setof, SetLines),
    assertion(BagLines == ["a-1-[y]", "a-2-[z]", "b-1-[w]", "b-2-[x]"]),
    assertion(SetLines == ["a-1-[y]", "a-2-[z]", "b-1-[w]", "b-2-[x]"]),
    swi_called_two_witness(SwiLines),
    assertion(SwiLines == BagLines).

swi_called_two_witness(Lines) :-
    findall(Line,
            ( bagof(X, member(A-B-X, [b-2-x, a-1-y, a-2-z, b-1-w]), L),
              format(string(Line), '~w-~w-~w', [A, B, L])
            ),
            Lines).

called_runtime_lines(Dir, Kind, Lines) :-
    directory_file_path(Dir, 'js', JsDir),
    directory_file_path(JsDir, 'called_bagof_order.js', Script),
    write_called_bagof_script(Script),
    atom_string(Kind, KindStr),
    process_create(path(node), ['called_bagof_order.js', KindStr],
        [cwd(JsDir), stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, Stdout),
    read_string(E, _, Stderr),
    close(O), close(E),
    process_wait(Pid, exit(Exit)),
    assertion(Exit =:= 0),
    assertion(Stderr == ""),
    answer_lines(Stdout, Lines).

write_called_bagof_script(Script) :-
    setup_call_cleanup(
        open(Script, write, Out),
        write(Out,
'const path = require("path");
const runtime = require(path.join(__dirname, "wam_runtime.js"));
const Runtime = runtime.Runtime;
const I = runtime.I;
const kind = process.argv[2];
const intern = Runtime.new_intern_table([]);
const program = {
  instructions: [null, I.BuiltinCall(kind, 3), I.Proceed()],
  labels: {},
  intern_table: intern,
  fact_sources: {},
  inline_facts: {},
  indexed_atom_fact2: {},
  foreign_handlers: {}
};
Runtime.resolve_program(program);
const state = Runtime.new_state();
const parsed = Runtime.parse_term_with_vars(
  program,
  kind + "(X, member(-(A, -(B, X)), [-(b, -(2, x)), -(a, -(1, y)), -(a, -(2, z)), -(b, -(1, w))]), L)",
  state
);
if (parsed === null) {
  process.stderr.write("parse failed\\n");
  process.exit(1);
}
Runtime.put_reg(state, 1, parsed.term.args[0]);
Runtime.put_reg(state, 2, parsed.term.args[1]);
Runtime.put_reg(state, 3, parsed.term.args[2]);
state.pc = 1;
Runtime.collect_run(program, state, function (s) {
  process.stdout.write(
    Runtime.term_to_string(program, s, parsed.vars.A) + "-" +
    Runtime.term_to_string(program, s, parsed.vars.B) + "-" +
    Runtime.term_to_string(program, s, parsed.vars.L) + "\\n"
  );
});
'),
        close(Out)).

:- end_tests(js_wam_bagof_order).

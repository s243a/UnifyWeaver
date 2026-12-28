% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% JavaScript WAM call/1 redo: complete ordered answer lists compared
% with SWI-Prolog. Meta-called bagof/3 and setof/3 must yield every
% witness group, in Prolog standard order, with bagof encounter order
% and duplicates preserved. Ordinary nondeterministic call/1, nested
% findall/3, local cuts, and caller choice points after retry are
% covered in interpreter, functions, and mixed emit modes.
%
%   swipl -q -g run_tests -t halt tests/test_wam_javascript_call_redo.pl

:- module(test_wam_javascript_call_redo, [test_wam_javascript_call_redo/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_javascript_target',
              [write_wam_javascript_project/3]).

:- dynamic user:cr_w/2.
:- dynamic user:cr_p/3.
:- dynamic user:cr_nf/2.
:- dynamic user:cr_rep/2.
:- dynamic user:cr_u/2.
:- dynamic user:cr_m/2.
:- dynamic user:cr_c/2.
:- dynamic user:cr_item/1.
:- dynamic user:cr_q/2.
:- dynamic user:cr_nd/1.
:- dynamic user:cr_d/1.
:- dynamic user:cr_type_tag/2.
:- dynamic user:cr_write_typed/1.
:- dynamic user:cr_print_direct_bag/0.
:- dynamic user:cr_print_call_bag/0.
:- dynamic user:cr_print_call_set/0.
:- dynamic user:cr_print_call_multi/0.
:- dynamic user:cr_print_call_rep/0.
:- dynamic user:cr_print_call_nf/0.
:- dynamic user:cr_print_call_caret/0.
:- dynamic user:cr_print_call_unbound/0.
:- dynamic user:cr_print_call_mixu/0.
:- dynamic user:cr_print_call_comp/0.
:- dynamic user:cr_print_call_bag_dup/0.
:- dynamic user:cr_print_call_set_dup/0.
:- dynamic user:cr_print_call_member/0.
:- dynamic user:cr_print_call_member_ground/0.
:- dynamic user:cr_print_call_nd/0.
:- dynamic user:cr_print_call_mod/0.
:- dynamic user:cr_print_call_disj/0.
:- dynamic user:cr_print_var_goal/0.
:- dynamic user:cr_print_call_findall/0.
:- dynamic user:cr_print_findall_call_nd/0.
:- dynamic user:cr_print_findall_call_member/0.
:- dynamic user:cr_print_nest_findall/0.
:- dynamic user:cr_print_call_nest_bag/0.
:- dynamic user:cr_print_call_nest_set/0.
:- dynamic user:cr_print_called_nest_bag/0.
:- dynamic user:cr_print_call_nest_findall/0.
:- dynamic user:cr_print_findall_call_bag/0.
:- dynamic user:cr_print_cut_local/0.
:- dynamic user:cr_print_cut_conj/0.
:- dynamic user:cr_print_caller_cp/0.
:- dynamic user:cr_print_retry_bind/0.
:- dynamic user:cr_print_outer_retry/0.

call_redo_preds([
    user:cr_w/2, user:cr_p/3, user:cr_nf/2, user:cr_rep/2, user:cr_u/2,
    user:cr_m/2, user:cr_c/2, user:cr_item/1, user:cr_q/2, user:cr_nd/1,
    user:cr_d/1, user:cr_type_tag/2, user:cr_write_typed/1,
    user:cr_print_direct_bag/0, user:cr_print_call_bag/0, user:cr_print_call_set/0,
    user:cr_print_call_multi/0, user:cr_print_call_rep/0, user:cr_print_call_nf/0,
    user:cr_print_call_caret/0, user:cr_print_call_unbound/0,
    user:cr_print_call_mixu/0, user:cr_print_call_comp/0,
    user:cr_print_call_bag_dup/0, user:cr_print_call_set_dup/0,
    user:cr_print_call_member/0, user:cr_print_call_member_ground/0,
    user:cr_print_call_nd/0, user:cr_print_call_mod/0,
    user:cr_print_call_disj/0, user:cr_print_var_goal/0,
    user:cr_print_call_findall/0, user:cr_print_findall_call_nd/0,
    user:cr_print_findall_call_member/0, user:cr_print_nest_findall/0,
    user:cr_print_call_nest_bag/0, user:cr_print_call_nest_set/0,
    user:cr_print_called_nest_bag/0, user:cr_print_call_nest_findall/0,
    user:cr_print_findall_call_bag/0, user:cr_print_cut_local/0,
    user:cr_print_cut_conj/0, user:cr_print_caller_cp/0,
    user:cr_print_retry_bind/0, user:cr_print_outer_retry/0
]).

install_call_redo_program :-
    maplist(retractall,
            [ user:cr_w(_, _), user:cr_p(_, _, _), user:cr_nf(_, _),
              user:cr_rep(_, _), user:cr_u(_, _), user:cr_m(_, _),
              user:cr_c(_, _), user:cr_item(_), user:cr_q(_, _),
              user:cr_nd(_), user:cr_d(_), user:cr_type_tag(_, _),
              user:cr_write_typed(_),
              user:cr_print_direct_bag, user:cr_print_call_bag,
              user:cr_print_call_set, user:cr_print_call_multi,
              user:cr_print_call_rep, user:cr_print_call_nf,
              user:cr_print_call_caret, user:cr_print_call_unbound,
              user:cr_print_call_mixu, user:cr_print_call_comp,
              user:cr_print_call_bag_dup, user:cr_print_call_set_dup,
              user:cr_print_call_member, user:cr_print_call_member_ground,
              user:cr_print_call_nd,
              user:cr_print_call_mod, user:cr_print_call_disj,
              user:cr_print_var_goal, user:cr_print_call_findall,
              user:cr_print_findall_call_nd, user:cr_print_findall_call_member,
              user:cr_print_nest_findall, user:cr_print_call_nest_bag,
              user:cr_print_call_nest_set, user:cr_print_called_nest_bag,
              user:cr_print_call_nest_findall, user:cr_print_findall_call_bag,
              user:cr_print_cut_local, user:cr_print_cut_conj,
              user:cr_print_caller_cp, user:cr_print_retry_bind,
              user:cr_print_outer_retry
            ]),
    assertz(user:cr_w(k2, b)),
    assertz(user:cr_w(k1, c)),
    assertz(user:cr_w(k1, a)),
    assertz(user:cr_p(b, 2, x)),
    assertz(user:cr_p(a, 1, y)),
    assertz(user:cr_p(a, 2, z)),
    assertz(user:cr_p(b, 1, w)),
    assertz(user:cr_nf(2, a)),
    assertz(user:cr_nf(2.0, b)),
    assertz(user:cr_rep(k, 3)),
    assertz(user:cr_rep(j, 2)),
    assertz(user:cr_rep(k, 1)),
    assertz(user:cr_rep(k, 3)),
    assertz(user:cr_u(1, _)),
    assertz(user:cr_u(2, _)),
    assertz(user:cr_u(3, _)),
    assertz(user:cr_m(a, 1)),
    assertz(user:cr_m(_, 2)),
    assertz(user:cr_m(b, 3)),
    assertz(user:cr_c(h, 5)),
    assertz(user:cr_c(f(b), 1)),
    assertz(user:cr_c(g(a), 2)),
    assertz(user:cr_c(f(a), 3)),
    assertz(user:cr_item(a)),
    assertz(user:cr_item(b)),
    assertz(user:cr_item(c)),
    assertz(user:cr_q(a, 2)),
    assertz(user:cr_q(b, 1)),
    assertz(user:cr_q(c, 2)),
    assertz(user:cr_nd(1)),
    assertz(user:cr_nd(2)),
    assertz(user:cr_nd(3)),
    assertz(user:cr_d(a)),
    assertz(user:cr_d(b)),
    assertz((user:cr_type_tag(K, int) :- integer(K))),
    assertz((user:cr_type_tag(K, float) :- float(K))),
    assertz((user:cr_write_typed(L) :-
        findall(Tag, ( member(X, L), user:cr_type_tag(X, Tag) ), Tags),
        write(Tags))),
    assertz((user:cr_print_direct_bag :-
        bagof(X, user:cr_w(K, X), L), write(K-L), nl, fail)),
    assertz(user:cr_print_direct_bag),
    assertz((user:cr_print_call_bag :-
        call(bagof(X, user:cr_w(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_bag),
    assertz((user:cr_print_call_set :-
        call(setof(X, user:cr_w(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_set),
    assertz((user:cr_print_call_multi :-
        call(bagof(X, user:cr_p(A, B, X), L)), write(A-B-L), nl, fail)),
    assertz(user:cr_print_call_multi),
    assertz((user:cr_print_call_rep :-
        call(bagof(V, user:cr_rep(K, V), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_rep),
    assertz((user:cr_print_call_nf :-
        call(bagof(X, user:cr_nf(K, X), L)),
        user:cr_type_tag(K, Tag), write(Tag-L), nl, fail)),
    assertz(user:cr_print_call_nf),
    assertz((user:cr_print_call_caret :-
        call(bagof(X, A^(user:cr_p(A, B, X)), L)), write(B-L), nl, fail)),
    assertz(user:cr_print_call_caret),
    assertz((user:cr_print_call_unbound :-
        call(bagof(N, user:cr_u(N, W), L)),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:cr_print_call_unbound),
    assertz((user:cr_print_call_mixu :-
        call(bagof(X, user:cr_m(W, X), L)),
        ( var(W) -> write(var) ; write(W) ),
        write(-), write(L), nl, fail)),
    assertz(user:cr_print_call_mixu),
    assertz((user:cr_print_call_comp :-
        call(bagof(X, user:cr_c(K, X), L)), write(K-L), nl, fail)),
    assertz(user:cr_print_call_comp),
    assertz((user:cr_print_call_bag_dup :-
        call(bagof(X, member(X, [2, 2.0, 2]), L)),
        user:cr_write_typed(L), nl)),
    assertz((user:cr_print_call_set_dup :-
        call(setof(X, member(X, [2, 2.0, 2]), L)),
        user:cr_write_typed(L), nl)),
    assertz((user:cr_print_call_member :-
        call(member(X, [1, 2, 3])), write(X), nl, fail)),
    assertz(user:cr_print_call_member),
    % Ground member/2 fails the first candidate and must retry.
    assertz((user:cr_print_call_member_ground :-
        call(member(2, [1, 2, 3])), write(ok), nl)),
    assertz((user:cr_print_call_nd :-
        call(user:cr_nd(X)), write(X), nl, fail)),
    assertz(user:cr_print_call_nd),
    assertz((user:cr_print_call_mod :-
        call(user:cr_nd(X)), write(X), nl, fail)),
    assertz(user:cr_print_call_mod),
    assertz((user:cr_print_call_disj :-
        call((user:cr_d(X) ; X = c)), write(X), nl, fail)),
    assertz(user:cr_print_call_disj),
    assertz((user:cr_print_var_goal :-
        G = member(X, [p, q]), call(G), write(X), nl, fail)),
    assertz(user:cr_print_var_goal),
    assertz((user:cr_print_call_findall :-
        call(findall(X, user:cr_nd(X), L)), write(L), nl)),
    assertz((user:cr_print_findall_call_nd :-
        findall(X, call(user:cr_nd(X)), L), write(L), nl)),
    assertz((user:cr_print_findall_call_member :-
        findall(X, call(member(X, [1, 2, 3])), L), write(L), nl)),
    assertz((user:cr_print_nest_findall :-
        findall(X-L, ( user:cr_item(X), call(findall(Y, user:cr_q(X, Y), L)) ), All),
        write(All), nl)),
    assertz((user:cr_print_call_nest_bag :-
        call(bagof(X, ( user:cr_item(X), bagof(Y, user:cr_q(X, Y), _) ), L)),
        write(L), nl, fail)),
    assertz(user:cr_print_call_nest_bag),
    assertz((user:cr_print_call_nest_set :-
        call(setof(X, ( user:cr_item(X), setof(Y, user:cr_q(X, Y), _) ), L)),
        write(L), nl, fail)),
    assertz(user:cr_print_call_nest_set),
    assertz((user:cr_print_called_nest_bag :-
        bagof(X, ( user:cr_item(X), bagof(Y, user:cr_q(X, Y), _) ), L),
        write(L), nl, fail)),
    assertz(user:cr_print_called_nest_bag),
    assertz((user:cr_print_call_nest_findall :-
        call(bagof(X, ( user:cr_item(X), findall(Y, user:cr_q(X, Y), L) ), Bag)),
        write(L-Bag), nl, fail)),
    assertz(user:cr_print_call_nest_findall),
    assertz((user:cr_print_findall_call_bag :-
        findall(K-L, call(bagof(X, user:cr_w(K, X), L)), All), write(All), nl)),
    assertz((user:cr_print_cut_local :-
        user:cr_nd(X), call(!), write(X), nl, fail)),
    assertz(user:cr_print_cut_local),
    assertz((user:cr_print_cut_conj :-
        call((user:cr_nd(X), !)), write(X), nl, fail)),
    assertz(user:cr_print_cut_conj),
    assertz((user:cr_print_caller_cp :-
        user:cr_d(A), call(member(B, [1, 2])), write(A-B), nl, fail)),
    assertz(user:cr_print_caller_cp),
    assertz((user:cr_print_retry_bind :-
        call(member(X, [a, b])), Y = X, write(Y), nl, fail)),
    assertz(user:cr_print_retry_bind),
    assertz((user:cr_print_outer_retry :-
        user:cr_d(A), call(user:cr_nd(B)), write(A-B), nl, fail)),
    assertz(user:cr_print_outer_retry).

setup_call_redo :-
    install_call_redo_program,
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( format(atom(Dir), 'output/js_wam_call_redo_~w', [Mode]),
             compile_mode(Mode, Dir)
           )).

emit_modes([interpreter, functions, mixed]).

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

parse_answer_terms([], []).
parse_answer_terms([Line|Lines], [Term|Terms]) :-
    atom_string(Atom, Line),
    read_term_from_atom(Atom, Term, []),
    parse_answer_terms(Lines, Terms).

compile_mode(Mode, Dir) :-
    make_directory_path(Dir),
    call_redo_preds(Preds),
    write_wam_javascript_project(Preds, [emit_mode(Mode)], Dir).

check_printer_mode(Mode, Pred) :-
    swi_printer_stdout(Pred, SwiOut),
    answer_lines(SwiOut, SwiLines),
    parse_answer_terms(SwiLines, SwiTerms),
    format(atom(Dir), 'output/js_wam_call_redo_~w', [Mode]),
    format(atom(Key), '~w/0', [Pred]),
    atom_string(Key, KeyStr),
    run_node(Dir, KeyStr, Exit, JsOut),
    answer_lines(JsOut, JsLines),
    parse_answer_terms(JsLines, JsTerms),
    assertion(JsTerms == SwiTerms),
    assertion(Exit =:= 0).

check_printer(Pred) :-
    emit_modes(Modes),
    forall(member(Mode, Modes), check_printer_mode(Mode, Pred)).

swi_lines(Pred, Lines) :-
    swi_printer_stdout(Pred, Out),
    answer_lines(Out, Lines).

test_wam_javascript_call_redo :-
    run_tests(js_wam_call_redo).

:- begin_tests(js_wam_call_redo).

test(compile_all_modes, [setup(setup_call_redo)]) :-
    emit_modes(Modes),
    forall(member(Mode, Modes),
           ( format(atom(Dir), 'output/js_wam_call_redo_~w/js/generated_program.js', [Mode]),
             assertion(exists_file(Dir))
           )).

test(direct_and_meta_bagof_setof_groups, [setup(setup_call_redo)]) :-
    check_printer(cr_print_direct_bag),
    check_printer(cr_print_call_bag),
    check_printer(cr_print_call_set),
    swi_lines(cr_print_call_bag, BagLines),
    assertion(BagLines == ["k1-[c,a]", "k2-[b]"]),
    swi_lines(cr_print_call_set, SetLines),
    assertion(SetLines == ["k1-[a,c]", "k2-[b]"]).

test(meta_multi_repeated_caret_compound, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_multi),
    check_printer(cr_print_call_rep),
    check_printer(cr_print_call_caret),
    check_printer(cr_print_call_comp),
    swi_lines(cr_print_call_multi, Multi),
    assertion(Multi == ["a-1-[y]", "a-2-[z]", "b-1-[w]", "b-2-[x]"]),
    swi_lines(cr_print_call_rep, Rep),
    assertion(Rep == ["j-[2]", "k-[3,1,3]"]),
    swi_lines(cr_print_call_caret, Care),
    assertion(Care == ["1-[y,w]", "2-[x,z]"]),
    swi_lines(cr_print_call_comp, Comp),
    assertion(Comp == ["h-[5]", "f(a)-[3]", "f(b)-[1]", "g(a)-[2]"]).

test(meta_unbound_and_int_float, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_unbound),
    check_printer(cr_print_call_mixu),
    check_printer(cr_print_call_nf),
    check_printer(cr_print_call_bag_dup),
    check_printer(cr_print_call_set_dup),
    swi_lines(cr_print_call_unbound, Unb),
    assertion(Unb == ["var-[1,2,3]"]),
    swi_lines(cr_print_call_mixu, Mix),
    assertion(Mix == ["var-[2]", "a-[1]", "b-[3]"]),
    swi_lines(cr_print_call_nf, Nf),
    assertion(Nf == ["float-[b]", "int-[a]"]),
    swi_lines(cr_print_call_bag_dup, BagDup),
    assertion(BagDup == ["[int,float,int]"]),
    swi_lines(cr_print_call_set_dup, SetDup),
    assertion(SetDup == ["[float,int]"]).

test(ordinary_nondet_call, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_member),
    check_printer(cr_print_call_member_ground),
    check_printer(cr_print_call_nd),
    check_printer(cr_print_call_mod),
    check_printer(cr_print_call_disj),
    check_printer(cr_print_var_goal),
    swi_lines(cr_print_call_member, Mem),
    assertion(Mem == ["1", "2", "3"]),
    swi_lines(cr_print_call_member_ground, Ground),
    assertion(Ground == ["ok"]),
    swi_lines(cr_print_call_nd, Nd),
    assertion(Nd == ["1", "2", "3"]),
    swi_lines(cr_print_call_disj, Disj),
    assertion(Disj == ["a", "b", "c"]),
    swi_lines(cr_print_var_goal, VarG),
    assertion(VarG == ["p", "q"]).

test(nested_findall_and_aggregates, [setup(setup_call_redo)]) :-
    check_printer(cr_print_call_findall),
    check_printer(cr_print_findall_call_nd),
    check_printer(cr_print_findall_call_member),
    check_printer(cr_print_nest_findall),
    check_printer(cr_print_call_nest_bag),
    check_printer(cr_print_call_nest_set),
    check_printer(cr_print_called_nest_bag),
    check_printer(cr_print_call_nest_findall),
    check_printer(cr_print_findall_call_bag),
    swi_lines(cr_print_call_findall, Find),
    assertion(Find == ["[1,2,3]"]),
    swi_lines(cr_print_findall_call_nd, FindNd),
    assertion(FindNd == ["[1,2,3]"]),
    swi_lines(cr_print_nest_findall, NestF),
    assertion(NestF == ["[a-[2],b-[1],c-[2]]"]),
    swi_lines(cr_print_call_nest_bag, NestBag),
    assertion(NestBag == ["[b]", "[a,c]"]),
    swi_lines(cr_print_call_nest_findall, NestFind),
    assertion(NestFind == ["[1]-[b]", "[2]-[a,c]"]),
    swi_lines(cr_print_findall_call_bag, AllBag),
    assertion(AllBag == ["[k1-[c,a],k2-[b]]"]).

test(local_cuts_and_caller_retry, [setup(setup_call_redo)]) :-
    check_printer(cr_print_cut_local),
    check_printer(cr_print_cut_conj),
    check_printer(cr_print_caller_cp),
    check_printer(cr_print_retry_bind),
    check_printer(cr_print_outer_retry),
    swi_lines(cr_print_cut_local, CutLocal),
    assertion(CutLocal == ["1", "2", "3"]),
    swi_lines(cr_print_cut_conj, CutConj),
    assertion(CutConj == ["1"]),
    swi_lines(cr_print_caller_cp, Caller),
    assertion(Caller == ["a-1", "a-2", "b-1", "b-2"]),
    swi_lines(cr_print_retry_bind, Bind),
    assertion(Bind == ["a", "b"]),
    swi_lines(cr_print_outer_retry, Outer),
    assertion(Outer == ["a-1", "a-2", "a-3", "b-1", "b-2", "b-3"]).

:- end_tests(js_wam_call_redo).

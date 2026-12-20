% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_row_lower.pl - slice 2 of docs/proposals/PTX_PREDICATE_BODIES.md:
% the load checks the classifier lists run when the facts load
% (ptx_fact_load.pl), and the row lowering refuses what it can't compile
% (ptx_row_lower.pl). Parity of the compiled kernels with SWI is in
% tests/test_ptx_rows.py.
%
%   swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl

:- use_module(library(plunit)).
:- use_module('../src/unifyweaver/targets/ptx_body_shape').
:- use_module('../src/unifyweaver/targets/ptx_fact_load').
:- use_module('../src/unifyweaver/targets/ptx_row_lower').

here_file(Rel, F) :-
    source_file(here_file(_, _), Here),
    file_directory_name(Here, Dir),
    atomic_list_concat([Dir, '/../', Rel], F).

read_file(Rel, Terms) :-
    here_file(Rel, F),
    setup_call_cleanup(open(F, read, S), read_all(S, Terms), close(S)).

read_all(S, Terms) :-
    read_term(S, T, []),
    (   T == end_of_file -> Terms = [] ; Terms = [T|R], read_all(S, R) ).

near_program(P) :-
    read_file('examples/ptx_tree_distance/tree_distance_definition.pl', A),
    read_file('examples/ptx_rows/near.pl', B),
    append(A, B, P).

decl_tree([root(1), parent(2, 1), parent(3, 1), parent(4, 2),
           parent(5, 2), parent(6, 3), parent(7, 6)]).

% The tree_distance/3 report, whose obligations valid_tree/0 states.
td_report(P, R) :-
    near_program(P0),
    append(P0, [(:- mode(tree_distance(+, +, -)))], P),
    ptx_body_shape(tree_distance/3, P, R).

load_fails(P, R, Facts, What) :-
    catch(( ptx_load_facts(R, P, Facts, _), What = loaded ),
          error(ptx_load_check_failed(What, _), _), true).

lower_refusal(PI, P, Facts, Opts, Why) :-
    catch(( ptx_row_lower(PI, P, Facts, Opts, _), Why = lowered ),
          error(E, _),
          ( E = ptx_row_refused(Why) -> true
          ; E = ptx_load_check_failed(W, _) -> Why = load(W)
          ; Why = E )).

:- begin_tests(ptx_fact_load).

test(valid_tree_loads) :-
    td_report(P, R),
    decl_tree(T),
    ptx_load_facts(R, P, T, L),
    L.checked == [load_check(at_most_one(parent/2, key([1]))),
                  load_check(at_most_one(root/1, key([1]))),
                  load_check(disjoint_keys(root/1, parent/2))],
    memberchk(parent/2-Rows, L.tables),
    length(Rows, 6).

% valid_tree/0's three conditions, each its own refusal.
test(two_parents_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(3, 2)|T], W),
    W == load_check(at_most_one(parent/2, key([1]))).

test(two_root_facts_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [root(1)|T], W),
    W == load_check(at_most_one(root/1, key([1]))).

test(root_with_parent_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [root(5)|T], W),
    W == load_check(disjoint_keys(root/1, parent/2)).

test(witness) :-
    td_report(P, R), decl_tree(T),
    catch(ptx_load_facts(R, P, [parent(3, 2)|T], _),
          error(ptx_load_check_failed(_, Wit), _), true),
    Wit = too_many([3], Fs),
    msort(Fs, [parent(3, 1), parent(3, 2)]).

test(max_answers) :-
    P = [(:- mode(liked(+, -))), (:- ptx_table(likes/2, [max_answers(2)])),
         (liked(X, C) :- aggregate_all(count, likes(X, _), C))],
    ptx_body_shape(liked/2, P, R),
    R.obligations == [load_check(at_most_answers(2, likes/2, key([1])))],
    ptx_load_facts(R, P, [likes(1, 2), likes(1, 3), likes(2, 1)], _),
    load_fails(P, R, [likes(1, 2), likes(1, 3), likes(1, 4)], W),
    W == load_check(at_most_answers(2, likes/2, key([1]))).

test(static_facts_count) :-
    td_report(P0, R), decl_tree(T),
    append(P0, [parent(4, 3)], P),
    load_fails(P, R, T, W),
    W == load_check(at_most_one(parent/2, key([1]))).

test(fact_for_a_rule_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [node(9)|T], W),
    W == not_a_table(node/1).

test(not_ground_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(9, _)|T], W),
    W = not_ground(_).

test(not_exact_refused) :-
    td_report(P, R), decl_tree(T),
    load_fails(P, R, [parent(16777217, 1)|T], W),
    W = not_exact(parent(16777217, 1)).

:- end_tests(ptx_fact_load).

:- begin_tests(ptx_row_lower).

test(near_lowers) :-
    near_program(P), decl_tree(T),
    ptx_row_lower(near/4, P, T, [], E),
    E.inputs == [in_1, in_2, in_3, p1_out3, prior_ok],
    E.outputs == [out_4, bad],
    E.ids == 7,                         % the tree's node count
    E.id_inputs == [1, 2],
    [Prior] = E.priors,
    Prior.predicate == "tree_distance/3",
    Prior.in_positions == [1, 2],
    Prior.data.parents == [0, 1, 1, 2, 2, 3, 6],
    Prior.data.max_depth == 64,
    length(E.checked, 3).

% [dot] on #4515: a failed load check stops the lowering.
test(load_check_runs_before_lowering) :-
    near_program(P), decl_tree(T),
    lower_refusal(near/4, P, [parent(5, 3)|T], [], Why),
    Why == load(load_check(at_most_one(parent/2, key([1])))).

test(classifier_refusal_passes_through) :-
    near_program(P0), decl_tree(T),
    exclude(==((:- ptx_named(tree_distance/3))), P0, P1),
    exclude(==((:- ptx_bound(anc/2, max_depth(64)))), P1, P),
    lower_refusal(near/4, P, T, [], Why),
    Why = classifier(refused(unbounded(anc/2), tier(host))).

test(recursion_not_in_this_slice) :-
    near_program(P0), decl_tree(T),
    exclude(==((:- ptx_named(tree_distance/3))), P0, P),
    lower_refusal(near/4, P, T, [ids(7)], Why),
    Why = not_in_this_slice(_).

test(prior_launch_must_lead) :-
    near_program(P0), decl_tree(T),
    append(P0, [(:- mode(late(+, +, -))),
                (late(A, B, D) :- A > 0, tree_distance(A, B, D))], P),
    lower_refusal(late/3, P, T, [], Why),
    Why == prior_launch_not_leading(tree_distance/3).

% Only declared ID inputs reach a key ([dot] on #4528).
test(key_not_a_declared_id) :-
    P = [(:- mode(gp(+, -))), (:- ptx_table(par/2, [key([1])])),
         (gp(X, G) :- par(X, Y), par(Y, G))],
    lower_refusal(gp/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why == key_not_a_declared_id_input(par/2, 1).

test(computed_key_refused) :-
    P = [(:- mode(gp(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(gp/2, [1])),
         (gp(X, G) :- par(X, Y), par(Y, G))],
    lower_refusal(gp/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why == key_not_a_declared_id_input(par/2, 1).

% The ID domain is never guessed from the facts.
test(no_id_domain) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [], Why),
    Why == no_id_domain.

test(id_domains_disagree) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_domain(4)), (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [ids(3)], Why),
    Why = id_domains_disagree(_).

test(id_domain_not_exact) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1)], [ids(16777217)], Why),
    Why == id_domain_not_exact(16777217).

test(id_input_must_be_an_input) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [2])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1)], [ids(2)], Why),
    Why == id_input_not_an_input(up/2, 2).

test(key_outside_ids) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    lower_refusal(up/2, P, [par(2, 1), par(3, 2)], [ids(2)], Why),
    Why = key_outside_ids(par/2, par(3, 2), 2).

test(lookup_tables) :-
    P = [(:- mode(up(+, -))), (:- ptx_table(par/2, [key([1])])),
         (:- ptx_id_inputs(up/2, [1])), (up(X, Y) :- par(X, Y))],
    ptx_row_lower(up/2, P, [par(2, 1), par(3, 2)], [ids(3)], E),
    E.case.state0.tables.t_par_2_k1_present == [0, 1, 1],
    E.case.state0.tables.t_par_2_k1_c2 == [0, 1, 2].

:- end_tests(ptx_row_lower).

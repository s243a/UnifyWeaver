:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- use_module(library(plunit)).
:- use_module(tree_distance_phases).
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_from_parents/2, anc_spec_dist/4]).

:- begin_tests(tree_distance_phases).

% Exhaust all topologically numbered single-rooted trees up to 6 nodes.
test(all_small_trees) :-
    findall(Count,
            ( between(1, 6, N),
              parent_choices(2, N, Rest), Parents = [0|Rest],
              anc_forest_from_parents(Parents, Forest),
              prepare_tree(Parents, Tree),
              forall((between(1, N, A), between(1, N, B)),
                     check_pair(Forest, Tree, A, B)),
              Count is N*N
            ), Counts),
    length(Counts, 154),
    sum_list(Counts, 5039).

test(near_top_of_declared_range) :-
    % Two length-499 arms from root 1. The leaves are 500 and 999.
    numlist(1, 499, Left),
    numlist(501, 998, Right),
    append([[0], Left, [1], Right], Parents),
    prepare_tree(Parents, Tree),
    anc_forest_from_parents(Parents, Forest),
    check_pair(Forest, Tree, 500, 999),
    distance_code(Tree, 500, 999, Code),
    decode_distance(Code, value(998)).

test(unknown_id, [error(existence_error(tree_node, 3))]) :-
    prepare_tree([0, 1], Tree), distance_code(Tree, 1, 3, _).
test(none_is_not_a_node, [error(existence_error(tree_node, 0))]) :-
    prepare_tree([0, 1], Tree), distance_code(Tree, 0, 1, _).
test(multiple_roots, [error(domain_error(single_rooted_tree, [0, 0]))]) :-
    prepare_tree([0, 0], _).
test(range_guard, [error(domain_error(tree_distance_range, 500))]) :-
    numlist(0, 500, Parents), prepare_tree(Parents, _).

test(one_component_corruption_is_refused) :-
    prepare_tree([0, 1, 1], Tree),
    distance_code(Tree, 2, 3, [_|Tail]),
    % Replace only the mod-7 phase of distance 2 with the mod-7 phase of 0.
    decode_distance([1.0-0.0|Tail], refused(_)).

parent_choices(I, N, []) :- I > N, !.
parent_choices(I, N, [P|Ps]) :-
    J is I - 1, between(1, J, P),
    Next is I + 1, parent_choices(Next, N, Ps).

check_pair(Forest, Tree, A, B) :-
    anc_spec_dist(Forest, A, B, Exact),
    distance_integer(Tree, A, B, Exact),
    distance_code(Tree, A, B, Code),
    decode_distance(Code, value(Exact)),
    tree_distance_phases:dnc_encode(tree_distance_phases, dist, Exact, Expected),
    maplist(close_pair, Code, Expected).

close_pair(C-S, EC-ES) :-
    abs(C - EC) < 1.0e-12,
    abs(S - ES) < 1.0e-12.

:- end_tests(tree_distance_phases).

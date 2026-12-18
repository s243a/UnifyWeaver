% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% test_ptx_tree_definition.pl - the tree-distance definition of
% PTX_PREDICATES_METHODS_ADDENDUM.md section 2
% (examples/ptx_tree_distance/tree_distance_definition.pl).
%
%   swipl -q -g run_tests -t halt tests/test_ptx_tree_definition.pl

:- use_module(library(plunit)).
:- ensure_loaded('../examples/ptx_tree_distance/tree_distance_definition').

% load_tree(+Facts): replace the loaded tree with Facts
% (root(R) and parent(C, P) terms).
load_tree(Facts) :-
    retractall(root(_)),
    retractall(parent(_, _)),
    forall(member(F, Facts), assertz(F)).

% The 7-node tree of tree_distance_decl.pl.
decl_tree([root(1), parent(2, 1), parent(3, 1), parent(4, 2),
           parent(5, 2), parent(6, 3), parent(7, 6)]).

:- begin_tests(ptx_tree_definition).

test(valid_tree_accepted) :-
    decl_tree(T), load_tree(T),
    valid_tree.

test(rows) :-
    decl_tree(T), load_tree(T),
    findall(A-B-R, ( member(A-B, [4-5, 4-7, 7-7, 1-7, 9-2, 2-9]),
                     tree_distance_row(A, B, R) ), Rows),
    Rows == [4-5-dist(2), 4-7-dist(5), 7-7-dist(0), 1-7-dist(3),
             9-2-bad(1), 2-9-bad(2)].

% dot's case: node 3 has two parents, and still reaches the root.
test(two_parent_facts_refused, [fail]) :-
    load_tree([root(1), parent(2, 1), parent(3, 1), parent(3, 2)]),
    valid_tree.

test(same_parent_fact_twice_refused, [fail]) :-
    load_tree([root(1), parent(2, 1), parent(2, 1)]),
    valid_tree.

test(two_roots_refused, [fail]) :-
    load_tree([root(1), root(2), parent(3, 1)]),
    valid_tree.

test(root_with_parent_refused, [fail]) :-
    load_tree([root(1), parent(1, 2), parent(2, 1)]),
    valid_tree.

test(cycle_refused, [fail]) :-
    load_tree([root(1), parent(2, 1), parent(3, 4), parent(4, 3)]),
    valid_tree.

test(self_parent_refused, [fail]) :-
    load_tree([root(1), parent(2, 2)]),
    valid_tree.

test(parent_not_a_node_refused, [fail]) :-
    load_tree([root(1), parent(2, 9)]),
    valid_tree.

:- end_tests(ptx_tree_definition).

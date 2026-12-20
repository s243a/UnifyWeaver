% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% near.pl - the first predicate lowered to a row kernel from its clauses
% (slice 2 of docs/proposals/PTX_PREDICATE_BODIES.md). Load it after
% examples/ptx_tree_distance/tree_distance_definition.pl, which defines
% tree_distance/3 and its tables.
%
% tree_distance/3 has a named method (#4498), so it runs as its own launch
% first; near/4's own kernel is the comparison and the if-then-else. The ID
% domain 1..N is the loaded tree's (its node count).

:- mode(near(+, +, +, -)).
:- ptx_id_inputs(near/4, [1, 2]).       % A and B are node IDs; K is a number
:- ptx_named(tree_distance/3).

% What valid_tree/0 checks when the tree is loaded, as load checks.
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1])]).
:- ptx_disjoint(root/1, parent/2).
:- ptx_bound(anc/2, max_depth(64)).

near(A, B, K, T) :-
    tree_distance(A, B, D),
    (   D =< K -> T = 1 ; T = 0 ).

% A second predicate with the same prior launch and arithmetic that can
% leave exact mode, so one batch mixes answers, bad rows and failed checks.
:- mode(weighted_distance(+, +, +, -)).
:- ptx_id_inputs(weighted_distance/4, [1, 2]).

weighted_distance(A, B, W, S) :-
    tree_distance(A, B, D),
    S is D * W.

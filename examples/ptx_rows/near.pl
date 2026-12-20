% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% near.pl - the first predicate lowered to a row kernel from its clauses
% (slice 2 of docs/proposals/PTX_PREDICATE_BODIES.md). Load it after
% examples/ptx_tree_distance/tree_distance_definition.pl, which defines
% tree_distance/3 and its tables.
%
% tree_distance/3 has a named method (#4498), so it runs as its own launch
% first; near/4's own kernel is the comparison and the if-then-else.

:- mode(near(+, +, +, -)).
:- ptx_named(tree_distance/3).

% What valid_tree/0 checks when the tree is loaded, as load checks.
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1])]).
:- ptx_disjoint(root/1, parent/2).
:- ptx_bound(anc/2, max_depth(64)).

near(A, B, K, T) :-
    tree_distance(A, B, D),
    (   D =< K -> T = 1 ; T = 0 ).

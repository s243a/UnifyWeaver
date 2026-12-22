% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_tree_walk.pl - the parent-walk tier of tree_distance/3, written as
% clauses (slice 3 of docs/proposals/PTX_PREDICATE_BODIES.md, S4 way 2).
%
% The addendum (PTX_PREDICATES_METHODS_ADDENDUM.md, section 4) describes
% the tier: lift the deeper node to the other's depth, then step both
% until they meet, counting the steps; a row that needs more steps than
% the bound reports `incomplete`. Here it is ordinary Prolog, and the row
% lowering unrolls each recursion to its declared bound. It needs only
% the root/1 and parent/2 facts (N entries), no ancestor rows.
%
% The canonical copy, which ptx_predicate.pl's plan for tree_distance/3
% reads (its parent_walk method and host tier; the plan carries the text it
% read, so a saved plan does not need this file). It is a program read as
% terms, not a module. examples/ptx_rows/tree_walk.pl is the same clauses,
% for the examples and tests/test_ptx_rows.py; a test keeps them equal.
%
% Standalone: it does not load tree_distance_definition.pl. The tests
% check it against that definition's tree_distance_row/3
% (tests/test_ptx_rows.py, WalkTest).

:- mode(walk_distance(+, +, -)).
:- ptx_id_inputs(walk_distance/3, [1, 2]).

% The loaded facts must form one tree (valid_tree/0 of the definition),
% checked when they load. parent/2's second column holds node IDs.
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_disjoint(root/1, parent/2).
:- ptx_tree(root/1, parent/2).

% Both recursions take at most max_depth steps on a tree of that depth.
:- ptx_bound(depth_of/2, max_depth(64)).
:- ptx_bound(walk/5, max_depth(64)).

node(X) :- root(X).
node(X) :- parent(X, _).

walk_distance(A, B, D) :-
    node(A), node(B),
    depth_of(A, DA), depth_of(B, DB),
    walk(A, DA, B, DB, D).

% Depth by walking to the root: one recursive call per level.
depth_of(X, D) :-
    (   root(X)
    ->  D = 0
    ;   parent(X, P), depth_of(P, D0), D is D0 + 1
    ).

% Lift the deeper node, or step both at equal depth, until they meet.
% A steps when it is at least as deep as B, and B when it is at least as
% deep as A; each level makes one recursive call, so the walk is linear.
walk(A, DA, B, DB, D) :-
    (   A == B
    ->  D = 0
    ;   (   DA >= DB -> parent(A, A1), DA1 is DA - 1, SA = 1
        ;   A1 = A, DA1 = DA, SA = 0
        ),
        (   DB >= DA -> parent(B, B1), DB1 is DB - 1, SB = 1
        ;   B1 = B, DB1 = DB, SB = 0
        ),
        walk(A1, DA1, B1, DB1, D0),
        D is D0 + SA + SB
    ).

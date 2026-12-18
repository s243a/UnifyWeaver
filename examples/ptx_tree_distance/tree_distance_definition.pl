% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% tree_distance_definition.pl - the definition of tree distance from
% docs/proposals/PTX_PREDICATES_METHODS_ADDENDUM.md section 2, runnable.
% Every PTX method must agree with tree_distance_row/3. Load a tree as
% root/1 and parent/2 facts, check it with valid_tree/0, then query.
% Tested by tests/test_ptx_tree_definition.pl.

:- dynamic root/1, parent/2.

% The loaded tree: exactly one root, and every other node has exactly
% one parent fact, whose parent is itself a node.
node(X) :- root(X).
node(X) :- parent(X, _).

% Checked once, when the tree is loaded. Reaching the root is not
% enough: with two parent facts for one node, anc/2 below would count
% shared ancestors twice.
valid_tree :-
    findall(R, root(R), [Root]),                    % exactly one root
    \+ parent(Root, _),                             % the root has no parent
    forall(( node(X), X \== Root ),
           findall(P, parent(X, P), [_])),          % one parent fact per non-root
    forall(parent(X, P), ( node(P), X \== P )),
    forall(node(X), reaches_root(X)).               % no cycles, one tree

% reaches_root(X): walk parents from X, at most N steps (N = the number of
% node/1 answers), and succeed at the root.
reaches_root(X) :-
    aggregate_all(count, node(_), N),
    reaches_root(X, N).
reaches_root(X, _) :- root(X), !.
reaches_root(X, K) :- K > 0, parent(X, P), !, K1 is K - 1, reaches_root(P, K1).

anc(X, X) :- node(X).                               % reflexive ancestor
anc(X, A) :- parent(X, P), anc(P, A).

depth(X, D)     :- aggregate_all(count, anc(X, _), K), D is K - 1.
shared(A, B, C) :- aggregate_all(count, (anc(A, X), anc(B, X)), C).

tree_distance(A, B, D) :-
    node(A), node(B),
    depth(A, DA), depth(B, DB), shared(A, B, C),
    D is DA + DB - 2 * (C - 1).

% The op's contract per row: an unknown ID is a bad row, never a distance.
% The bad codes match #4498's op (1: A unknown, 2: only B unknown).
tree_distance_row(A, B, R) :-
    (   \+ node(A) -> R = bad(1)
    ;   \+ node(B) -> R = bad(2)
    ;   tree_distance(A, B, D) -> R = dist(D)
    ).

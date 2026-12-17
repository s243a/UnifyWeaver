:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Example declaration for the first PTX predicate (synthetic tree).
%
%   swipl scripts/ptx_predicate_export.pl -- \
%       examples/ptx_tree_distance/tree_distance_decl.pl tree_distance/3
:- use_module('../../src/unifyweaver/targets/ptx_predicate').

:- ptx_predicate(tree_distance/3, [
       inputs([a-node, b-node]),
       outputs([dist-int]),
       tables([parent/2]),
       bound(max_depth(64)),
       target(sm_75),
       params(frozen),
       gradient(stop)
   ]).

% parent(Node, Parent): a small synthetic tree. Node 1 is the root.
%        1
%      /   \
%     2     3
%    / \     \
%   4   5     6
%             |
%             7
parent(1, 0).
parent(2, 1).
parent(3, 1).
parent(4, 2).
parent(5, 2).
parent(6, 3).
parent(7, 6).

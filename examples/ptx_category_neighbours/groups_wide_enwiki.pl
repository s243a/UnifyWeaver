% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% How neighbours.pl runs on the English links, where no category has over 9
% parents. See groups_wide_simplewiki.pl.

:- ptx_table(broader/4,  [max_answers(9), ids([2]), padding([2, 4])]).
:- ptx_table(ranked/4,   [max_answers(9), ids([2]), padding([2, 4])]).
:- ptx_table(narrower/2, [max_answers(32), ids([2]), padding([3, 10])]).

:- ptx_predicate(closest/3, [methods([
       lowered(rows, [widths([broader/4-2])]),
       lowered(rows, [widths([broader/4-4])]),
       lowered(rows)])]).
:- ptx_predicate(closest_agg/3, [methods([
       lowered(rows, [widths([ranked/4-2])]),
       lowered(rows, [widths([ranked/4-4])]),
       lowered(rows)])]).
:- ptx_predicate(related/3, [methods([
       lowered(rows, [widths([broader/4-2])]),
       lowered(rows, [widths([broader/4-4])]),
       lowered(rows)])]).
:- ptx_predicate(near/4, [methods([
       lowered(rows, [widths([broader/4-2])]),
       lowered(rows, [widths([broader/4-4])]),
       lowered(rows)])]).
:- ptx_predicate(near3/8, [methods([
       lowered(rows, [widths([broader/4-2])]),
       lowered(rows, [widths([broader/4-4])]),
       lowered(rows)])]).

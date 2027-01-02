% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% How neighbours.pl runs on the Simple English links, whose widest category has
% 27 parents, the next 13 and all others 10 or fewer
% (docs/proposals/PTX_STEPPED_PADDING_DESIGN.md). Nothing here changes an
% answer. width_groups.py reads it in place of categories.py's table directives.

% ---- 1. The tables: each group of keys has its own padding ----------------
:- ptx_table(broader/4,  [max_answers(27), ids([2]), padding([3, 7, 10])]).
:- ptx_table(ranked/4,   [max_answers(27), ids([2]), padding([3, 7, 10])]).
:- ptx_table(narrower/2, [max_answers(32), ids([2]), padding([2, 8])]).

% ---- 2. The kernels, and which rows they get ------------------------------
% A row goes to the first method wide enough for its categories. The last one
% has every slot, for the two widest.
:- ptx_predicate(closest/3, [methods([
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10])]),
       lowered(rows)])]).
:- ptx_predicate(closest_agg/3, [methods([
       lowered(rows, [widths([ranked/4-3])]),
       lowered(rows, [widths([ranked/4-7])]),
       lowered(rows, [widths([ranked/4-10])]),
       lowered(rows)])]).
:- ptx_predicate(related/3, [methods([
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10])]),
       lowered(rows)])]).
:- ptx_predicate(near/4, [methods([
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10])]),
       lowered(rows)])]).

% near3/8 with every slot goes over 71,049 list items, where the compiler's limit
% is 8,192, so what the two widest categories take part in is the processor's.
% 10 slots are 10,036 items, a little over, and allowed here.
:- ptx_predicate(near3/8, [methods([
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10]), max_items(10036)]),
       host(swi)])]).

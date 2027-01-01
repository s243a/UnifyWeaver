% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The span of a category as a program: how many distinct categories lie below
% it, those on a loop with it left out. descendants.py works the same numbers
% out by hand. ptx_closure_sweep.pl turns these clauses into one GPU sweep that
% answers for every category (docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md), and
% SWI-Prolog runs them as they stand.
%
%   broader(D, P)     D is filed under P

:- dynamic(broader/2).

:- table below/2.
below(P, D) :- broader(D, P).
below(P, D) :- broader(C, P), below(C, D).

:- mode(span(+, -)).
span(P, N) :- aggregate_all(count, ( below(P, D), \+ below(D, P) ), N).

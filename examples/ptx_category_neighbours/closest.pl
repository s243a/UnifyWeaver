% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The closest parent of a category: of its parents with 2 to 32 children, the
% one with the fewest categories below it. Read after span.pl. It is the rule of
% closest_span/3 in descendants.pl, which reads finished counts; here the program
% counts them itself. ptx_closure_sweep.pl turns both files into two GPU
% kernels: the sweep, and one that reads its counts where they lie
% (docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md, section 8).

:- mode(children(+, -)).
children(P, W) :- aggregate_all(count, broader(_, P), W).

% min(N, P1) keeps the first answer of a tie, so the first link wins, and fails
% without an answer: a category may have no such parent.
:- mode(closest(+, -)).
closest(X, P) :-
    aggregate_all(min(N, P1),
                  ( broader(X, P1), children(P1, W), W >= 2, W =< 32, span(P1, N) ),
                  min(_, P)).

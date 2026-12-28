% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The gates of related.py as clauses. related_gates.pl holds slope(Level, V). For one search:
%   frame(S, Frame, Side, Level)     a bare frame of the sentence without the searched word, and what is known of the other party
%   means(Frame, Same, Other)        how closely "A ... B" means that A did it to B, and that B did it to A (closeness.py)
%   reading(S, Way)                  the searched word itself is read in that direction, so related words stay silent

:- module(related, [related/5, evidence/3]).
:- dynamic([user:frame/4, user:means/3, user:reading/2, user:slope/2]).

%% related(+S, +Way, -Closeness, -Level, -Frame)
%  "by": what the searched name did. "A lost to B" with the name as B says that it beat A.
related(S, Way, C, Level, Frame) :-
    user:frame(S, Frame, Side, Level), user:means(Frame, Same, Other),
    ( says(Side, Way) -> C = Same ; C = Other ), C > 0.
says(a, by).
says(b, to).

%% evidence(+S, +Way, -E)
%  0 without a frame that means it. That is not an error.
evidence(S, Way, E) :-
    (   \+ user:reading(S, Way), setof(C-L, F^related(S, Way, C, L, F), All), last(All, Best-_),
        first_level(Level), memberchk(Best-Level, All)
    ->  user:slope(Level, V), E is V * min(6, Best)
    ;   E = 0
    ).
first_level(L) :- member(L, [right, likely, open, doubt]).

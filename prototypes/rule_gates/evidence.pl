% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The gates of gate.py as clauses. gates.pl holds what was learned:
%   gate(Name, Start, Change, fixed or trained)      a gate's weight is Start + Change
% A reading is reading(S, Way, Rule, Other, Level), as ../other_party/party.pl finds it, with the level of its other party.

:- module(evidence, [evidence/3, sign/4]).
:- dynamic([user:reading/5, user:gate/4]).

better(right, likely). better(likely, open). better(open, doubt). better(doubt, wrong).
above(A, B) :- better(A, B).
above(A, C) :- better(A, B), above(B, C).

best(S, Way, Level) :-
    user:reading(S, Way, _, _, Level),
    \+ ( user:reading(S, Way, _, _, L), above(L, Level) ), !.

other(by, to).
other(to, by).

%% sign(+S, +Way, -Name, -Value)
%  What the evidence for this direction is made of. A sentence that isn't read has none, which is not an error.
sign(S, Way, Level, 1) :- best(S, Way, Level).
sign(S, Way, Rule, 1) :-
    best(S, Way, Level),
    setof(R, A^B^(user:reading(S, Way, A, B, Level), member(R, [A, B])), Rules), member(Rule, Rules).
sign(S, Way, many, V) :- setof(A-B, L^(user:reading(S, Way, A, B, L)), Pairs), length(Pairs, N), V is log(N).
sign(S, Way, other, 1) :- best(S, Way, _), other(Way, O), \+ \+ user:reading(S, O, _, _, _).

%% evidence(+S, +Way, -Sum)
evidence(S, Way, Sum) :-
    findall(E, (sign(S, Way, Name, V), user:gate(Name, Start, Change, _), E is V * (Start + Change)), Es),
    sum_list(Es, Sum).

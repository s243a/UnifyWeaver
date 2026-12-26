% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A strong pronoun link corrects a name's type (John): if "he" clearly points at Winsor, Winsor is a
% person, whatever the parser said. How strong is strong enough was learned (type_gate.py).
%
%   points(P, W, Name, A)    in paragraph P the pronoun W (he, she, it) puts A of ALL its attention on the name
%   parsed(P, Name, Kind)    what the parser says: person, org, place, time, thing or unknown

:- module(name_types, [type/4, trust/2]).
:- dynamic([user:points/4, user:parsed/3]).
:- multifile([user:points/4, user:parsed/3]).

% The gate: trust = sigmoid(Bias + Slope * logit(A)). Both numbers can be starting weights for training.
gate(4.42, 1.49).

%% trust(+A, -T): the chance that the link is right although the parser's type speaks against it.
trust(A, T) :-
    gate(Bias, Slope), A1 is min(0.999, max(0.001, A)),
    T is 1 / (1 + exp(-(Bias + Slope * log(A1 / (1 - A1))))).

says(he, person).
says(she, person).
says(it, not_person).

agrees(person, person).
agrees(not_person, Kind) :- memberchk(Kind, [org, place, thing]).

strongest(P, Name, Says, T) :-
    aggregate_all(max(T0, S), ( user:points(P, W, Name, A), says(W, S), trust(A, T0) ), max(T, Says)).

%% type(?P, ?Name, -Kind, -Why): Why is parser, both, or pronoun(Trust).
type(P, Name, Kind, Why) :-
    user:parsed(P, Name, Old),
    (   strongest(P, Name, Says, T)
    ->  ( agrees(Says, Old) -> Kind = Old, Why = both
        ; T > 0.5 -> Kind = Says, Why = pronoun(T)
        ; Kind = Old, Why = parser )
    ;   Kind = Old, Why = parser
    ).

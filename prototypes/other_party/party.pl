% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The check on the other party, on top of ../noun_rules/rules.pl, which it loads and doesn't change.
%   party(S, I, right|wrong|unknown)   whether word I heads the kind that the search asks for (kinds.py)

:- module(party, [reading/6, checked/2]).
:- dynamic([user:party/3]).

%% reading(?S, -X, -Rule, -Y, -Other, -Kind)
%  Rule puts the searched name X in its role, and Other puts Y in the other role of the same action.
reading(S, X, Rule, Y, Other, Kind) :-
    user:action(S, E, Row), user:asks(S, Q),
    fallback_rules:connected(S, Q, Row, E, X, Rule),
    fallback_rules:status(S, E, no_sign_against),
    fallback_rules:other_side(S, Q, Row, E, X, Y, Other),
    (   \+ fallback_rules:named(S, Y) -> Kind = nobody           % "it", "who"
    ;   fallback_rules:is_the_name(S, Y) -> Kind = same           % the searched name again
    ;   user:party(S, Y, Kind) -> true
    ;   Kind = unknown
    ).

%% checked(+S, -Trust)
%  Prolog goes on to the next reading when a party is of the wrong kind, only a pronoun, or the searched name again.
checked(S, Trust) :- member(Trust, [right, unknown]), reading(S, _, _, _, _, Trust), !.

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The check on the other party, on top of ../noun_rules/rules.pl, which it loads and doesn't change.
%   party(S, I, Careful, Guess)   right, wrong, same or unknown: whether word I heads the kind that the search asks for (kinds.py)

:- module(party, [reading/7, checked/2]).
:- dynamic([user:party/4]).

%% reading(?S, -X, -Rule, -Y, -Other, -Careful, -Guess)
%  Rule puts the searched name X in its role, and Other puts Y in the other role of the same action.
%  unresolved: Y is only a pronoun. Whom it means isn't known, so it is no other party yet and no contradiction.
reading(S, X, Rule, Y, Other, Careful, Guess) :-
    user:action(S, E, Row), user:asks(S, Q),
    fallback_rules:connected(S, Q, Row, E, X, Rule),
    fallback_rules:status(S, E, no_sign_against),
    fallback_rules:other_side(S, Q, Row, E, X, Y, Other),
    (   \+ fallback_rules:named(S, Y) -> Careful = unresolved, Guess = unresolved
    ;   user:party(S, Y, Careful, Guess) -> true
    ;   Careful = unknown, Guess = unknown
    ).

%% checked(+S, -Trust)
%  Prolog goes on to the next reading when a party is surely of the wrong kind, the searched name again, or only a pronoun.
%  It withholds an answer, and never speaks against a sentence.
checked(S, Trust) :- member(Trust, [right, unknown]), reading(S, _, _, _, _, Trust, _), !.

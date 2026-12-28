% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The bare frames of a sentence: one party A, one party B and the words that join them, whatever the words are.
%   "Italy, which had won its group, lost to the United States in the final"  ->  A lost to B
% No meaning is decided here. frames.py asks how closely a frame means the action that is searched for, in either order.
% It uses the grammar of ../noun_rules/rules.pl, which it loads and doesn't change.

:- module(frames, [frame/6]).
:- use_module(library(lists)).
:- dynamic([user:party/4, user:candidate/1]).

w(S, I, Lower, Lemma, Pos) :- user:word(S, I, Lower, Lemma, Pos).
l(S, C, Name, H) :- user:link(S, C, Name, H).

%% frame(+S, -E, -Frame, -Side, -Y, -Grip)
%  E is the word that carries the frame. Side is a when the searched name is A, and b when it is B. Y is the other party.
%  Grip is name when the phrase is the name itself, and phrase when the name only stands inside it ("the FDA's powers").
frame(S, E, Frame, Side, Y, Grip) :-
    joined(S, E, Frame, A, B), A \== B,
    (   Side = a, X = A, Y = B ; Side = b, X = B, Y = A ),
    fallback_rules:holds(S, side, X), \+ fallback_rules:holds(S, side, Y), fallback_rules:named(S, Y),
    fallback_rules:status(S, E, no_sign_against),
    ( fallback_rules:is_the_name(S, X) -> Grip = name ; Grip = phrase ).

% "A defeated B", "B was defeated by A".
joined(S, V, v(V), A, B) :- doer(S, V, A), done_to(S, V, B).
% "A lost to B", "A won against B".
joined(S, V, v(V, P), A, B) :- doer(S, V, A), \+ l(S, _, dobj, V), reaches(S, V, P, B).
% "A imposed sanctions on B", "sanctions on B were imposed by A". N is a common noun.
joined(S, V, v(V, N, P), A, B) :- doer(S, V, A), done_to(S, V, N), w(S, N, _, _, 'NOUN'), ( H = V ; H = N ), reaches(S, H, P, B).
% "A gave B aid".
joined(S, V, gave(V, N), A, B) :- doer(S, V, A), l(S, N, dobj, V), w(S, N, _, _, 'NOUN'), l(S, B, dative, V), \+ w(S, B, _, _, 'ADP').
% "A's victory over B", "the Turkish occupation of B", "the occupation of B by A".
joined(S, N, n(N, P), A, B) :- w(S, N, _, _, 'NOUN'), whose(S, N, A), reaches(S, N, P, B), \+ w(S, P, by, _, _).
% "A is a colony of B", "A, a colony of B", "A was B's colony".
joined(S, N, was(N, P), A, B) :- is_a(S, N, A), reaches(S, N, P, B).
joined(S, N, was(N), A, B) :- is_a(S, N, A), ( l(S, B, poss, N) ; l(S, B, amod, N), user:nation(S, B) ; l(S, B, compound, N), w(S, B, _, _, 'PROPN') ).

doer(S, V, A) :- fallback_rules:verbal(S, V), fallback_rules:subject(S, V, A, active).
doer(S, V, A) :- fallback_rules:verbal(S, V), l(S, By, agent, V), l(S, A, pobj, By).
done_to(S, V, B) :- l(S, B0, dobj, V), fallback_rules:antecedent(S, B0, B).
done_to(S, V, B) :- fallback_rules:verbal(S, V), fallback_rules:subject(S, V, B, passive).

reaches(S, H, P, B) :- l(S, P, Kind, H), memberchk(Kind, [prep, dative]), w(S, P, _, _, 'ADP'), l(S, B, pobj, P),
                       \+ ( user:type(S, B, T), memberchk(T, [time, money]) ).

whose(S, N, A) :- l(S, A, poss, N).
whose(S, N, A) :- l(S, A, amod, N), user:nation(S, A).
whose(S, N, A) :- l(S, A, compound, N), w(S, A, _, _, 'PROPN').
whose(S, N, A) :- l(S, By, Kind, N), memberchk(Kind, [prep, agent]), w(S, By, by, _, _), l(S, A, pobj, By).

is_a(S, N, A) :- l(S, N, attr, V), w(S, N, _, _, 'NOUN'), fallback_rules:subject(S, V, A, active).
is_a(S, N, A) :- l(S, N, appos, A), w(S, N, _, _, 'NOUN').

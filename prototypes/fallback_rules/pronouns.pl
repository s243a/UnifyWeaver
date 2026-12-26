% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% John's fallback rule for pronouns: when a subject is a pronoun, look at the subject of the
% sentence before. Written for one paragraph P at a time.
%
%   subject(P, N, X)    X is the subject of the main clause of sentence N
%   object(P, N, X)     X is the object of the main clause of sentence N
%   within(P, X, S)     S is the subject of the clause that pronoun X stands in (X is not S)
%   at(P, X, N)         word X is in sentence N
%   pronoun(P, X, he|she|it|they)
%   noun(P, N, X)       X is any noun of sentence N, in order
%   type(P, X, person|org|place|time|thing|pointer|unknown)      number(P, X, one|many)

:- module(pronouns, [refers/4]).
:- dynamic([user:noun/3, user:subject/3, user:object/3, user:within/3, user:at/3, user:pronoun/3, user:type/3, user:number/3]).

%% refers(+Way, +P, +X, -Y): the first noun that the way finds.
%  plain     the subject of the sentence before, whatever it is
%  typed     the same, but it has to fit: he is a person, it is not, they are many
%  fallback  a pronoun that isn't the subject takes its own clause's subject first, then the
%            sentence before, then the one before that. In a sentence the subject comes before the object:
%            "The blue table is my favorite. It ..." and "I have a blue table. It ..." (John's examples). A pronoun found on the way is looked up too.
%  by_type   John's next step: the type chooses and the place in the sentence only breaks ties. One
%            sentence at a time, from the nearest: a noun of the right type, subject before object
%            before the rest, and then a noun whose type isn't known.
refers(by_type, P, X, Y) :- place_to_look(P, X, Where), member(How, [sure, maybe]), seen_in(Where, P, X, C),
                            noun_by_type(P, C, Y), chosen(How, P, X, Y), !.
refers(plain, P, X, Y) :- user:at(P, X, N), M is N - 1, user:subject(P, M, Y), !.
refers(typed, P, X, Y) :- user:at(P, X, N), M is N - 1, user:subject(P, M, Y), fits(P, X, Y), !.
refers(fallback, P, X, Y) :- candidate(P, X, C), noun_for(P, C, Y), fits(P, X, Y), !.

candidate(P, X, C) :- user:within(P, X, C).
candidate(P, X, C) :- user:at(P, X, N), Last is N - 1, between(0, Last, Back), M is Last - Back,
                      ( user:subject(P, M, C) ; user:object(P, M, C) ).

place_to_look(P, X, own(N)) :- user:at(P, X, N).
place_to_look(P, X, sentence(M)) :- user:at(P, X, N), Last is N - 1, between(0, Last, Back), M is Last - Back.

seen_in(own(_), P, X, C) :- user:within(P, X, C).
seen_in(own(N), P, X, C) :- user:subject(P, N, C), C < X, \+ user:within(P, X, C).
seen_in(sentence(M), P, _, C) :- user:subject(P, M, C).
seen_in(sentence(M), P, _, C) :- user:object(P, M, C).
seen_in(sentence(M), P, _, C) :- user:noun(P, M, C), \+ user:subject(P, M, C), \+ user:object(P, M, C).

noun_by_type(P, C, Y) :- user:pronoun(P, C, _), !, refers(by_type, P, C, Y).
noun_by_type(_, C, C).

chosen(sure, P, X, Y) :- fits(P, X, Y), user:pronoun(P, X, W), user:type(P, Y, T), sure(W, T).
chosen(maybe, P, X, Y) :- fits(P, X, Y), user:type(P, Y, unknown).
sure(he, person).      sure(she, person).
sure(it, T) :- memberchk(T, [thing, org, place]).
sure(they, T) :- memberchk(T, [person, thing, org, place]).

noun_for(P, C, Y) :- user:pronoun(P, C, _), !, refers(fallback, P, C, Y).
noun_for(_, C, C).

fits(P, X, Y) :- \+ user:pronoun(P, Y, _), user:pronoun(P, X, W), user:type(P, Y, T), user:number(P, Y, Num), fit(W, T, Num).
fit(he, T, one) :- memberchk(T, [person, unknown]).
fit(she, T, one) :- memberchk(T, [person, unknown]).
fit(it, T, one) :- \+ memberchk(T, [person, time, pointer]).
fit(they, T, many) :- \+ memberchk(T, [time, pointer]).
fit(they, org, one).          % a company or a team can be "they"

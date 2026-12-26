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
%   type(P, X, person|other|unknown)      number(P, X, one|many)

:- module(pronouns, [refers/4]).
:- dynamic([user:subject/3, user:object/3, user:within/3, user:at/3, user:pronoun/3, user:type/3, user:number/3]).

%% refers(+Way, +P, +X, -Y): the first noun that the way finds.
%  plain     the subject of the sentence before, whatever it is
%  typed     the same, but it has to fit: he is a person, it is not, they are many
%  fallback  a pronoun that isn't the subject takes its own clause's subject first, then the
%            sentence before, then the one before that. In a sentence the subject comes before the object:
%            "The blue table is my favorite. It ..." and "I have a blue table. It ..." (John's examples). A pronoun found on the way is looked up too.
refers(plain, P, X, Y) :- user:at(P, X, N), M is N - 1, user:subject(P, M, Y), !.
refers(typed, P, X, Y) :- user:at(P, X, N), M is N - 1, user:subject(P, M, Y), fits(P, X, Y), !.
refers(fallback, P, X, Y) :- candidate(P, X, C), noun_for(P, C, Y), fits(P, X, Y), !.

candidate(P, X, C) :- user:within(P, X, C).
candidate(P, X, C) :- user:at(P, X, N), Last is N - 1, between(0, Last, Back), M is Last - Back,
                      ( user:subject(P, M, C) ; user:object(P, M, C) ).

noun_for(P, C, Y) :- user:pronoun(P, C, _), !, refers(fallback, P, C, Y).
noun_for(_, C, C).

fits(P, X, Y) :- \+ user:pronoun(P, Y, _), user:pronoun(P, X, W), user:type(P, Y, T), user:number(P, Y, Num), fit(W, T, Num).
fit(he, T, one) :- T \== other.
fit(she, T, one) :- T \== other.
fit(it, T, one) :- T \== person.
fit(they, _, many).
fit(they, other, one).          % a company or a team can be "they"

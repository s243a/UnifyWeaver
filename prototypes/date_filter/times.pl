% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% times.pl: when did it happen? Read from the sentence's own words, compared as periods.
%
%   word(S, I, Lower, Pos, Dep, Head)     one word of sentence S, linked by spaCy
%   ask(Q, S, Verb, From, To)             was it so at some time from From to To?
%   answer(S, Verb, From, To, Answer, Rule)   yes, no, or unknown. No date for the verb is unknown and never no.
%
% A day is Year*372 + (Month-1)*31 + Day, which keeps the order and needs no calendar.
:- use_module(library(lists)).
:- dynamic word/6, ask/5.
:- discontiguous word/6, ask/5, own/4.

day(Y, M, D, N) :- N is Y*372 + (M-1)*31 + D.
year_period(Y, A, B) :- day(Y, 1, 1, A), day(Y, 12, 31, B).
always(-1000000000, 1000000000).

% ---- Dates: date(S, First, Last, From, To) covers the words First..Last -------------------------------------
number_of(W, N) :- atom(W), atom_codes(W, Cs), Cs \= [], forall(member(C, Cs), code_type(C, digit)), atom_number(W, N).
number_of(W, N) :- small(W, N).
small(one, 1). small(two, 2). small(three, 3). small(four, 4). small(five, 5). small(six, 6). small(seven, 7).
small(eight, 8). small(nine, 9). small(ten, 10). small(eleven, 11). small(twelve, 12). small(a, 1). small(an, 1).
year(W, Y) :- atom_length(W, 4), number_of(W, Y), Y >= 1000, Y =< 2099.
decade(W, Y) :- atom_concat(Z, s, W), year(Z, Y), 0 is Y mod 10.
month(M, N) :- nth1(N, [january, february, march, april, may, june, july, august, september, october, november, december], M).

w(S, I, W) :- word(S, I, W, _, _, _).
% The longest reading that ends at a year comes first, so "3 May 1990" is a day and not also the year.
date(S, F, L, A, B) :- w(S, L, W), ( year(W, Y) -> dated(S, L, Y, F, A, B) ; decade(W, Y), L0 is L-1, part(S, L0, Y, F, A, B) ).
date(S, F, L, A, B) :- w(S, L, century), F is L-1, w(S, F, O), ordinal(O, N), Y0 is (N-1)*100+1, Y1 is N*100,
    year_period(Y0, A, _), year_period(Y1, _, B).
dated(S, L, Y, F, A, B) :- I1 is L-1, I2 is L-2, I3 is L-3,
    (   w(S, I1, M), month(M, N), w(S, I2, D), number_of(D, DD), DD =< 31 -> F = I2, day(Y, N, DD, A), B = A
    ;   w(S, I1, ','), w(S, I2, D), number_of(D, DD), DD =< 31, w(S, I3, M), month(M, N) -> F = I3, day(Y, N, DD, A), B = A
    ;   w(S, I1, M), month(M, N) -> F = I1, day(Y, N, 1, A), day(Y, N, 31, B)
    ;   F = L, year_period(Y, A, B) ).
part(S, I, Y, F, A, B) :- w(S, I, P), thirds(P, X, Z), !, F = I, Y0 is Y+X, Y1 is Y+Z, year_period(Y0, A, _), year_period(Y1, _, B).
part(_, I, Y, F, A, B) :- F is I+1, Y1 is Y+9, year_period(Y, A, _), year_period(Y1, _, B).
thirds(early, 0, 4). thirds(mid, 3, 7). thirds(late, 5, 9).
ordinal(O, N) :- member(X, [th, st, nd, rd]), atom_concat(Z, X, O), number_of(Z, N).

% ---- Phrases: phrase(S, Prep, Kind, Rule). Kind is in(From, To), somewhere inside, or through(From, To), all along.
before_it(S, F, P, W) :- P0 is F-1, w(S, P0, W0), ( memberchk(W0, [the, early, mid, late, around, about, circa, '-']) -> before_it(S, P0, P, W) ; P = P0, W = W0 ).
after_it(S, L, N, W) :- N is L+1, w(S, N, W).

phrase(S, P, Kind, Rule) :- date(S, F, L, A, B), before_it(S, F, P, W), phrase(W, S, P, L, A, B, Kind, Rule).
phrase(W, S, _, L, A, _, through(A, B2), from_to) :- memberchk(W, [from]), second(S, L, [to, until, till, through, '–', '-', '—'], B2), !.
phrase(between, S, _, L, A, _, in(A, B2), between) :- second(S, L, [and], B2), !.
phrase(from, _, _, _, A, _, through(A, B), from) :- !, always(_, B).
phrase(since, _, _, _, A, _, through(A, B), since) :- !, always(_, B).
phrase(W, _, _, _, _, B, up_to(B), until) :- memberchk(W, [until, till]), !.
phrase(before, _, _, _, A, _, in(X, A1), before) :- !, always(X, _), A1 is A-1.
phrase(after, _, _, _, _, B, in(B1, X), after) :- !, always(_, X), B1 is B+1.
phrase(by, _, _, _, _, B, in(X, B), by) :- !, always(X, _).
phrase(W, _, _, _, A, B, in(A, B), in) :- memberchk(W, [in, on, during, at, of]).
second(S, L, Ws, B2) :- after_it(S, L, N, W), memberchk(W, Ws), N1 is N+1, date(S, F2, _, _, B2), F2 >= N1, F2 =< N1+2, !.

% ---- Which phrase belongs to the verb? Rules in order. Each names itself. ------------------------------------
verb(S, V) :- word(S, V, _, Pos, _, _), memberchk(Pos, [verb, aux]).
up(S, I, H) :- word(S, I, _, _, D, H), D \= root, H \= I.
own(S, V, K, own(R)) :- phrase(S, P, K, R), R \= after_name, up(S, P, V), \+ w(S, P, of).
% "He was president of the club from 1990 to 1995": the date hangs on a noun that hangs on the verb.
through_noun(S, V, K, noun(R)) :- phrase(S, P, K, R), \+ w(S, P, of), up(S, P, N), word(S, N, _, NP, _, _), memberchk(NP, [noun, propn, num, adj]),
    climb(S, N, V, 3).
climb(S, N, V, _) :- up(S, N, V), verb(S, V), !.
climb(S, N, V, K) :- K > 0, up(S, N, N1), \+ verb(S, N1), K1 is K-1, climb(S, N1, V, K1).
% "In 1990 he founded a club and sold his house": a date in front covers the joined verbs.
in_front(S, V, K, front(R)) :- word(S, V, _, _, conj, V0), verb(S, V0), phrase(S, P, K, R), up(S, P, V0), P < V0.
% "founded in 1950 and closed ten years later": counted from the verb before it.
later(S, V, in(A1, B1), later) :- w(S, L, W), memberchk(W-Sign, [later-1, afterwards-1, earlier-(-1)]), Y is L-1, w(S, Y, U), memberchk(U, [year, years]),
    N0 is L-2, w(S, N0, NW), number_of(NW, N), below(S, L, V, 4), verb(S, V0), V0 < V,
    \+ ( verb(S, V1), V1 > V0, V1 < V, timed0(S, V1, _, _) ), timed0(S, V0, in(A, B), _), A1 is A+Sign*N*372, B1 is B+Sign*N*372.
below(S, I, V, K) :- K > 0, up(S, I, H), ( H = V -> true ; K1 is K-1, below(S, H, V, K1) ).
timed0(S, V, K, R) :- own(S, V, K, R), !.
timed0(S, V, K, R) :- through_noun(S, V, K, R).

% "He sang there in May 2015 and again in 2018": a joined date belongs where the first one does.
joined(S, P, P1) :- up(S, P, P1), word(S, P, _, _, conj, P1).
own(S, V, K, own(R)) :- phrase(S, P, K, R), joined(S, P, P1), up(S, P1, V), verb(S, V).
% "As of April 2020 he was under investigation."
as_of(S, V, in(A, B), as_of) :- date(S, F, _, A, B), P is F-1, w(S, P, of), P0 is P-1, w(S, P0, as), verb(S, V), climb(S, P, V, 3).
% "At the 1964 Winter Olympics he competed", "the 2004 Pulitzer Prize he shared": the year is in the name of the event.
named(S, V, in(A, B), named) :- date(S, F, F, A, B), up(S, F, N), N > F, word(S, N, _, NP, _, _), memberchk(NP, [noun, propn]),
    P is F-1, w(S, P, the), climb(S, N, V, 2).
% "Ernst Ruhmer (15 April 1878 - 8 April 1913) was a physicist": whatever he was, it lies within his life.
life(S, V, in(A, B), life) :- date(S, F, L, A, _), O is F-1, w(S, O, '('), D is L+1, w(S, D, X), memberchk(X, ['–', '-', '—']), F2 is D+1,
    date(S, F2, L2, _, B), C is L2+1, w(S, C, ')'), V > C, \+ ( verb(S, V0), V0 < O, up(S, O, V0), V0 \= V ), !.

timed(S, V, Ks) :- member(G, [own, as_of, later, through_noun, named, in_front, life]), findall(K-R, call(G, S, V, K, R), Ks0), Ks0 \= [], !, sort(Ks0, Ks).

% ---- The answer ----------------------------------------------------------------------------------------------
holds(in(A, B), F, T, yes) :- F =< A, B =< T, !.
holds(in(A, B), F, T, no) :- ( B < F ; T < A ), !.
holds(through(A, B), F, T, no) :- ( B < F ; T < A ), !.
holds(through(_, _), _, _, yes) :- !.
holds(up_to(B), F, _, no) :- B < F, !.
holds(up_to(B), F, T, yes) :- F =< B-372, T >= B-372, !.
holds(_, _, _, unknown).

% Several dates of one verb: "sang there in 2015 and again in 2018" is so in both years, so one yes is enough.
answer(S, V, F, T, Answer, Rule) :- timed(S, V, Ks), !, findall(X, (member(K-_, Ks), holds(K, F, T, X)), Xs0), sort(Xs0, Xs),
    Ks = [_-Rule|_], ( memberchk(yes, Xs) -> Answer = yes ; Xs = [X] -> Answer = X ; Answer = unknown ).
% No date is linked to the verb. If every date of the sentence gives the same answer, it doesn't matter which one it is.
answer(S, _, F, T, Answer, whichever) :- findall(X, (any_date(S, K), holds(K, F, T, X)), Xs0), sort(Xs0, [Answer]), Answer \= unknown, !.
answer(_, _, _, _, unknown, no_date).
any_date(S, in(A, B)) :- setof(L-X-Y, F^longest(S, F, L, X, Y), Ds), member(_-A-B, Ds).
longest(S, F, L, A, B) :- date(S, F, L, A, B).

main :- current_prolog_flag(argv, [File|_]), consult(File),
    forall(ask(Q, S, V, F, T), ( answer(S, V, F, T, A, R) -> format("~w\t~w\t~w~n", [Q, A, R]) ; format("~w\tunknown\terror~n", [Q]) )).

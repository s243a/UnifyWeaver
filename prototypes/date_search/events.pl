% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% events.pl: ../date_filter/times.pl, which stays as it was tested, and what its mistakes taught.
%
%   list     "in 1974 and 1977": a date without a word of its own takes the word of the date before it
:- discontiguous phrase/4.
:- include('../date_filter/times.pl').

joins(W) :- memberchk(W, [',', and, or, '&', again, then, also, the, early, mid, late]).
back(S, I, L) :- w(S, I, W), joins(W), I0 is I-1, ( date(S, _, I0, _, _) -> L = I0 ; back(S, I0, L) ).
% The word that the first date of a list has.
listed(S, F, P) :- I is F-1, back(S, I, L), once(( date(S, F0, L, _, _), \+ ( date(S, F1, L, _, _), F1 < F0 ) )),
    before_it(S, F0, P0, W), ( memberchk(W, [in, on, during, at]) -> P = P0 ; listed(S, F0, P) ).
phrase(S, P, in(A, B), list) :- date(S, F, L, A, B), \+ ( date(S, F1, L, _, _), F1 < F ), listed(S, F, P).

% Tried and left out: turning a no into unknown when some date that would say yes belongs to no other verb. On the used statements
% that took away 9 wrong answers and about 70 right ones.
run :- current_prolog_flag(argv, [File|_]), consult(File), every(E),
    forall(ask(Q, S, V, F, T), (
        answer(S, V, F, T, E, A, R),
        findall(P=X, (mention(S, P, K), holds(K, F, T, X)), Ms0), sort(Ms0, Ms),
        format("~w\t~w\t~w\t~w\t~w~n", [Q, A, R, A, Ms]) )).

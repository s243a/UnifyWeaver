% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Today's rules for dates, lengths and amounts stop at the first rule that answers. This asks every rule on its own, and keeps all it finds.
% No rule is changed: load it beside times.pl, lengths.pl or amounts.pl.
%
%   question  today's answer  today's rule  [rule=yes or no or unknown, ...]
dates :- facts, every(E), forall(ask(Q, S, V, F, T), ( answer(S, V, F, T, E, A, R),
    findall(G=X, ( member(G, E), timed(S, V, [G], Ks), member(K0-R0, Ks), lasts(S, V, K0, R0, K), holds(K, F, T, X) ), W), line(Q, A, R, W) )).
lengths_all :- facts, forall(ask(Q, S, V, Way, N), ( long(S, V, Way, N, A, R),
    findall(G=X, ( member(G, [own, noun, bracket, inside, front]), ( G = bracket -> R0 = G ; R0 =.. [G, _] ), lasted(S, V, L, R0), fits(Way, N, L, X) ), W), line(Q, A, R, W) )).
amounts_all :- facts, forall(ask(Q, S, T, P, Way, N), ( answer(S, T, P, Way, N, A, R),
    findall(G=X, ( member(G, [noun, subject, front, bracket, same, of, above]), has(S, T, P, B, G), fits(Way, N, B, X) ), W), line(Q, A, R, W) )).
facts :- current_prolog_flag(argv, [File|_]), consult(File).
line(Q, A, R, W0) :- sort(W0, W), format("~w\t~w\t~w\t~w~n", [Q, A, R, W]).

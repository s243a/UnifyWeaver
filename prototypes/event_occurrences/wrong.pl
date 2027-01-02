% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% wrong.pl: wrong versions of occurrences.pl, each with one part replaced. cases.py shows that every one of them fails a case.
:- use_module(library(lists)).

wrong(right).
% All dates under one verb are dates of one event, so two that differ are a contradiction.
wrong(one_verb_one_event) :- instead(occurs/4, [
    ( occurs(S, V, What, [occ(V-1, 0, 1000, Ks)]) :- dates(What, S, V, Ds), findall(K, member(d(_, _, K), Ds), Ks) )]), instead(verdict/4, [
    ( verdict([Id-differ], _, contradiction, Id) :- ! ), ( verdict([Id-yes], _, for, Id) :- ! ), ( verdict([Id-no], _, against, Id) :- ! ), verdict(_, _, silent, too_rough)]).
% Where it isn't clear which one is meant, the first one it is.
wrong(guesses_the_first) :- instead(meant/4, [meant(_, _, [O|_], all([O]))]), instead(undated/4, [( undated(_, _, _, _) :- fail )]).
% A mention is the word that it was read at, so two mentions are always two events.
wrong(never_the_same) :- instead(second_mention/3, [( second_mention(_, _, _) :- fail )]).
% Every noun made from the verb is the same event, whoever's it is.
wrong(same_word_same_event) :- instead(second_mention/3, [( second_mention(S, V, N) :- verb(S, V), w(S, V, W), word(S, N, X, noun, _, _), N \= V, made_from(W, X) )]).
% What the sentence tells is all that ever happened.
wrong(told_is_all) :- clauses_of(verdict(_, _, _, _), Cs), findall(C, ( member(C0, Cs), C0 = (H :- _), arg(2, H, R), R \== ever, ( R == this, C0 = (verdict(Xs, this, A, W) :- B) -> C = (verdict(Xs, _, A, W) :- B) ; C = C0 ) ), New), instead(verdict/4, New).

clauses_of(H, Cs) :- findall((H :- B), clause(H, B), Cs).
instead(P, Cs) :- abolish(P), maplist(assertz, Cs).

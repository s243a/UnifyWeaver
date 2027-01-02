% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% wrong.pl: wrong versions of occurrences.pl, each with one part replaced. cases.py shows that every one of them fails a case.
:- use_module(library(lists)).
:- dynamic given/4.

wrong(right).
% All dates under one verb are dates of one event, so two that differ are a contradiction.
wrong(one_verb_one_event) :- instead(occurs/4, [
    ( occurs(S, V, What, [occ(V-1, 0, 1000, Ks)]) :- dates(What, S, V, Ds), findall(K, member(d(_, _, K), Ds), Ks) )]), before(verdict/4, [( verdict(_, [Id-differ], contradiction, Id) :- ! )]).
% Where it isn't clear which one is meant, the first one it is.
wrong(guesses_the_first) :- instead(meant/4, [meant(_, _, [O|_], all([O]))]), instead(undated/4, [( undated(_, _, _, _) :- fail )]).
% A mention is the word that it was read at, so two mentions are always two events, declared or not.
wrong(never_the_same) :- instead(same/4, [( same(_, _, _, _) :- fail )]).
% Every noun made from the verb is surely the same event, whoever's it is, and whatever is said of it.
wrong(same_word_same_event) :- instead(same/4, [( same(S, V, N, declared) :- verb(S, V), w(S, V, W), word(S, N, X, noun, _, _), N \= V, made_from(W, X) )]).
% A date at a second mention counts also where it is the date of a plan, or denied.
wrong(plan_is_fact) :- instead(stated/2, [stated(_, _)]), before(at_mention/4, [( at_mention(when(_, _), S, N, K) :- phrase(S, P, K, _), up(S, P, N) )]).
% What the sentence tells is all that ever happened.
wrong(told_is_all) :- before(verdict/4, [( verdict(ever, Xs, against, Ids) :- all_are(no, Xs, Ids), ! )]).
% A conflict about one occurrence is a contradiction for "did it ever happen" too.
wrong(conflict_is_ever) :- before(other_mention/9, [( other_mention(ever, S, V, Ws, What, Os, Xs, State, Why) :- !, other_mention(any, S, V, Ws, What, Os, Xs, State, Why) )]).
% "This one" is answered like "any of them".
wrong(this_is_any) :- before(verdict/4, [( verdict(this, Xs, State, Why) :- !, verdict(any, Xs, State, Why) )]).
% "In 1962 or 1964" says that it was so in both.
wrong(or_is_and) :- before(sign/3, [( sign(What, either(Ks), X) :- !, sign(What, several(Ks), X) )]).

before(P, New) :- P = N/A, functor(H, N, A), clauses_of(H, Old), append(New, Old, Cs), instead(P, Cs).
clauses_of(H, Cs) :- findall((H :- B), clause(H, B), Cs).
instead(P, Cs) :- abolish(P), maplist(assertz, Cs).

% The cases, each with its own declaration that two words tell of the same event, if it has one.
cases :- current_prolog_flag(argv, [File|_]), consult(File), forall(asked(Q, S, V, Ws, What, Reading), (
    retractall(same_event(_, _, _)), forall(given(Q, S, V, N), assertz(same_event(S, V, N))), reply(S, V, Ws, What, Reading, A, Why), format("~w\t~w\t~w~n", [Q, A, Why]) )).

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% More bare frames, for ways of saying who did what to whom that ../related_words/frames.pl can't read. They were written from the right
% statements that it missed in the test of ../fuller_frames. It is loaded and stays as it is; these rules only add to it.
% Three more rules were tried and taken out again, because they read almost nothing right (README.md).

:- module(more, [more/7]).
:- use_module(library(lists)).
:- discontiguous added/6.
:- dynamic([user:party/4, user:nation/2, user:type/3]).

w(S, I, Lower, Lemma, Pos) :- user:word(S, I, Lower, Lemma, Pos).
l(S, C, Name, H) :- user:link(S, C, Name, H).
prep(S, H, P, X) :- frames:reaches(S, H, _, X), l(S, X, pobj, I), l(S, I, _, H), w(S, I, P, _, _).

%% more(+S, -Rule, -Frame, -Side, -X, -Y, -Grip)
%  The same conditions as frames:frame/6: the searched name is one party, the other is named, and nothing denies the act.
more(S, Rule, Frame, Side, X, Y, Grip) :-
    added(Rule, S, E, Frame, A, B), A \== B,
    (   Side = a, X = A, Y = B ; Side = b, X = B, Y = A ),
    fallback_rules:holds(S, side, X), \+ fallback_rules:holds(S, side, Y), fallback_rules:named(S, Y),
    fallback_rules:status(S, E, no_sign_against), \+ frames:not_done(S, E), \+ frames:someone_else(S, E),
    ( fallback_rules:is_the_name(S, X) -> Grip = name ; Grip = phrase ).

% ---------------------------------------------------------------------------
% Gap 1. An amount stands where the older rules want a noun.
% ---------------------------------------------------------------------------
% "Thailand exported $1.6 million in goods to North Korea": it exported goods.
added(amount, S, V, thing(V, G, P), A, B) :- pays(S, V, N, A), goods(S, N, G),
                                             member(H, [V, N, G]), prep(S, H, P, B), B \== G.
% "The U.S. has given more than $13.5 billion to Ukraine".
added(amount, S, V, money(V, P), A, B) :- pays(S, V, N, A), \+ goods(S, N, _), member(H, [V, N]), prep(S, H, P, B), memberchk(P, [to, for, into, from, on, towards, toward]).
% "Italian borrowers owed French banks $366 billion".
added(amount, S, V, owed(V), A, B) :- pays(S, V, _, A), l(S, B, dative, V), \+ w(S, B, _, _, 'ADP').

goods(S, N, G) :- l(S, In, prep, N), w(S, In, W, _, _), memberchk(W, [in, of, worth]), l(S, G, pobj, In), w(S, G, _, _, 'NOUN'), \+ user:type(S, G, time).
pays(S, V, N, A) :- frames:doer(S, V, A), l(S, N, dobj, V), user:type(S, N, money).

% ---------------------------------------------------------------------------
% Gap 2. A noun with both sides around it.
% ---------------------------------------------------------------------------
% "Exports to Kenya from Pakistan", "flights from Italy to Malta".
added(two_sides, S, N, two(N, P), A, B) :- nominal(S, N), prep(S, N, from, A), prep(S, N, P, B), towards(P).
added(two_sides, S, N, two(N, P), A, B) :- nominal(S, N), prep(S, N, P, B), towards(P), prep(S, B, from, A).
% "After a defeat against Algeria, Tunisia won the title".
added(nobodys, S, N, n(N, P), A, B) :- nominal(S, N), \+ frames:whose(S, N, _), \+ l(S, _, poss, N), and_so_on(S, N0, N), l(S, N0, pobj, When), l(S, When, prep, V), w(S, When, W, _, _),
                                       memberchk(W, [after, with, despite, following, in]), l(S, A, nsubj, V), prep(S, N, P, B), memberchk(P, [over, against, to]).

% ---------------------------------------------------------------------------
% Gap 3. Only what was moved is said, and where, but not who did it.
% ---------------------------------------------------------------------------
% "British soldiers were deployed to Rwanda", "the products from Japan were shipped to Taiwan", "6,000 Rwandan soldiers deployed in the Congo".
added(moved, S, V, moved(V, N, P), A, B) :- goes(S, V, N), belongs(S, N, A), prep(S, V, P, B), somewhere(P).
% "Two Syrians were arrested in Germany".
added(moved, S, V, moved(V, P), N, B) :- goes(S, V, N), user:nation(S, N), w(S, N, _, _, Pos), memberchk(Pos, ['NOUN', 'PROPN']), prep(S, V, P, B), somewhere(P).
% "Kenya had troops deployed in Somalia".
added(moved, S, V, moved(V, N, P), A, B) :- goes(S, V, N), l(S, N, Name, Had), memberchk(Name, [dobj, nsubjpass]), w(S, Had, _, have, _), l(S, V, acl, N), l(S, A, nsubj, Had), prep(S, V, P, B), somewhere(P).

goes(S, V, N) :- fallback_rules:verbal(S, V), fallback_rules:subject(S, V, N, passive), \+ l(S, _, agent, V), \+ stays(S, V).
% "Its offices are located in Italy": nothing was moved.
stays(S, V) :- w(S, V, W, _, _), memberchk(W, [located, headquartered, based, related, situated, used, traced, categorized, archived, discussed, ruled, said, known]).
belongs(S, N, A) :- w(S, N, _, _, 'NOUN'), ( frames:whose(S, N, A) ; member(P, [from, of]), prep(S, N, P, A) ).

towards(P) :- memberchk(P, [to, into, in, for, against, on, over, onto, towards, toward]).
somewhere(P) :- memberchk(P, [to, into, in, on, onto, at, from, across, inside, within, throughout, against]).
nominal(S, N) :- w(S, N, _, _, 'NOUN').
and_so_on(_, N, N).
and_so_on(S, N, M) :- l(S, K, conj, N), and_so_on(S, K, M).

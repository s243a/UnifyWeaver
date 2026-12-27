% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% What a sentence claims, denies, or only mentions, and whether one sentence
% settles another. read.py gives the words, the parse and the roles.
%
% Each event in a sentence gets one mark:
%   pos    the sentence claims it happened
%   neg    the sentence claims it did not
%   none   it is only mentioned: said, wanted, supposed, or unknown
% An unknown outer word gives none, so not knowing a word can make an answer
% `open`, but never `no`.
%
% "Did not V because ..." has two readings. Each gets its own marks, and if
% they give different answers, the answer is `depends`.

:- use_module(library(http/json)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(claim_words).

:- dynamic tok/7, role/4.
%  tok(Sentence, I, Word, Lemma, Tag, Dep, Head)    Head is -1 for the root
%  role(Sentence, I, Doer, Acted)                   '' if not said

% ---------------------------------------------------------------------------
% Events, and how one hangs off another
% ---------------------------------------------------------------------------

event(S, E) :-
    tok(S, E, _, L, Tag, Dep, _), \+ memberchk(Dep, [aux, auxpass, amod, compound, prep, mark]),
    (   verb(S, E), L \== be -> true
    ;   L == be, sub_atom(Tag, 0, 1, _, 'V') ).

verb(S, E) :- tok(S, E, _, _, Tag, _, _), sub_atom(Tag, 0, 1, _, 'V').

kid(S, H, K, Dep) :- tok(S, K, _, _, _, Dep, H).

% "was hungry" is the event hungry.
word(S, E, W) :-
    tok(S, E, _, L, _, _, _),
    (   L == be, kid(S, E, K, D), memberchk(D, [acomp, attr, oprd]) -> tok(S, K, _, W, _, _, _)
    ;   W = L ).

% The words that belong to an event itself: its own children, and those of "hungry".
own(S, E, K, Dep) :- kid(S, E, K, Dep).
own(S, E, K, Dep) :- tok(S, E, _, be, _, _, _), kid(S, E, A, D), memberchk(D, [acomp, attr, oprd]), kid(S, A, K, Dep).

% The event above, and the word between if there is one ("without" chasing).
above(S, E, P, Via) :- tok(S, E, _, _, _, _, H), H >= 0, up(S, H, P, Via0), ( Via0 = [V | _] -> Via = V ; Via = E ).
up(S, H, H, []) :- event(S, H), !.
up(S, H, P, [H | Via]) :- tok(S, H, _, _, _, _, H2), H2 >= 0, up(S, H2, P, Via).

mark(S, E, M) :- member(Kind, [only_if, joins, that]), mark(Kind, S, E, M), !.      % "as if" is an if

mark(Kind, S, E, M) :-
    own(S, E, K, D), memberchk(D, [mark, advmod]), tok(S, K, _, M, _, _, _), K < E,
    once(member(Kind-Goal, [only_if-only_if(M), joins-joins(M), that-(M == that)])), call(Goal).

infinitive(S, E) :- own(S, E, K, aux), tok(S, K, to, _, _, _, _), !.

own_subject(S, E) :- own(S, E, _, D), memberchk(D, [nsubj, nsubjpass, expl]), !.

% link(S, E, Parent, Kind)
link(S, E, P, Kind) :-
    above(S, E, P, Via),
    tok(S, E, _, _, Tag, Dep, _), tok(S, Via, _, V, _, _, _), word(S, P, W),
    kind(Dep, Tag, S, E, P, Via, V, W, Kind), !.

kind(conj, Tag, S, _, P, _, _, _, K) :-             % "failed to run and left": left is not under failed
    ( memberchk(Tag, ['VBD', 'VBZ', 'VBP']), infinitive(S, P) -> K = beside ; K = conj ).
kind(relcl, _, S, E, _, _, V, _, K) :- ( mark(S, E, that) -> K = under(that(V)) ; K = joined ).   % "the rumor that"
kind(advcl, _, S, E, _, _, _, _, K) :-
    (   mark(S, E, M), M \== that -> ( only_if(M) -> K = mentioned ; not_because(S, E, M) -> K = mentioned ; K = joined )
    ;   infinitive(S, E) -> K = K1, ( too(S, E) -> K1 = under(to(too)) ; K1 = mentioned )
    ;   own_subject(S, E) -> K = mentioned
    ;   K = joined ).
kind(pcomp, _, S, _, _, Via, V, W, K) :-
    (   ( memberchk(V, [without, than]) ; kid(S, Via, I, _), tok(S, I, instead, _, _, _, _) ) -> K = left_undone
    ;   memberchk(V, [from, in, for]) -> T =.. [V, W], K = under(T)
    ;   joins(V) -> K = joined
    ;   K = under(ing(W)) ).
kind(acl, Tag, S, E, _, _, V, _, K) :-
    (   mark(S, E, that) -> K = under(that(V))
    ;   infinitive(S, E) -> K = mentioned
    ;   memberchk(Tag, ['VBG', 'VBN']) -> K = joined
    ;   K = under(that(V)) ).
kind(_, _, S, E, P, _, _, W, K) :- infinitive(S, E), !,
    ( tok(S, P, _, be, _, _, _), own(S, P, T, advmod), tok(S, T, too, _, _, _, _) -> K = under(to(too)) ; K = under(to(W)) ).
kind(_, 'VBG', S, E, _, _, _, W, under(ing(W))) :- \+ helped(S, E), !.
kind(_, 'VB', S, E, _, _, _, W, under(bare(W))) :- \+ helped(S, E), !.
kind(_, _, S, E, _, _, _, W, under(whether(W))) :- mark(S, E, M), memberchk(M, [if, whether]), !.
kind(Dep, _, _, _, _, _, _, W, under(that(W))) :- memberchk(Dep, [ccomp, csubj, csubjpass, xcomp]).
kind(_, _, _, _, _, _, _, _, mentioned).

helped(S, E) :- own(S, E, _, D), memberchk(D, [aux, auxpass]), !.
too(S, E) :- above(S, E, P, _), own(S, P, T, advmod), tok(S, T, too, _, _, _, _), !.

% "but not because ...": the "not" is about the reason, not the event.
not_because(S, E, because) :- tok(S, B, because, _, _, _, _), kid(S, E, B, _), N is B - 1, tok(S, N, not, _, _, _, _).

% ---------------------------------------------------------------------------
% Marks
% ---------------------------------------------------------------------------

% outer(S, Wide, E, Speaker, Mark): before the event's own "not". Speaker is yes
% while the sentence itself is talking, no inside what somebody said or thought.
outer(S, Wide, E, Speaker, Mark) :-
    (   link(S, E, P, Kind) -> outer(Kind, S, Wide, E, P, Speaker, Mark)
    ;   Speaker = yes, Mark = pos ).

outer(conj, S, Wide, _, P, Sp, M) :- outer(S, Wide, P, Sp, M).
outer(beside, S, Wide, _, P, Sp, M) :- link(S, P, P2, _), outer(S, Wide, P2, Sp, M).
outer(joined, S, Wide, E, P, Sp, M) :- outer(S, Wide, P, Sp, M0), ( memberchk(P-E, Wide) -> M = none ; M = M0 ).
outer(mentioned, S, Wide, _, P, Sp, none) :- outer(S, Wide, P, Sp, _).
outer(left_undone, S, Wide, _, P, Sp, M) :- inner(S, Wide, P, Sp, M0), ( M0 == pos -> M = neg ; M = none ).
outer(under(How), S, Wide, _, P, Sp, M) :-
    inner(S, Wide, P, Sp0, M0),
    (   settles(How, T, D) -> Sp = Sp0, once(member(M0-X, [pos-T, neg-D, none-none])), once(member(X-M, [true-pos, false-neg, none-none]))
    ;   How =.. [Form, W], fact(Form, W, S, P) -> Sp = Sp0, ( Sp0 == yes -> M = pos ; M = none )
    ;   Sp = no, M = none ).

fact(that, W, _, _) :- takes_as_fact(W).
fact(ing, W, _, _) :- takes_as_fact(W).
fact(to, W, S, P) :- takes_as_fact(W), tok(S, P, _, be, _, _, _).       % "was glad to win"

% inner: after it.
inner(S, _, E, yes, M) :- flat, !, ( nots(S, E, N), 1 is N mod 2 -> M = neg ; M = pos ).
inner(S, Wide, E, Sp, M) :-
    outer(S, Wide, E, Sp, M0),
    (   memberchk(E-_, Wide) -> M = M0
    ;   soft(S, E) -> M = none
    ;   nots(S, E, N), 1 is N mod 2 -> flip(M0, M)
    ;   M = M0 ).

flip(pos, neg).
flip(neg, pos).
flip(none, none).

soft(S, E) :- own(S, E, K, D), memberchk(D, [aux, advmod, prep]), tok(S, K, _, L, _, _, _), softens(L), \+ could_not(S, E, L), !.
soft(S, E) :- own(S, E, K, advcl), mark(S, K, M), only_if(M), !.
soft(S, E) :- own(S, E, K, D), memberchk(D, [nsubj, nsubjpass]), \+ negative_noun(S, K), below(S, K, Q), kid(S, Q, N, neg), tok(S, N, not, _, _, _, _), !.   % "not every girl"
soft(S, E) :- own(S, E, K, advmod), kid(S, K, _, neg), !.                    % "no longer", "not often"
soft(S, _) :- tok(S, _, '?', _, _, _, _), !.

could_not(S, E, can) :- own(S, E, _, neg).
could_not(S, E, could) :- own(S, E, _, neg).

nots(S, E, N) :- findall(K, a_not(S, E, K), Ks), sort(Ks, Set), length(Set, N).

a_not(S, E, K) :- own(S, E, K, neg), \+ ( N is K + 1, tok(S, N, because, _, _, _, _) ).
a_not(S, E, K) :- own(S, E, K, D), memberchk(D, [nsubj, nsubjpass, dobj]), negative_noun(S, K).
a_not(S, E, K) :- own(S, E, K, D), memberchk(D, [prep, agent, dative]), kid(S, K, N, pobj), negative_noun(S, N).
a_not(S, E, K) :- own(S, E, K, advmod), tok(S, K, _, L, _, _, _), falls_short(L).
a_not(S, E, or(P)) :-                                    % "did not sing or dance"
    link(S, E, P, conj), \+ own_subject(S, E), own(S, P, C, cc), tok(S, C, _, L, _, _, _), memberchk(L, [or, nor]),
    ( own(S, P, _, neg) -> true ; neither(S, P, _) ).
a_not(S, E, K) :- neither(S, E, K).

neither(S, E, K) :- own(S, E, K, D), memberchk(D, [preconj, cc, advmod, det]), K < E, tok(S, K, _, W, _, _, _), memberchk(W, [neither, nor]), !.      % "neither sang nor danced"

negative_noun(S, K) :- tok(S, K, W, _, _, _, _), memberchk(W, [nobody, nothing, none, neither]), !.
negative_noun(S, K) :- kid(S, K, D, _), tok(S, D, W, _, _, _, _), memberchk(W, [no, neither]), !.
negative_noun(S, K) :- kid(S, K, N, nummod), tok(S, N, one, _, _, _, _), ( kid(S, N, D, neg) ; kid(S, K, D, neg) ), tok(S, D, not, _, _, _, _), !.      % "not one girl"

% The readings: each is a list of Event-Reason pairs where "not" reaches the reason.
readings(_, [[]]) :- flat, !.
readings(S, Rs) :-
    findall(E-R, unclear(S, E, R), Us),
    findall(Wide, sublist_of(Us, Wide), Rs).

sublist_of([], []).
sublist_of([_ | T], R) :- sublist_of(T, R).
sublist_of([X | T], [X | R]) :- sublist_of(T, R).

% "Did not V because ...", with no comma, and the reason last.
unclear(S, E, R) :-
    event(S, E), own(S, E, K, neg), tok(S, K, W, _, _, _, _), W \== never,
    tok(S, B, because, _, _, _, _), B > E, B0 is B - 1, tok(S, B0, W0, _, _, _, _), \+ memberchk(W0, [',', not]),
    (   event(S, R), link(S, R, E, joined), kid(S, R, B, _) -> true
    ;   own(S, E, B, prep), R = B ).

% ---------------------------------------------------------------------------
% What a sentence says, in one reading
% ---------------------------------------------------------------------------

% ev(Word, Doer, Acted, Details, Inside)
form(S, Wide, E, ev(W, Doer, Acted, Details, Inside)) :-
    word(S, E, W), role(S, E, Doers, Acteds), one(Doers, Doer), one(Acteds, Acted),
    findall(D, detail(S, E, D), Ds), sort(Ds, Details),
    findall(M-F, ( \+ flat, event(S, C), link(S, C, E, under(_)), local(S, C, M), form(S, Wide, C, F) ), Is), sort(Is, Inside).

one(Names, Name) :- atomic_list_concat(L, '|', Names), member(Name, L).

% The mark an inner event has by itself: "said that he did not come" is not "said that he came".
local(S, E, M) :- ( soft(S, E) -> M = none ; nots(S, E, N), 1 is N mod 2 -> M = neg ; M = pos ).

% "in the garden", "on Monday", "quickly", but not the roles or another event's words.
detail(S, E, Detail) :-
    own(S, E, K, D), \+ memberchk(D, [nsubj, nsubjpass, dobj, agent, aux, auxpass, neg, mark, punct, cc, conj, advcl, ccomp, xcomp, acomp, attr, expl, relcl, csubj, acl, preconj, det, oprd]),
    tok(S, K, W, L, _, _, _), \+ softens(L), \+ falls_short(L), \+ joins_clause(S, K),
    L \== because,
    (   memberchk(D, [prep, dative])
    ->  findall(N, ( kid(S, K, X, pobj), below(S, X, Y), content(S, Y, N) ), Ns), Ns \== [], Detail = W-Ns
    ;   Detail = L ).
detail(S, E, ever) :- own(S, E, K, neg), tok(S, K, never, _, _, _, _).

joins_clause(S, K) :- tok(S, K, _, L, _, advmod, _), ( joins(L) ; only_if(L) ), !.
below(_, X, X).
below(S, X, Y) :- kid(S, X, Z, D), \+ memberchk(D, [relcl, acl]), below(S, Z, Y).
content(S, Y, L) :- tok(S, Y, _, L, Tag, _, _), sub_atom(Tag, 0, 1, _, T), memberchk(T, ['N', 'J', 'C']).

claims(S, Wide, Claims, Rest) :-
    findall(M-F, ( event(S, E), ( flat -> true ; \+ about_truth(S, E) ), inner(S, Wide, E, _, M), M \== none, form(S, Wide, E, F) ), Cs), sort(Cs, Claims),
    findall(R, rest(S, Wide, R), Rs), sort(Rs, Rest).

% "It was not true that P" says no more than "not P".
about_truth(S, E) :- word(S, E, W), settles(that(W), _, _), event(S, C), link(S, C, E, under(that(W))), !.

% What the claims leave out. The other sentence has to say it too.
rest(_, _, _) :- flat, !, fail.
rest(S, Wide, only(M, F)) :-
    event(S, E), inner(S, Wide, E, _, none), \+ link(S, E, _, under(_)), local(S, E, M0),
    findall(L, ( own(S, E, K, _), tok(S, K, _, L, _, _, _), softens(L) ), M1), M = M0-M1, form(S, Wide, E, F).
rest(S, Wide, nearly(F)) :-
    event(S, E), own(S, E, K, advmod), tok(S, K, _, L, _, _, _), falls_short(L), form(S, Wide, E, F).
rest(S, _, because_of(Ns)) :-
    event(S, E), own(S, E, K, prep), tok(S, K, because, _, _, _, _), findall(N, ( kid(S, K, X, pobj), content(S, X, N) ), Ns).
rest(S, Wide, link(M, F, G)) :-
    event(S, E), link(S, E, P, joined), mark(S, E, M0), form(S, Wide, E, F0), form(S, Wide, P, G0),
    ( M0 == after -> M = before, F = G0, G = F0 ; M = M0, F = F0, G = G0 ).

% ---------------------------------------------------------------------------
% One sentence against another
% ---------------------------------------------------------------------------

% `flat` leaves the claims step out: every event counts as claimed, or as denied
% if it has its own "not", whatever the words around it say.
:- dynamic flat/0.

answer(A, B, Answer) :-
    readings(A, As), readings(B, Bs),
    findall(X, ( member(Ra, As), member(Rb, Bs), claims(A, Ra, Ca, Ea), claims(B, Rb, Cb, Eb), once(settle(Ca, Ea, Cb, Eb, X)) ), Xs),
    sort(Xs, Set), ( Set = [One] -> Answer = One ; Answer = depends ).

settle(Ca, Ea, Cb, Eb, yes) :-
    ( Cb \== [] ; Eb \== [] ),
    forall(member(C, Cb), ( member(D, Ca), follows(D, C) )), forall(member(R, Eb), memberchk(R, Ea)).
settle(Ca, _, Cb, _, no) :- member(C, Ca), member(D, Cb), ( clash(C, D) ; clash(D, C) ).
settle(_, _, _, _, open).

% Saying more settles saying less. With "not" it is the other way round.
follows(pos-More, pos-Less) :- covers(Less, More).
follows(neg-Less, neg-More) :- covers(Less, More), same_time(Less, More).
clash(neg-Less, pos-More) :- covers(Less, More), same_time(Less, More).

covers(ev(W, D1, A1, X1, I1), ev(W, D2, A2, X2, I2)) :-
    ( I1 == [] -> true ; I1 == I2 ),
    ( D1 == '' -> true ; D1 == D2 ), ( A1 == '' -> true ; A1 == A2 ),
    forall(( member(X, X1), X \== ever ), memberchk(X, X2)).

% "Did not" is about one unnamed occasion, so it says nothing about Monday.
same_time(ev(_, _, _, X1, _), ev(_, _, _, X2, _)) :-
    ( memberchk(ever, X1) -> true ; days(X1, D), days(X2, D), ( memberchk(ever, X2) -> fail ; true ) ).
days(Xs, Ds) :- findall(D, ( member(X, Xs), ( X = _-Ns -> member(D, Ns) ; D = X ), day(D) ), Ds0), sort(Ds0, Ds).
day(D) :- memberchk(D, [monday, tuesday, wednesday, thursday, friday, saturday, sunday, yesterday]).

% ---------------------------------------------------------------------------

load(Pairs, Texts) :-
    json_read_dict(user_input, D, []),
    findall(T, ( member(S, D.sentences), atom_string(T, S.text), forall(member(X, S.tokens), store(T, X)) ), Texts),
    findall(A-B, ( member([A0, B0], D.pairs), atom_string(A, A0), atom_string(B, B0) ), Pairs).

store(S, T) :-
    maplist(field(T), [w, l, tag, dep, doer, acted], [W, L, Tag, Dep, Doer, Acted]),
    assertz(tok(S, T.i, W, L, Tag, Dep, T.h)),
    assertz(role(S, T.i, Doer, Acted)).

field(T, Key, Atom) :- get_dict(Key, T, V), atom_string(Atom, V).

main_flat :- assertz(flat), main.
main :- load(Pairs, _), forall(member(A-B, Pairs), ( answer(A, B, X), writeln(X) )).

show :-
    load(_, Texts),
    forall(member(T, Texts),
           ( writeln(T), readings(T, Rs),
             forall(member(R, Rs), ( claims(T, R, C, E), forall(member(X, C), ( write('   '), print(X), nl )),
                                     forall(member(X, E), ( write('   + '), print(X), nl )), writeln('   --') )) )).

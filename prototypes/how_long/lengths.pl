% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% lengths.pl: how long did it last? Worked out from the sentence's own dates and numbers.
%
%   ask(Q, S, Verb, more, N)   did it last for more than N years?  less: for less than N years
%   length_at(S, P, Lo, Hi, Rule)   a length that the sentence gives, at the word P that ties it to the rest. Lo and Hi are bounds in years:
%                              "from 1995 to 1999" is more than 3 and less than 5, "for over ten years" is 10 or more.
%   long(S, Verb, N, Way, Answer, Rule)   yes, no or unknown. No length for this verb is unknown and never no.
%
% Two dates give a length only if the sentence joins them as a start and an end. "Founded in 1950 and sold in 1960" gives none.
:- discontiguous length_at/5, lasted/5.
:- include('../date_filter/times.pl').

endless(1000000).
years(N0, N) :- N is N0/372.

% ---- Lengths --------------------------------------------------------------------------------------------------
% "from 1995 to 1999", "between 1995 and 1999", "from May 1995 until his death in 1999"
length_at(S, P, Lo, Hi, Rule) :- date(S, F, L, A, B), \+ inside(S, F, L), before_it(S, F, P, W), ends_with(W, Ws, Rule), last_date(S, L, Ws, A2, B2), between_them(A, B, A2, B2, Lo, Hi).
% "(1995-1999)", "1995 to 1999" with nothing in front
length_at(S, P1, Lo, Hi, Rule) :- date(S, F, L, A, B), \+ inside(S, F, L), before_it(S, F, P, W), \+ ends_with(W, _, _), \+ ( P >= 0, memberchk(W, [until, till, by, and]) ),
    last_date(S, L, [to, '–', '-', '—'], A2, B2), between_them(A, B, A2, B2, Lo, Hi), tied(S, F, P1, Rule).
% "1995-1999" and "1995-99" in one piece
% A season such as "2011-12" is a name and no length.
length_at(S, P, Lo, Hi, Rule) :- w(S, F, W), member(Dash, ['–', '—', '-']), atomic_list_concat([W1, W2], Dash, W), year(W1, Y1), closing(W2, Y1, Y2), Y2 > Y1, \+ ( Y2 =:= Y1+1, atom_length(W2, 2) ),
    year_period(Y1, A, B), year_period(Y2, A2, B2), between_them(A, B, A2, B2, Lo, Hi), !, tied(S, F, P, Rule).
tied(S, F, P, from_to) :- before_it(S, F, P, W), memberchk(W, [from, during, in, between, of]), !.
tied(_, F, F, range).
closing(W, _, Y) :- year(W, Y), !.
closing(W, Y1, Y) :- atom_length(W, 2), number_of(W, N), Y is Y1//100*100+N.
% "for ten years", "for more than two decades"
length_at(S, P, Lo, Hi, for) :- w(S, U, W), unit(W, Y), counted(S, U, N, F), word(S, P, for, _, _, _), P < F, F-P =< 5, \+ ( between(P, F, I), w(S, I, X), memberchk(X, [',', '(', ')', the, first, last, next]) ), \+ ( P1 is P-4, between(P1, P, I), w(S, I, first) ),
    about(S, P, F, N*Y, Lo, Hi).
ends_with(from, [to, until, till, through, '–', '-', '—'], from_to).
ends_with(between, [and], between).
inside(S, F, L) :- date(S, F1, L1, _, _), F1 =< F, L =< L1, F1-L1 \= F-L.
last_date(S, L, Ws, A2, B2) :- after_it(S, L, N, W), memberchk(W, Ws), N1 is N+1, date(S, F2, L2, A2, B2), \+ inside(S, F2, L2), F2 >= N1,
    ( F2 =< N1+1 -> true ; memberchk(W, [until, till, to]), F2 =< N1+6, before_it(S, F2, _, in), \+ ( between(N1, F2, I), ( verb(S, I) ; w(S, I, X), memberchk(X, [',', ';', and, '(']) ) ) ), !.
between_them(A, B, A2, B2, Lo, Hi) :- A2 >= A, years(max(0, A2-B), Lo), years(B2+1-A, Hi).
unit(years, 1). unit(year, 1). unit(decades, 10). unit(decade, 10). unit(months, 1/12). unit(month, 1/12). unit(weeks, 7/365). unit(week, 7/365). unit(days, 1/365). unit(day, 1/365). unit(centuries, 100). unit(century, 100).
counted(S, U, N, F) :- M is U-1, w(S, M, W), number_of(W, N1), D is U-2, w(S, D, '-'), F is U-3, w(S, F, W2), tens(W2, N2), N is N1+N2, !.
counted(S, U, N, F) :- F is U-1, w(S, F, W), ( number_of(W, N) ; tens(W, N) ), !.
counted(S, U, N, F) :- M is U-1, w(S, M, X), memberchk(X, [full, consecutive, more, long, straight, whole, successive]), F is U-2, w(S, F, W), ( number_of(W, N) ; tens(W, N) ), !.
tens(W, N) :- nth1(I, [ten, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety], W), N is I*10.
tens(W, N) :- nth0(I, [thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen], W), N is I+13.
% A length in words is rounded: a tenth either way, and at least half a year for whole years.
about(S, P, F, E, Lo, Hi) :- X is E, P1 is P+1, F1 is F-1, findall(W, (between(P1, F1, I), w(S, I, W)), Ws),
    (   ( member(W, Ws), memberchk(W, [over, least, exceeding]) ; append(_, [more, than|_], Ws) ) -> Lo = X, endless(Hi)
    ;   ( member(W, Ws), memberchk(W, [nearly, almost, under]) ; append(_, [less, than|_], Ws) ) -> Lo is X*0.7, Hi = X
    ;   ( member(W, Ws), memberchk(W, [about, around, roughly, approximately, some]) -> R is max(X/5, 1) ; R is max(X/10, min(X/2, 1/2)) ), Lo is X-R, Hi is X+R ).

length(S, P, Lo, Hi, R) :- length_at(S, P, Lo, Hi, R), \+ life_of(S, P).

% ---- Whose length is it? ----------------------------------------------------------------------------------------
lasted(S, V, Lo, Hi, own(R)) :- length(S, P, Lo, Hi, R), up(S, P, V), \+ w(S, P, of).
lasted(S, V, Lo, Hi, own(R)) :- length(S, P, Lo, Hi, R), joined(S, P, P1), up(S, P1, V), verb(S, V).
lasted(S, V, Lo, Hi, noun(R)) :- length(S, P, Lo, Hi, R), R \= range, \+ w(S, P, of), up(S, P, N), word(S, N, _, NP, _, _), memberchk(NP, [noun, propn, num, adj]), climb(S, N, V, 3).
% "The Viking was a truck produced by Volvo from 1953 to 1973", "she was a minister who served from 1960 to 1970": what it was, for so long
lasted(S, V, Lo, Hi, inside(R)) :- w(S, V, W), memberchk(W, [was, were]), length(S, P, Lo, Hi, R), R \= range, \+ w(S, P, of), ( up(S, P, V1), verb(S, V1) ; up(S, P, N0), \+ verb(S, N0), climb(S, N0, V1, 2) ),
    V1 \= V, word(S, V1, _, _, D, N), memberchk(D, [acl, relcl]), climb(S, N, V, 2).
% "he led the party (1950-1957)": a range in brackets belongs to the noun before it, and to the verb only if that lasts
lasted(S, V, Lo, Hi, bracket) :- length(S, P, Lo, Hi, range), steady(S, V), up(S, P, N), \+ verb(S, N), climb(S, N, V, 2).
steady(S, V) :- ( lasting(S, V) ; w(S, V, W), memberchk(W, [ruled, reigned, commanded, chaired, edited, directed, coached, managed, headed, governed, presided, belonged, ran, employed, represented]) ).
lasted(S, V, Lo, Hi, front(R)) :- word(S, V, _, _, conj, V0), verb(S, V0), length(S, P, Lo, Hi, R), up(S, P, V0), P < V0.
% "Ernst Ruhmer (1878-1913) was a physicist": his life, and not how long he was one. Nobody gets to see these lengths, the rivals neither.
life_of(S, P) :- opened(S, P, 15, O), N is O-1, word(S, N, _, _, _, _), subject(S, N, 4), !.
% "his mother (1791-1854)", "Basile le Roy (1765-1839)": thirty years or more right after a noun or a name
life_of(S, P) :- O is P-1, w(S, O, '('), N is O-1, word(S, N, _, Pos, _, _), memberchk(Pos, [propn, noun]), length_at(S, P, Lo, _, range), Lo >= 30, !.
opened(S, I, K, O) :- K > 0, I0 is I-1, w(S, I0, W), W \= ')', ( W = '(' -> O = I0 ; K1 is K-1, opened(S, I0, K1, O) ).
subject(S, N, _) :- word(S, N, _, _, D, _), memberchk(D, [nsubj, nsubjpass]), !.
subject(S, N, K) :- K > 0, up(S, N, N1), \+ verb(S, N1), \+ word(S, N1, _, adp, _, _), K1 is K-1, subject(S, N1, K1).

kinds([own, noun, bracket, inside, front]).
long(S, V, Way, N, A, Rule) :- kinds(Ks), member(K, Ks), ( K = bracket -> R = K ; R =.. [K, _] ), findall(X-R, (lasted(S, V, Lo, Hi, R), fits(Way, N, Lo, Hi, X)), Xs0), Xs0 \= [], !, sort(Xs0, Xs), Xs = [_-Rule|_],
    findall(X, member(X-_, Xs), Ys0), sort(Ys0, Ys), ( Ys = [Y] -> A = Y ; A = unknown ).
long(_, _, _, _, unknown, none).
fits(more, N, Lo, Hi, A) :- ( Lo >= N -> A = yes ; Hi =< N -> A = no ; A = unknown ).
fits(less, N, Lo, Hi, A) :- ( Hi =< N -> A = yes ; Lo >= N -> A = no ; A = unknown ).

% Every length of every sentence, and the answers.
lengths :- current_prolog_flag(argv, [File|_]), consult(File), findall(S, word(S, _, _, _, _, _), Ss0), sort(Ss0, Ss),
    forall(( member(S, Ss), findall(P-l(Lo, Hi, R), length(S, P, Lo, Hi, R), Ls0), sort(1, @<, Ls0, Ls), member(P-l(Lo, Hi, R), Ls) ), ( L is float(Lo), H is float(Hi), format("~w\t~w\t~4f\t~4f\t~w~n", [S, P, L, H, R]) )).
answers :- current_prolog_flag(argv, [File|_]), consult(File), forall(ask(Q, S, V, Way, N), ( long(S, V, Way, N, A, R), format("~w\t~w\t~w~n", [Q, A, R]) )).

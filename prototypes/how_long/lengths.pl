% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% lengths.pl: how long did it last? Worked out from the sentence's own dates and numbers.
%
%   ask(Q, S, Verb, more, N)  did it last for more than N years?  less: for less than N years. Both are strict.
%   length(S, P, L, Rule)     a length that the sentence gives, at the word P that ties it to the rest. L is b(Lo, Out, Hi, Out), bounds in years.
%                             Out is open if the bound itself is out: "over ten years" is b(10, open, inf, open), "at least ten" b(10, shut, inf, open).
%                             Dates are counted in days of the calendar, 365.2425 to a year. A bare year may begin on its first day and end on its
%                             last, so "from 1995 to 1999" is between 3 and 5 years.
%   long(S, Verb, Way, N, Answer, Rule)   yes, no or unknown. No length for this verb is unknown and never no.
%
% Two dates give a length only if the sentence joins them as a start and an end. "Founded in 1950 and sold in 1960" gives none.
:- use_module(library(yall)).
:- use_module(library(apply)).
:- dynamic person/2.
:- discontiguous length_at/4, lasted/4, person/2.
:- include('../date_filter/times.pl').

% The date filter's numbers keep the order of days and are no calendar. This is the real day: the first and the last moment of a period.
starts_on(N, J) :- Y is (N-1)//372, M is ((N-1) mod 372)//31+1, D is (N-1) mod 31+1, calendar(Y, M, D, J).
ends_on(N, J) :- ( (N-1) mod 31 =:= 30 -> N1 is N+1, starts_on(N1, J) ; starts_on(N, J0), J is J0+1 ).
calendar(Y, M, D, J) :- A is (14-M)//12, Y1 is Y+4800-A, M1 is M+12*A-3, J is D+(153*M1+2)//5+365*Y1+Y1//4-Y1//100+Y1//400-32045.
between_them(A, B, A2, B2, b(Lo, shut, Hi, shut)) :- A2 >= A, starts_on(A, FA), ends_on(B, LA), starts_on(A2, FB), ends_on(B2, LB),
    Lo is max(0.0, (FB-LA)/365.2425), Hi is float((LB-FA)/365.2425).

% ---- Lengths --------------------------------------------------------------------------------------------------
% "from 1995 to 1999", "between 1995 and 1999", "from May 1995 until his death in 1999"
length_at(S, P, L, Rule) :- date(S, F, E, A, B), \+ inside(S, F, E), before_it(S, F, P, W), ends_with(W, Ws, Rule), last_date(S, E, Ws, A2, B2), between_them(A, B, A2, B2, L).
% "(1995-1999)", "1995 to 1999" with nothing in front
length_at(S, P1, L, Rule) :- date(S, F, E, A, B), \+ inside(S, F, E), before_it(S, F, P, W), \+ ends_with(W, _, _), \+ ( P >= 0, memberchk(W, [until, till, by, and]) ),
    last_date(S, E, [to, '–', '-', '—'], A2, B2), between_them(A, B, A2, B2, L), tied(S, F, P1, Rule).
% "1995-1999" and "1995-99" in one piece. A season such as "2011-12" is a name and no length.
length_at(S, P, L, Rule) :- w(S, F, W), pair(W, Y1, Y2), year_period(Y1, A, B), year_period(Y2, A2, B2), between_them(A, B, A2, B2, L), tied(S, F, P, Rule).
% "for ten years", "for more than two decades"
length_at(S, P, L, for) :- w(S, U, W), unit(W, Y), counted(S, U, N, F), word(S, P, for, _, _, _), P < F, F-P =< 5,
    \+ ( between(P, F, I), w(S, I, X), memberchk(X, [',', '(', ')', the, first, last, next]) ), \+ ( P1 is P-4, between(P1, P, I), w(S, I, first) ), about(S, P, F, N*Y, L).

ends_with(from, [to, until, till, through, '–', '-', '—'], from_to).
ends_with(between, [and], between).
pair(W, Y1, Y2) :- member(Dash, ['–', '—', '-']), atomic_list_concat([W1, W2], Dash, W), year(W1, Y1), closing(W2, Y1, Y2), Y2 > Y1, \+ ( Y2 =:= Y1+1, atom_length(W2, 2) ), !.
closing(W, _, Y) :- year(W, Y), !.
closing(W, Y1, Y) :- atom_length(W, 2), number_of(W, N), Y is Y1//100*100+N.
tied(S, F, P, from_to) :- before_it(S, F, P, W), memberchk(W, [from, during, in, between, of]), !.
tied(_, F, F, range).
inside(S, F, E) :- date(S, F1, E1, _, _), F1 =< F, E =< E1, F1-E1 \= F-E.
last_date(S, E, Ws, A2, B2) :- after_it(S, E, N, W), memberchk(W, Ws), N1 is N+1, date(S, F2, E2, A2, B2), \+ inside(S, F2, E2), F2 >= N1,
    ( F2 =< N1+1 -> true ; memberchk(W, [until, till, to]), F2 =< N1+6, before_it(S, F2, _, in), \+ ( between(N1, F2, I), ( verb(S, I) ; w(S, I, X), memberchk(X, [',', ';', and, '(']) ) ) ), !.

unit(years, 1). unit(year, 1). unit(decades, 10). unit(decade, 10). unit(centuries, 100). unit(century, 100).
unit(months, 1/12). unit(month, 1/12). unit(weeks, 7/365.2425). unit(week, 7/365.2425). unit(days, 1/365.2425). unit(day, 1/365.2425).
counted(S, U, N, F) :- M is U-1, w(S, M, W), number_of(W, N1), D is U-2, w(S, D, '-'), F is U-3, w(S, F, W2), tens(W2, N2), N is N1+N2, !.
counted(S, U, N, F) :- F is U-1, w(S, F, W), ( number_of(W, N) ; tens(W, N) ), !.
counted(S, U, N, F) :- M is U-1, w(S, M, X), memberchk(X, [full, consecutive, more, long, straight, whole, successive]), F is U-2, w(S, F, W), ( number_of(W, N) ; tens(W, N) ), !.
tens(W, N) :- nth1(I, [ten, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety], W), N is I*10.
tens(W, N) :- nth0(I, [thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen], W), N is I+13.
% What a number in words means. "Over" and "more than" leave the number out, "at least" and "no less than" keep it in. "Under" and "less than" leave it
% out at the other end, "at most", "up to" and "no more than" keep it in, and none of these says anything about how short it was. By convention "nearly" is at least four fifths, "about" is a fifth either way, and a bare number a tenth, or half of one unit.
about(S, P, F, E, b(Lo, LO, Hi, HO)) :- X is float(E), P1 is P+1, F1 is F-1, findall(W, (between(P1, F1, I), w(S, I, W)), Ws),
    (   ( said(Ws, [at, most]) ; said(Ws, [up, to]) ; denied(Ws, [more]) ) -> Lo = 0.0, LO = open, Hi = X, HO = shut          % before "more than"
    ;   ( said(Ws, [at, least]) ; denied(Ws, [less, fewer]) ) -> Lo = X, LO = shut, Hi = inf, HO = open
    ;   some(Ws, [over, exceeding], [more, than]) -> Lo = X, LO = open, Hi = inf, HO = open
    ;   ( some(Ws, [under], [less, than]) ; said(Ws, [fewer, than]) ) -> Lo = 0.0, LO = open, Hi = X, HO = open
    ;   some(Ws, [nearly, almost], [close, to]) -> Lo is X*0.8, LO = shut, Hi = X, HO = open
    ;   ( some(Ws, [about, around, roughly, approximately, some], [more, or, less]) -> R is max(X/5, min(X/2, 1.0)) ; R is max(X/10, min(X/2, 0.5)) ), Lo is X-R, LO = shut, Hi is X+R, HO = shut ).
some(Ws, One, _) :- member(W, Ws), memberchk(W, One), !.
some(Ws, _, Phrase) :- said(Ws, Phrase).
said(Ws, Phrase) :- append(_, T, Ws), append(Phrase, _, T), !.
denied(Ws, Words) :- member(No, [no, not]), member(W, Words), said(Ws, [No, W, than]), !.

% Every length once, however many rules find it.
length(S, P, L, R) :- findall(P0-L0-R0, (length_at(S, P0, L0, R0), \+ life_of(S, P0, L0), \+ named_year(S, P0, L0)), Xs0), sort(Xs0, Xs1), once_each(Xs1, Xs), member(P-L-R, Xs).
% "the 2009-2010 school year", "the 1998-1999 season" name one year
named_year(S, P, b(_, _, Hi, _)) :- Hi \= inf, Hi =< 2.01, P2 is P+6, between(P, P2, I), w(S, I, W), memberchk(W, [season, seasons, school, academic]), !.
once_each([], []).
once_each([P-L-R|T], [P-L-R|O]) :- exclude([P1-L1-_]>>(P1-L1 == P-L), T, T1), once_each(T1, O).
% "Ernst Ruhmer (1878-1913) was a physicist": a life, and not how long he was one. Only when it is clear: in a bracket right after the name of a
% person, by spaCy's word, who is a subject, and 15 to 110 years long. Every other bracket stays a length, for all arms.
life_of(S, P, b(Lo, _, Hi, _)) :- Hi \= inf, Lo >= 15, Hi =< 112, opened(S, P, 15, O), N is O-1, person(S, N), subject(S, N, 4), !.
opened(S, I, K, O) :- K > 0, I0 is I-1, w(S, I0, W), W \= ')', ( W = '(' -> O = I0 ; K1 is K-1, opened(S, I0, K1, O) ).
subject(S, N, _) :- word(S, N, _, _, D, _), memberchk(D, [nsubj, nsubjpass]), !.
subject(S, N, K) :- K > 0, up(S, N, N1), \+ verb(S, N1), \+ word(S, N1, _, adp, _, _), K1 is K-1, subject(S, N1, K1).

% ---- Whose length is it? ----------------------------------------------------------------------------------------
lasted(S, V, L, own(R)) :- length(S, P, L, R), up(S, P, V), \+ w(S, P, of).
lasted(S, V, L, own(R)) :- length(S, P, L, R), joined(S, P, P1), up(S, P1, V), verb(S, V).
lasted(S, V, L, noun(R)) :- length(S, P, L, R), R \= range, \+ w(S, P, of), up(S, P, N), word(S, N, _, NP, _, _), memberchk(NP, [noun, propn, num, adj]), climb(S, N, V, 3).
% "he led the party (1950-1957)": a range in brackets belongs to the noun before it, and to the verb only if that lasts
lasted(S, V, L, bracket) :- length(S, P, L, range), steady(S, V), up(S, P, N), \+ verb(S, N), climb(S, N, V, 2).
% "The Viking was a truck produced by Volvo from 1953 to 1973", "it was a union that was active from 1868 to 1872": what it was, for so long.
% This goes wrong for "a priest who was bishop from 2000 to 2009". In practice the second form was right more often than wrong.
lasted(S, V, L, inside(R)) :- w(S, V, W), memberchk(W, [was, were]), length(S, P, L, R), R \= range, \+ w(S, P, of), ( up(S, P, V1), verb(S, V1) ; up(S, P, N0), \+ verb(S, N0), climb(S, N0, V1, 2) ),
    V1 \= V, word(S, V1, _, _, D, N), memberchk(D, [acl, relcl]), climb(S, N, V, 2).
lasted(S, V, L, front(R)) :- word(S, V, _, _, conj, V0), verb(S, V0), length(S, P, L, R), up(S, P, V0), P < V0.
steady(S, V) :- ( lasting(S, V) ; w(S, V, W), memberchk(W, [ruled, reigned, commanded, chaired, edited, directed, coached, managed, headed, governed, presided, belonged, ran, employed, represented]) ).

long(S, V, Way, N, A, Rule) :- member(K, [own, noun, bracket, inside, front]), ( K = bracket -> R = K ; R =.. [K, _] ),
    findall(X-R, (lasted(S, V, L, R), fits(Way, N, L, X)), Xs0), Xs0 \= [], !, sort(Xs0, Xs), Xs = [_-Rule|_],
    findall(X, member(X-_, Xs), Ys0), sort(Ys0, Ys), ( Ys = [Y] -> A = Y ; A = unknown ).
long(_, _, _, _, unknown, none).
% Exactly ten years is neither more nor less than ten.
fits(more, N, b(Lo, O, Hi, _), A) :- ( ( Lo > N ; Lo =:= N, O = open ) -> A = yes ; Hi \= inf, Hi =< N -> A = no ; A = unknown ).
fits(less, N, b(Lo, _, Hi, O), A) :- ( Hi \= inf, ( Hi < N ; Hi =:= N, O = open ) -> A = yes ; Lo >= N -> A = no ; A = unknown ).

lengths :- current_prolog_flag(argv, [File|_]), consult(File), findall(S, word(S, _, _, _, _, _), Ss0), sort(Ss0, Ss),
    forall(( member(S, Ss), length(S, P, b(Lo, LO, Hi, HO), R) ), format("~w\t~w\t~w\t~w\t~w\t~w\t~w~n", [S, P, Lo, LO, Hi, HO, R]) ).
lives :- current_prolog_flag(argv, [File|_]), consult(File), aggregate_all(count, (length_at(S, P, L, _), life_of(S, P, L)), N), format("~w~n", [N]).
answers :- current_prolog_flag(argv, [File|_]), consult(File), forall(ask(Q, S, V, Way, N), ( long(S, V, Way, N, A, R), format("~w\t~w\t~w~n", [Q, A, R]) )).

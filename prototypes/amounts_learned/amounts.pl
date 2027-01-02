% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% amounts.pl: how tall, long, heavy or fast? Worked out from the sentence's own numbers and units.
%
%   amount(S, F, E, Dim, b(Lo, Hi))    words F..E give an amount, as bounds in the base unit of its dimension (m, m2, kg, m/s). Hi can be inf.
%   about_what(S, F, E, Dim, Prop)     what it measures: height, length, width, depth, elevation, distance, area, weight or speed
%   has(S, T, Prop, B, Rule)           the thing at word T has this property, by this rule
%   ask(Q, S, T, Prop, Way, N)         is it more (or less) than N, in the base unit? No amount for this thing and property is unknown and never no.
%
% The only stored facts are the units and the words for what is measured.
:- use_module(library(lists)).
:- use_module(library(apply)).
:- dynamic word/6, ask/6.
:- discontiguous word/6, ask/6, has/5.

w(S, I, W) :- word(S, I, W, _, _, _).
up(S, I, H) :- word(S, I, _, _, D, H), D \= root, H \= I.
verb(S, V) :- word(S, V, _, P, _, _), memberchk(P, [verb, aux]).
noun(S, N) :- word(S, N, _, P, _, _), memberchk(P, [noun, propn]).

% ---- Units: unit(Words, Dimension, how many base units) -------------------------------------------------------
unit1(Ws, D, K) :- member(Ws-D-K, [[m,meter,meters,metre,metres]-length-1, [km,kilometer,kilometers,kilometre,kilometres]-length-1000, [cm,centimeter,centimeters,centimetre,centimetres]-length-0.01,
    [mm,millimeter,millimeters,millimetre,millimetres]-length-0.001, [mi,mile,miles]-length-1609.344, [ft,foot,feet]-length-0.3048, [yd,yard,yards]-length-0.9144, ['inch',inches]-length-0.0254,
    [ha,hectare,hectares]-area-10000, [acre,acres]-area-4046.8564224, [km2,'km²']-area-1.0e6, [m2,'m²']-area-1, [kg,kilogram,kilograms,kilogramme,kilogrammes,kilo,kilos]-mass-1, [lb,lbs,pound,pounds]-mass-0.45359237,
    [tonne,tonnes]-mass-1000, [mph]-speed-0.44704, [kph,'km/h']-speed-0.2777778, [knot,knots,kn]-speed-0.5144444]).
% unit(S, First, Last, Dimension, Least, Most): only a plain "ton" has two different ones, the short ton and the long ton.
unit(S, I, I, D, K, K) :- w(S, I, W0), bare(W0, W), unit1(Ws, D, K), memberchk(W, Ws), \+ other_unit(S, I).
unit(S, I, J, area, K, K) :- w(S, I, Sq), memberchk(Sq, [square, sq, 'sq.']), skip_dot(S, I, J), w(S, J, W0), bare(W0, W), unit1(Ws, length, K1), memberchk(W, Ws), K is K1*K1.
unit(S, I, I, mass, 907.18474, 1016.0469088) :- ton(S, I), \+ other_unit(S, I), I0 is I-1, \+ ( w(S, I0, W), which_ton(W, _) ).
unit(S, I, J, mass, K, K) :- w(S, I, W), which_ton(W, K), J is I+1, ton(S, J), \+ other_unit(S, J).
bare(W0, W) :- atom_length(W0, L), L > 1, atom_concat(W, '.', W0), !.          % "0.025 m." at the end of a sentence
bare(W, W).
ton(S, I) :- w(S, I, W), memberchk(W, [ton, tons]).
which_ton(metric, 1000). which_ton(short, 907.18474). which_ton(long, 1016.0469088).
% "square mile" as a mile, "nautical miles", "cubic feet", "tonne-kilometres", "pounds-force", "m/s"
other_unit(S, I) :- I0 is I-1, w(S, I0, W), memberchk(W, [square, sq, 'sq.', cubic, nautical, '.']), !.
other_unit(S, I) :- I1 is I+1, w(S, I1, W), memberchk(W, ['²', '³', '⋅', '/', per, force]), !.
other_unit(S, I) :- I1 is I+1, I2 is I+2, w(S, I1, D), dash(D), w(S, I2, W), ( W = force ; W = hours ; unit1(Ws, _, _), memberchk(W, Ws) ), !.
skip_dot(S, I, J) :- I1 is I+1, ( w(S, I1, '.') -> J is I1+1 ; J = I1 ).

% ---- Numbers ---------------------------------------------------------------------------------------------------
number(W, N) :- atom_codes(W, Cs), Cs = [C|_], code_type(C, digit), exclude(==(0',), Cs, Ds), forall(member(X, Ds), ( code_type(X, digit) ; X =:= 0'. )), catch(number_codes(N, Ds), _, fail), !.
number(W, N) :- sub_atom(W, 0, 1, _, C), rough(C), sub_atom(W, 1, _, 0, W1), W1 \== '', number(W1, N), !.
number(W, N) :- signed(W, _, W1), number(W1, N), !.          % "<5", ">=5"
number(W, N) :- nth1(N, [one,two,three,four,five,six,seven,eight,nine,ten,eleven,twelve], W).
pair(W, A, B) :- member(Dash, ['–', '-', '—']), atomic_list_concat([X, Y], Dash, W), number(X, A), number(Y, B), B > A, !.
rough('~'). rough('∼'). rough('≈').
sign('>', more). sign('<', less). sign('⩾', least). sign('≥', least). sign('>=', least). sign('⩽', most). sign('≤', most). sign('<=', most).
signed(W, G, W1) :- member(L, [2, 1]), sub_atom(W, 0, L, _, C), sign(C, G), !, sub_atom(W, L, _, 0, W1), W1 \== ''.
times(thousand, 1000). times(million, 1000000). times(billion, 1000000000).
dash(W) :- memberchk(W, ['-', '–', '—']).

% value(S, E, F, A, B): the number that ends at word E starts at F and is between A and B
value(S, E, F, A, B) :- w(S, E, W), times(W, K), !, E1 is E-1, value(S, E1, F, A0, B0), A is A0*K, B is B0*K.
value(S, E, E, A, B) :- w(S, E, W), pair(W, A, B), !.
value(S, E, F, A, B) :- w(S, E, W), number(W, B), ( range(S, E, F, A), A < B -> true ; F = E, A = B ).
range(S, E, F, A) :- D is E-1, w(S, D, X), F is E-2, w(S, F, W), number(W, A), ( dash(X) ; X = to ; X = and, P is F-1, w(S, P, between) ), !.

amount(S, F, E, Dim, B) :- amount(S, F, E, Dim, B, _, _).
% b(Least, Most): each is Number/open or Number/closed. "More than 5" is open at 5, and "at least 5" is closed.
amount(S, F, E, Dim, B, K1, K2) :- single(S, F, E, Dim, B, K1, K2), \+ feet_inches(S, F, E, _, _, _), \+ feet_inches(S, _, _, F, E, _).
% "5 feet 7 inches" is one size, and neither part is a size of its own. The second part has to be a bare number.
amount(S, F, E, length, b(Lo/LE, Hi/HE), K1, K2) :- feet_inches(S, F, E1, F2, E, one), single(S, F, E1, length, b(L1/LE, H1/HE), K1, K2), plain(S, F2, N), Lo is L1+N*0.0254, ( H1 == inf -> Hi = inf ; Hi is H1+N*0.0254 ).
feet_inches(S, F, E1, F2, E, How) :- single(S, F, E1, length, _, 0.3048, _), N0 is E1+1, w(S, N0, W), ( memberchk(W, [and, ',']) -> F2 is N0+1, J = joined ; F2 = N0, J = close ),
    plain(S, F2, N), N < 12, E is F2+1, w(S, E, In), memberchk(In, [inches, 'inch', in]), E2 is E+1,
    \+ ( In = in, word(S, E2, _, P, _, _), memberchk(P, [noun, propn, det, num]) ),
    ( J = close -> How = one ; w(S, E2, A), after(A, _), ( \+ w(S, _, respectively), one_measure(S, E1, E, E2) -> How = one ; How = unclear ) ).
% "5 feet and 7 inches tall" is one size when a measure word follows and the links join the two. With the word and no such link, or with "respectively", neither part is used.
% With no measure word they stay two sizes: "boards of 5 feet and 7 inches".
one_measure(S, E1, E, A) :- word(S, E1, _, _, _, H1), word(S, E, _, _, _, H2), word(S, A, _, _, _, H3), ( H2 = E1 ; H1 = E ; H1 = H2 ; H2 = A, ( H3 = E1 ; H3 = H1 ) ), !.
plain(S, I, N) :- w(S, I, W), sub_atom(W, 0, 1, _, C), \+ rough(C), \+ signed(W, _, _), number(W, N).
single(S, F, E, Dim, b(Lo/LE, Hi/HE), K1, K2) :- unit(S, I, E, Dim, K1, K2), N is I-1, ( w(S, N, X), dash(X) -> V is N-1 ; V = N ), value(S, V, F, A, B), \+ money(S, F), \+ denied(S, F), bounds(S, F, A, B, L0/LE, H0/HE), \+ empty(L0/LE, H0/HE),
    Lo is L0*K1, ( H0 == inf -> Hi = inf ; Hi is H0*K2 ).
% "$374m" is money
money(S, F) :- J is F-1, w(S, J, W), ( sub_atom(W, _, 1, 0, C), memberchk(C, ['$', '£', '€', '¥', '₹']) ; memberchk(W, [usd, eur, gbp, cad, aud, rs, 'rs.']) ), !.
% A "not" up to six words in front leaves the size open: "is not 40 m", "not over 5 m", "did not exceed 5 m". A comma, "and" or "but" ends the look.
% Only "not more than" and "not less than" are bounds.
denied(S, F) :- I is F-1, no_before(S, I, 6, N), \+ ( N is F-3, N1 is N+1, w(S, N1, M), memberchk(M, [more, less]), w(S, I, than) ).
no_before(S, I, K, N) :- K > 0, w(S, I, W), \+ memberchk(W, [',', ';', ':', '(', ')', and, but, '.']), ( memberchk(W, [not, 'n\'t', 'n’t', never, hardly, neither, nor]) -> N = I ; I1 is I-1, K1 is K-1, no_before(S, I1, K1, N) ).
% What the words in front make of it. By convention "about" is a tenth either way, "nearly" the tenth below, and a bare number 3%.
bounds(S, F, A, B, Lo, Hi) :- findall(W, ( member(D, [4, 3, 2, 1]), I is F-D, w(S, I, W) ), Ws),
    (   w(S, F, W0), sub_atom(W0, 0, 1, _, C0), rough(C0) -> about(A*0.9, B*1.1, Lo, Hi)                                            % "∼2 m"
    ;   ( last(Ws, Sg), sign(Sg, G) ; w(S, F, W0), signed(W0, G, _) ) -> bound(G, A, B, Lo, Hi)
    ;   append(_, [Sp, over], Ws), memberchk(Sp, [spread, spreads, spreading, stretched, stretches, stretching, extends, extended, extending]) -> about(A*0.97, B*1.03, Lo, Hi)          % "spread over 12 acres"
    ;   ( ends(Ws, [at, least]) ; ends(Ws, [no, less, than]) ; ends(Ws, [not, less, than]) ) -> bound(least, A, B, Lo, Hi)
    ;   ( ends(Ws, [at, most]) ; ends(Ws, [up, to]) ; ends(Ws, [no, more, than]) ; ends(Ws, [not, more, than]) ) -> bound(most, A, B, Lo, Hi)
    ;   ( ends(Ws, [over]) ; ends(Ws, [more, than]) ; ends(Ws, [exceeding]) ; ends(Ws, [exceeds]) ; ends(Ws, [exceeded]) ; ends(Ws, [above]) ) -> bound(more, A, B, Lo, Hi)
    ;   ( ends(Ws, [under]) ; ends(Ws, [less, than]) ; ends(Ws, [below]) ) -> bound(less, A, B, Lo, Hi)
    ;   ( ends(Ws, [nearly]) ; ends(Ws, [almost]) ) -> Hi = B/open, about(A*0.9, B, Lo, _)
    ;   last(Ws, L), memberchk(L, ['~', '∼', '≈', about, around, approximately, roughly, some, circa, estimated]) -> about(A*0.9, B*1.1, Lo, Hi)
    ;   about(A*0.97, B*1.03, Lo, Hi) ).
ends(Ws, T) :- append(_, T, Ws), !.
% "Less than 0 m" leaves no size at all, so it is no amount.
empty(_, inf/_) :- !, fail.
empty(Lo/LE, Hi/HE) :- ( Lo > Hi ; Lo =:= Hi, \+ ( LE = closed, HE = closed ) ), !.
bound(more, A, _, A/open, inf/open). bound(less, _, B, 0/closed, B/open). bound(least, A, _, A/closed, inf/open). bound(most, _, B, 0/closed, B/closed).
about(A, B, Lo/closed, Hi/closed) :- Lo is A, Hi is B.

% ---- What is measured? -------------------------------------------------------------------------------------------
after(tall, height). after(high, height). after(long, length). after(wide, width). after(broad, width). after(deep, depth). after(thick, width).
named(height, height). named(length, length). named(width, width). named(depth, depth). named(elevation, elevation). named(altitude, elevation). named(distance, distance). named(area, area).
named(weight, weight). named(mass, weight). named(speed, speed). named(displacement, weight). named(footage, area). named(thickness, width). named(radius, radius). named(diameter, diameter). named(diameters, diameter). named(heights, height). named(lengths, length). named(widths, width). named(depths, depth). named(elevations, elevation). named(altitudes, elevation). named(distances, distance). named(weights, weight). named(areas, area). named(weigh, weight). named(weighs, weight). named(weighing, weight). named(weighed, weight). named(span, length). named(wingspan, width). named(beam, width).
only(area, area). only(mass, weight). only(speed, speed).

% the next word after the amount, and after a second one in brackets: "98 metres (322 ft) long"
next(S, E, N) :- N0 is E+1, N1 is E+2, ( w(S, N0, '('), w(S, N1, V), ( number(V, _) ; pair(V, _, _) ), M is N0+8, between(N1, M, C), w(S, C, ')') -> next(S, C, N) ; w(S, N0, O), memberchk(O, ['(', ',', ';']), amount(S, F, E1, _, _), F > E, F =< E+3, C is E1+1, w(S, C, ')') -> next(S, C, N) ; w(S, N0, X), dash(X) -> N is N0+1 ; N = N0 ).
about_what(S, _, E, length, P) :- next(S, E, N), w(S, N, W), after(W, P), !.
% "has a 6-foot wingspan", "a 10-inch diameter hole", but not "at 10 cm depth", which is a place
about_what(S, F, E, length, P) :- next(S, E, N), noun(S, N), w(S, N, W), named(W, P), \+ only(_, P), \+ ( N1 is N+1, w(S, N1, of) ),
    ( word(S, N, _, _, D, _), memberchk(D, [dobj, attr]) ; word(S, N, _, _, pobj, Pr), w(S, Pr, with) ; unit_word(S, F, E, I), inside_np(S, I, T, 3), thing(S, T) ), !.
about_what(S, _, E, length, P) :- next(S, E, N), w(S, N, in), N1 is N+1, w(S, N1, W), named(W, P), !.
about_what(S, _, E, length, elevation) :- next(S, E, N), w(S, N, above), N2 is N+3, between(N, N2, I), w(S, I, sea), !.
about_what(S, _, E, length, distance) :- next(S, E, N), N2 is N+3, between(N, N2, I), w(S, I, W), memberchk(W, [from, away, off]), \+ ( between(N, I, J), verb(S, J) ), !.          % but not "the 800 metres champion is from"
about_what(S, _, E, length, distance) :- next(S, E, N), ( by_road(S, N, N1) -> true ; N1 = N ), w(S, N1, W), side(W), N2 is N1+1, w(S, N2, of), !.
about_what(S, F, _, length, P) :- over(S, F, 5, I), w(S, I, W), named(W, P), !.
about_what(_, _, _, Dim, P) :- only(Dim, P).
% "the depth of the quake was 40 miles": the subject of the verb names it
about_what(S, F, E, length, P) :- unit_word(S, F, E, I), up(S, I, V), word(S, V, W, _, _, _), memberchk(W, [is, was, are, were, be, been, exceeds, exceeded]), word(S, C, M, _, D, V), memberchk(D, [nsubj, nsubjpass]), C < F, named(M, P), \+ only(_, P), !.
% back over "of about", "was", "is over" and the like to a word that names it: "a maximum height of 65 metres", "its length is 30 km"
over(S, F, K, I) :- K > 0, J is F-1, w(S, J, W), ( named(W, _) -> I = J ; memberchk(W, [of, about, around, approximately, roughly, some, over, nearly, almost, is, was, are, were, more, than, up, to, ':', a, at, least, mean, only, just, between, from, '=', '~', '∼', '≈', '>', '<', '⩽', '⩾', '≤', '≥']), K1 is K-1, over(S, J, K1, I) ).
side(W) :- sub_atom(W, B, 4, 0, ward), B > 0, sub_atom(W, 0, B, _, W1), side(W1), !.          % "northeastward"
side(W) :- memberchk(W, [north, south, east, west, northeast, northwest, southeast, southwest, upstream, downstream, outside, 'north-east', 'north-west', 'south-east', 'south-west']).
by_road(S, N, N1) :- w(S, N, ','), A is N+1, w(S, A, by), N1 is N+4.

% ---- Whose is it? Rules in order. Each names itself. ---------------------------------------------------------------
given(S, F, E, P, B) :- amount(S, F, E, Dim, B), about_what(S, F, E, Dim, P), \+ part_area(S, F, P).
% "a total sail area of 1,661 square metres" is no area of the ship
part_area(S, F, area) :- over(S, F, 5, I), w(S, I, area), word(S, C, W, _, compound, I), C < I, \+ memberchk(W, [land, floor, surface, ground, site, water, campus]).
unit_word(S, F, E, I) :- between(F, E, I), word(S, I, _, _, _, H), ( H < F ; H > E ), !.
unit_word(_, _, E, E).
names_it(S, N) :- w(S, N, W), ( named(W, _) ; after(W, _) ; memberchk(W, [capacity, size, diameter, total, maximum, average]) ).
thing(S, T) :- noun(S, T), \+ names_it(S, T), w(S, T, W), \+ memberchk(W, [lot, lots, number, bit, couple, pair, series, kind, type, sort]), \+ side(W), bare(W, W1), \+ ( unit1(Ws, _, _), memberchk(W1, Ws) ).
thing(S, T) :- w(S, T, W), memberchk(W, [it, he, she, they]).

% "a 98-metre tunnel", "a 4-metre high statue": the noun that it hangs on, by links that stay inside the noun phrase
has(S, T, P, B, noun) :- in_front_of(S, _, T, P, B).
in_front_of(S, F, T, P, B) :- given(S, F, E, P, B), unit_word(S, F, E, I), inside_np(S, I, T, 3), thing(S, T).
inside_np(S, I, T, K) :- K > 0, word(S, I, _, _, D, H), memberchk(D, [compound, nummod, amod, nmod, quantmod, npadvmod, advmod]), H > I, \+ verb(S, H), ( noun(S, H), \+ names_it(S, H) -> T = H ; K1 is K-1, inside_np(S, H, T, K1) ).
% "wind speeds of 9 m/s", "a base diameter of 5 m": the noun in front of the measure owns it. Then it is no size of the whole mast.
has(S, T, P, B, front) :- given(S, F, E, P, B), unit_word(S, F, E, I), part(S, I, T).
part(S, I, T) :- measure_above(S, I, M), word(S, T, W, _, compound, M), T < M, thing(S, T), \+ ( w(S, M, A), named(A, area), memberchk(W, [land, floor, surface, ground, site, water, campus]) ).
% "the sand (1 mm thick)": what stands before the bracket, when nothing inside it could own the amount, no "of" leaves two
% candidates ("a box of bolts (5 mm thick)"), and the links don't lead to another thing
has(S, T, P, B, bracket) :- given(S, F, E, P, B), opens(S, F, 3, O), closes(S, E, 6, C), T is O-1, thing(S, T), \+ ( between(O, C, J), thing(S, J) ),
    \+ ( word(S, T, _, _, pobj, Of), w(S, Of, of) ), unit_word(S, F, E, I), \+ ( rise(S, I, T2, 5), T2 \== T ).
opens(S, F, K, O) :- K > 0, J is F-1, w(S, J, W), ( W = '(' -> O = J ; ( memberchk(W, [about, approximately, roughly, around, some, typically, over, nearly, almost]) ; rough(W) ; sign(W, _) ), K1 is K-1, opens(S, J, K1, O) ), !.
closes(S, E, K, C) :- K > 0, J is E+1, w(S, J, W), W \= '(', ( W = ')' -> C = J ; K1 is K-1, closes(S, J, K1, C) ).
% "the tower is 208 metres tall", "it covers 108 square miles", "lies 20 km from Astros": the subject of the verb above it
has(S, T, P, B, subject) :- given(S, F, E, P, B), unit_word(S, F, E, I), \+ part(S, I, _), \+ inside_np(S, I, _, 3), \+ amount_of(S, E, _), climb(S, I, V, 5), \+ word(S, _, being, _, _, V), ( tells_size(S, V) ; measure_on_the_way(S, I, V) ), owner(S, V, T).
% "The mast was latticed with a weight of 10 tons": the word for the measure makes any passive do, but not "workers dug with a depth of 12 m".
measure_on_the_way(S, I, V) :- measure_above(S, I, M), up(S, M, H), H \= V, \+ verb(S, H), \+ place(S, H), climb(S, M, V, 4), ( w(S, H, with), up(S, H, V) -> once(( word(S, _, _, _, D, V), memberchk(D, [auxpass, nsubjpass]) )) ; true ).
measure_on_the_way(S, I, V) :- measure_above(S, I, M), word(S, M, _, _, D, V), memberchk(D, [nsubj, nsubjpass, attr]).
measure_above(S, I, M) :- up(S, I, H), \+ verb(S, H), ( w(S, H, W), named(W, _) -> M = H ; measure_above(S, H, M) ).
% "recovered sediments to a depth of 12 m", "velocities above an altitude of 400 km", "fits with a minimum distance": where it happens, and not how big the subject is
place(S, H) :- w(S, H, W), word(S, H, _, adp, _, _), W \= with.
% "The company owned 1,500 acres" and "the hotel added a ballroom" say nothing of their own size, so only these verbs carry one.
tells_size(S, V) :- word(S, V, W, P, _, _), ( P = aux ; memberchk(W, [is, was, are, were, be, been, being, has, had, have, having, expanded, burned]) ; sub_atom(W, 0, 4, _, X),
    memberchk(X, [cove, enco, span, occu, comp, cont, meas, weig, stan, rise, rose, reac, lies, loca, situ, sits, tota, exte, stre, runs, flow, spre, vari, rang, grow, grew, aver, exce, buil, cons, disp, tall, esti]) ), !.
climb(S, I, V, K) :- K > 0, up(S, I, H), ( verb(S, H) -> V = H ; stops(S, H), \+ counted(S, I, H) -> fail ; K1 is K-1, climb(S, H, V, K1) ).
% "rises 12 floors and 157 feet": a counted noun beside the amount
counted(S, I, H) :- word(S, I, _, _, conj, H), word(S, _, _, _, nummod, H).
% A noun on the way up that isn't a word for the measure would own the amount itself.
stops(S, H) :- thing(S, H).
owner(S, V, T) :- word(S, C, _, _, D, V), memberchk(D, [nsubj, nsubjpass]), !, real(S, C, T).
owner(S, V, T) :- word(S, V, _, _, D, H), memberchk(D, [conj, xcomp, advcl]), verb(S, H), !, owner(S, H, T).
owner(S, V, T) :- word(S, V, _, _, D, T), memberchk(D, [acl, relcl]), thing(S, T).
% "its area is", "the height of the tower is", "the river, which is": the owner behind the grammatical subject
real(S, C, T) :- w(S, C, W), memberchk(W, [which, that, who]), !, up(S, C, V), word(S, V, _, _, relcl, T), thing(S, T).
real(S, C, T) :- names_it(S, C), !, ( word(S, O, of, _, _, C), word(S, T, _, _, pobj, O), thing(S, T) -> true ; word(S, T, _, _, poss, C) ).
real(S, C, C) :- thing(S, C).
% "The NEL is a 440 km long pipeline": what it is said to be has the same size
% But "the pipe (5 mm thick insulation)" is no bigger for it.
has(S, T, P, B, same) :- in_front_of(S, F, N, P, B), \+ opens(S, F, 3, _), ( word(S, N, _, _, attr, V), owner(S, V, T) ; word(S, N, _, _, appos, T), thing(S, T) ; word(S, T, _, _, appos, N), thing(S, T), \+ word(S, _, _, _, nummod, T) ).
% "the creek is the longest stream, at 15 km in length"
has(S, T, P, B, same) :- has(S, N, P, B, subject), word(S, T, _, _, attr, V), thing(S, T), word(S, V, W, _, _, _), memberchk(W, [is, was]), owner(S, V, N).
% "290 square miles is land"
has(S, T, P, B, same) :- given(S, F, E, P, B), unit_word(S, F, E, I), word(S, I, _, _, nsubj, V), word(S, V, W, _, _, _), memberchk(W, [is, was, are, were]), word(S, T, _, _, attr, V), thing(S, T).
% "20 tons of aid", "20,000 square feet of office space"
has(S, T, P, B, of) :- amount(S, F, E, D, B), memberchk(D, [area, mass]), about_what(S, F, E, D, P), amount_of(S, E, T).
amount_of(S, E, T) :- next(S, E, N0), ( w(S, N0, of) -> N = N0 ; w(S, N0, '('), M is N0+5, between(N0, M, C), w(S, C, ')') -> N is C+1, w(S, N, of) ), word(S, T, _, _, pobj, N), thing(S, T), !.
% "30 kg (66 lbs) of coal": the second one too, when the bracket holds nothing else, stands right behind an amount of the same kind, and the "of" hangs on one of the two
amount_of(S, E, T) :- N0 is E+1, w(S, N0, ')'), N is N0+1, w(S, N, of), once(( single(S, F, E, D, _, _, _), opens(S, F, 3, O) )), E1 is O-1, once(single(S, F1, E1, D, _, _, _)), up(S, N, H), H >= F1, H =< E, word(S, T, _, _, pobj, N), thing(S, T), !.
% "a dam with a height of 65 metres", "the school district of 131 square miles", "Mount Rollin (3,898 m)": the noun above
has(S, T, P, B, above) :- given(S, F, E, P, B), unit_word(S, F, E, I), \+ part(S, I, _), \+ inside_np(S, I, _, 3), rise(S, I, T, 5), \+ two_candidates(S, F, T).
% "a box of bolts (5 mm in diameter)", where the links lead to the box
two_candidates(S, F, T) :- opens(S, F, 3, O), N is O-1, N \== T, word(S, N, _, _, pobj, Of), w(S, Of, of), thing(S, N).
rise(S, I, T, K) :- K > 0, up(S, I, H), \+ verb(S, H), \+ counted(S, I, H), ( thing(S, H) -> T = H ; K1 is K-1, rise(S, H, T, K1) ).

% ---- Answers -------------------------------------------------------------------------------------------------------------
% The same thing by another word: "it" alone stays itself.
% The first rule that finds an owner answers, unless any rule says the opposite: then it is open, and called a conflict.
answer(S, T, P, Way, N, A, R) :- findall(R0-X, ( member(R0, [noun, subject, front, bracket, same, of, above]), has(S, T, P, B, R0), fits(Way, N, B, X) ), Xs), Xs = [R1-_|_], !,
    (   memberchk(_-yes, Xs), memberchk(_-no, Xs) -> A = unknown, R = conflict
    ;   findall(X, member(R1-X, Xs), Ys), sort(Ys, Zs), R = R1, ( Zs = [A0] -> A = A0 ; A = unknown ) ).
answer(_, _, _, _, _, unknown, none).
fits(more, N, b(Lo/LE, Hi/_), A) :- ( ( Lo > N ; Lo =:= N, LE = open ) -> A = yes ; Hi \== inf, Hi =< N -> A = no ; A = unknown ).
fits(less, N, b(Lo/_, Hi/HE), A) :- ( Hi \== inf, ( Hi < N ; Hi =:= N, HE = open ) -> A = yes ; Lo >= N -> A = no ; A = unknown ).

load :- current_prolog_flag(argv, [File|_]), consult(File).
amounts :- load, findall(S, word(S, _, _, _, _, _), Ss0), sort(Ss0, Ss), forall(( member(S, Ss), amount(S, F, E, D, b(Lo/_, Hi/_), K1, K2) ), ( ( about_what(S, F, E, D, P) -> true ; P = none ), format("~w\t~w\t~w\t~w\t~w\t~w\t~w\t~w\t~w~n", [S, F, E, D, Lo, Hi, P, K1, K2]) )).
owners :- load, findall(S, word(S, _, _, _, _, _), Ss0), sort(Ss0, Ss), forall(( member(S, Ss), has(S, T, P, b(Lo/_, Hi/_), R) ), ( w(S, T, W), format("~w\t~w\t~w\t~w\t~w\t~w\t~w~n", [S, T, W, P, Lo, Hi, R]) )).
answers :- load, forall(ask(Q, S, T, P, Way, N), ( answer(S, T, P, Way, N, A, R), format("~w\t~w\t~w~n", [Q, A, R]) )).

% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% controls.pl: small contracts for the places where our own rules make evidence, each with a right version and wrong ones.
%
%   swipl -q -g main -t halt controls.pl
%
% Every contract is checked on all cases of a small finite table. That is a test and no proof. The core of the evidence states (absence is no
% refutation, a conflict keeps both signs) has its own pilot in ../search_evidence_contract and isn't repeated here.
% Nothing else loads this file.
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(yall)).
:- discontiguous case/2, holds/3.

% version(Contract, Version, right or wrong, what the wrong one does)
version(bounds, by_ends,        right, '').
version(bounds, forgets_open,   wrong, 'reads "at least 300" as "more than 300"').
version(bounds, not_for_is_no,  wrong, 'takes "not surely more" for "surely not more"').
version(empty, refuses,         right, '').
version(empty, vacuous,         wrong, 'bounds that hold no size at all speak for and against everything').
version(units, rational,        right, '').
version(units, float,           wrong, 'multiplies by a rounded factor').
version(units, always_silent,   wrong, 'never says anything, so it is never caught at the edge alone').
version(dimension, refuses,     right, '').
version(dimension, ignores,     wrong, 'compares 250 kg with 300 m').
version(scope, same_key,        right, '').
version(scope, no_thing,        wrong, 'lets the lake speak for the river').
version(scope, no_measure,      wrong, 'lets the width speak for the length').
version(scope, no_time,         wrong, 'lets 2020 speak for 1990').
version(scope, first_rule,      wrong, 'the first rule that finds something answers, and the others go unheard').
version(readings, per_reading,  right, '').
version(readings, pooled,       wrong, 'puts two readings of one sentence together, and calls that a contradiction').
version(readings, best_only,    wrong, 'takes the first reading and hides that another one disagrees').
version(mark, by_mark,          right, '').
version(mark, no_mark,          wrong, '"did not open in 2015" speaks for an opening in 2015').
version(mark, flips_all,        wrong, '"did not open in 2015" speaks for an opening in 2018').
version(parts, lower_bound,     right, '').
version(parts, part_is_whole,   wrong, 'a stretch of 200 km refutes that the river is longer than 300 km').
version(parts, any_measure,     wrong, 'one deep spot makes the whole lake that deep on average').
version(other_way, if_one_way,  right, '').
version(other_way, always,      wrong, 'takes every relation for a one-way one: "France attacked Spain" refutes "Spain attacked France"').
version(once, if_once,          right, '').
version(once, always,           wrong, 'takes every event for a single one: "played there in 2015" refutes "played there in 2018"').

% ---- 1. Bounds. A size lies in b(Lo, Hi), each end open or closed. Is it more than N? --------------------------------------------
more(by_ends, N, b(Lo/E, _), for) :- ( Lo > N ; Lo =:= N, E = open ), !.
more(by_ends, N, b(_, Hi/_), against) :- Hi =< N.
more(forgets_open, N, b(Lo/_, _), for) :- Lo >= N.
more(forgets_open, N, b(_, Hi/_), against) :- Hi < N.
more(not_for_is_no, N, B, for) :- more(by_ends, N, B, for).
more(not_for_is_no, N, B, against) :- \+ more(by_ends, N, B, for).

% For only if every size in the bounds is more, against only if none is. Ends are whole numbers, so halves between them stand for all the rest.
case(bounds, B-N) :- between(0, 3, Lo), between(Lo, 3, Hi), member(E, [open, closed]), member(F, [open, closed]), B = b(Lo/E, Hi/F), once(inside(B, _)), between(0, 3, N).
inside(b(Lo/E, Hi/F), X) :- between(0, 6, K), X is K rdiv 2, ( X > Lo ; X =:= Lo, E = closed ), ( X < Hi ; X =:= Hi, F = closed ).
holds(bounds, V, B-N) :- same(more(V, N, B, for), forall(inside(B, X), X > N)), same(more(V, N, B, against), forall(inside(B, X), X =< N)).

% ---- 1b. Bounds with nothing between them, such as "more than 5 and less than 5", are refused before any comparison. ---------------------------
meets(refuses, B, Z) :- ( once(inside(B, _)) -> Z = compared ; Z = refused ).
meets(vacuous, _, compared).
case(empty, B) :- between(0, 2, Lo), between(0, 2, Hi), member(E, [open, closed]), member(F, [open, closed]), B = b(Lo/E, Hi/F).
holds(empty, V, B) :- meets(V, B, Z), ( once(inside(B, _)) -> Z == compared ; Z == refused ).

% ---- 2. Units. A size in feet against the same size typed in metres, a little less and a little more. ---------------------------------------
exact(feet, 3048 rdiv 10000). exact(yards, 9144 rdiv 10000). exact(cm, 1 rdiv 100). exact(miles, 1609344 rdiv 1000). exact(km_h, 10 rdiv 36).
rounded(feet, 0.3048). rounded(yards, 0.9144). rounded(cm, 0.01). rounded(miles, 1609.344). rounded(km_h, 0.2777778).
% The other number is typed: 0.9144 for 3 feet, 10 for 36 km/h. It is read on its own and not made with the same factor.
typed(U, K, D, Text) :- exact(U, F), X is K*F + D rdiv 100, X >= 0, format(atom(Text), '~8f', [X]).          % to eight places, and the check goes by what was typed
decimal(Text, X) :- atomic_list_concat([A, B], '.', Text), atom_length(B, L), atom_concat(A, B, C), atom_number(C, N), X is N rdiv 10**L.
verdict(rational, End, U, K, Text, Z) :- exact(U, F), X is K*F, decimal(Text, N), end(End, X, N, Z).
verdict(float, End, U, K, Text, Z) :- rounded(U, F), X is K*F, atom_number(Text, N), end(End, X, N, Z).
verdict(always_silent, _, _, _, _, silent).
end(least, X, N, Z) :- ( more(by_ends, N, b(X/closed, inf/open), for) -> Z = for ; Z = silent ).                     % "at least K": more than N?
end(most, X, N, Z) :- ( X =< N -> Z = against ; Z = silent ).                                                         % "at most K": more than N?
case(units, End-U-K-Text) :- member(End, [least, most]), exact(U, _), between(1, 100, K), member(D, [-1, 0, 1]), typed(U, K, D, Text).
% The same question in whole numbers only: K x factor against the typed number, both times the same power of ten.
holds(units, V, End-U-K-Text) :- verdict(V, End, U, K, Text, Z), exact(U, F), A is numerator(F)*K*10**8, decimal(Text, N), B is N*denominator(F)*10**8,
    compare(O, A, B), once(member(End-O-Z0, [least-(>)-for, least-(=)-silent, least-(<)-silent, most-(>)-silent, most-(=)-against, most-(<)-against])), Z == Z0.

% ---- 2b. Sizes of two kinds are refused. --------------------------------------------------------------------------------------------------
pairs(refuses, D1, D2, Z) :- ( D1 == D2 -> Z = compared ; Z = refused ).
pairs(ignores, _, _, compared).
case(dimension, D1-D2) :- member(D1, [length, area, mass, speed]), member(D2, [length, area, mass, speed]).
holds(dimension, V, D1-D2) :- pairs(V, D1, D2, Z), ( D1 == D2 -> Z == compared ; Z == refused ).

% ---- 3. Scope. Two signs are a contradiction only for the same thing, the same measure and the same time. ------------------------------
% A case is up to two statements said(Sign, key(Thing, Measure, Year), Rule). The question is about the river, its length, in 1990.
state(same_key, Ss, Z) :- signs(Ss, key(river, length, 1990), Z).
state(no_thing, Ss, Z) :- signs(Ss, key(_, length, 1990), Z).
state(no_measure, Ss, Z) :- signs(Ss, key(river, _, 1990), Z).
state(no_time, Ss, Z) :- signs(Ss, key(river, length, _), Z).
state(first_rule, Ss, Z) :- ( member(R, [a, b]), member(said(G, key(river, length, 1990), R), Ss) -> named([G], Z) ; Z = silent ).
signs(Ss, Key, Z) :- findall(G, ( member(said(G, K, _), Ss), \+ K \= Key ), Gs), named(Gs, Z).
named(Gs, Z) :- sort(Gs, S), once(member(S-Z, [[]-silent, [for]-for, [against]-against, [against, for]-contradiction])).
case(scope, Ss) :- between(0, 2, N), length(Ss, N), maplist([said(G, key(X, M, T), R)]>>( member(G, [for, against]), member(X, [river, lake]), member(M, [length, width]), member(T, [1990, 2020]), member(R, [a, b]) ), Ss).
holds(scope, V, Ss) :- state(V, Ss, Z), Q = key(river, length, 1990), ( member(said(for, Q, _), Ss) -> F = 1 ; F = 0 ), ( member(said(against, Q, _), Ss) -> A = 1 ; A = 0 ),
    once(member(F-A-Z, [0-0-silent, 1-0-for, 0-1-against, 1-1-contradiction])).

% ---- 4. Readings. Each reading of a sentence has a state of its own. Where they differ, the answer depends on the reading. ----------------
over(per_reading, Rs, Z) :- sort(Rs, S), ( S = [Z0] -> Z = Z0 ; Z = depends ).
over(pooled, Rs, Z) :- findall(G, ( member(R, Rs), member(G, [for, against]), ( R == G ; R == contradiction ) ), Gs), named(Gs, Z).
over(best_only, [Z|_], Z).
case(readings, Rs) :- member(N, [1, 2]), length(Rs, N), maplist([R]>>member(R, [silent, for, against, contradiction]), Rs).
% A contradiction needs one reading that holds both signs, and a sign needs all readings.
holds(readings, V, Rs) :- over(V, Rs, Z), ( Z == depends -> \+ all_same(Rs) ; forall(member(R, Rs), R == Z) ).
all_same([X|T]) :- forall(member(Y, T), Y == X).

% ---- 5. The mark of the event: claimed, denied, or only mentioned (../sentence_claims). -----------------------------------------------
% It happened once. The sentence puts it in year D, or denies that, and the question is about year Q.
when(by_mark, pos, D, Q, Z) :- ( D =:= Q -> Z = for ; Z = against ).
when(by_mark, neg, D, Q, Z) :- ( D =:= Q -> Z = against ; Z = silent ).
when(by_mark, none, _, _, silent).
when(no_mark, _, D, Q, Z) :- when(by_mark, pos, D, Q, Z).
when(flips_all, M, D, Q, Z) :- when(by_mark, pos, D, Q, Z0), ( M == pos -> Z = Z0 ; M == none -> Z = silent ; Z0 == for -> Z = against ; Z = for ).
case(mark, M-D-Q) :- member(M, [pos, neg, none]), between(1, 3, D), between(1, 3, Q).
% The worlds that fit what was said: the year it happened, or never.
fits(pos, D, D). fits(neg, D, W) :- member(W, [1, 2, 3, never]), W \== D. fits(none, _, W) :- member(W, [1, 2, 3, never]).
holds(mark, V, M-D-Q) :- when(V, M, D, Q, Z), entailed(W^fits(M, D, W), W^(W == Q), Z).

% ---- 6. Parts. "200 km long in the north": a part of the same whole says that the whole is at least that long, and never that it is no longer.
% That needs a measure that grows with the parts, such as the length along one river. An average depth doesn't.
whole(lower_bound, grows, P, N, Z) :- ( P > N -> Z = for ; Z = silent ).
whole(lower_bound, other, _, _, silent).
whole(part_is_whole, _, P, N, Z) :- ( P > N -> Z = for ; Z = against ).
whole(any_measure, _, P, N, Z) :- whole(lower_bound, grows, P, N, Z).
case(parts, M-P-N) :- member(M, [grows, other]), between(1, 4, P), between(0, 4, N).
size(grows, P, W) :- between(P, 6, W).
size(other, _, W) :- between(0, 6, W).
holds(parts, V, M-P-N) :- whole(V, M, P, N, Z), entailed(W^size(M, P, W), W^(W > N), Z).

% ---- 7. The other way round. One direction refutes the other only if the relation is stated to be one-way, for the same two and the same event. --
reverse(if_one_way, one_way, against). reverse(if_one_way, both_ways, silent).
reverse(always, _, against).
case(other_way, K) :- member(K, [one_way, both_ways]).
% "A did it to B" is said. In which worlds did B do it to A?
back(one_way, no). back(both_ways, no). back(both_ways, yes).
holds(other_way, V, K) :- reverse(V, K, Z), entailed(W^back(K, W), W^(W == yes), Z).

% ---- 8. Once or often. A date refutes another date only if this very event is stated to happen once. ------------------------------------------
another(if_once, once, against). another(if_once, often, silent).
another(always, _, against).
case(once, K) :- member(K, [once, often]).
too(once, no). too(often, no). too(often, yes).
holds(once, V, K) :- another(V, K, Z), entailed(W^too(K, W), W^(W == yes), Z).

% ---- The check ---------------------------------------------------------------------------------------------------------------------------
same(G, H) :- ( call(G) -> call(H) ; \+ call(H) ).
% For if the claim is true in every world that fits, against if in none, and silent otherwise.
entailed(W^World, W1^Claim, Z) :- W = W1, findall(T, ( World, ( call(Claim) -> T = y ; T = n ) ), Ts), sort(Ts, S), once(member(S-Z0, [[y]-for, [n]-against, [n, y]-silent])), Z == Z0.

check(C, V, N, Bad) :- aggregate_all(count, case(C, _), N), findall(X, ( case(C, X), \+ holds(C, V, X) ), Bad).
main :- forall(version(C, V, Kind, What), ( check(C, V, N, Bad), length(Bad, B), ( Bad = [X|_] -> true ; X = '' ), format("~w\t~w\t~w\t~w of ~w cases fail\t~w\t~w~n", [C, V, Kind, B, N, X, What]) )),
    forall(version(C, V, Kind, _), ( check(C, V, N, Bad), N > 0, ( Kind == right -> Bad == [] ; Bad \== [] ) )), writeln('every right version passes and every wrong one fails').

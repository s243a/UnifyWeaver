% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
% controls.pl: three contracts for tolerance.pl, and wrong Prolog that fails them.
%
%   swipl -q -g main -t halt controls.pl
%
% 1. limit     checked for ALL fractions V, N and R, by SWI's library(clpq), which decides linear conditions exactly. It is a decision by that
%              library and no proof that an independent checker has read.
% 2. declared  all ways to declare up to two tolerances out of a small set
% 3. order     every combination of hard, assumed and default evidence
:- use_module(library(clpq)).
:- use_module(library(apply)).
:- use_module(library(yall)).
:- use_module(library(aggregate)).
:- consult(tolerance).

version(limit, right, right, '').
version(limit, end_included,    wrong, '"about 400" is more than 300 at a tolerance of exactly 25% too').
version(limit, end_left_out,    wrong, '"about 250" isn\'t "not more than 300" at exactly 20%').
version(limit, share_of_asked,  wrong, 'takes the share of the number in the question: 33% for 400 and 300').
version(limit, one_side,        wrong, 'looks at the lower end only, so 250 refutes "more than 300" at any tolerance').
version(limit, nearly_is_about, wrong, 'lets "nearly 300" be a little over 300').
version(declared, right, right, '').
version(declared, built_in,     wrong, 'falls back on a tolerance of its own where none is declared').
version(declared, says_hard,    wrong, 'drops the note that the answer rests on a tolerance').
version(declared, rule_first,   wrong, 'the default rule wins over the assume statement').
version(declared, first_listed, wrong, 'two rules that differ: takes the one that is written first').
version(order, right, right, '').
version(order, assumed_first,   wrong, 'an assumption beats hard evidence').
version(order, default_fills,   wrong, 'a default answers where the text did say something that wasn\'t understood').
version(order, both_is_silent,  wrong, 'hides a hard contradiction, and lets a default answer').
version(order, tag_lost,        wrong, 'passes a default off as hard evidence').

% ---- 1. limit ------------------------------------------------------------------------------------------------------------------------------
table(right, S, W, G, V, N, R, C) :- holds_if(S, W, G, V, N, R, C).
table(end_included, S, W, G, V, N, R, C) :- holds_if(S, W, G, V, N, R, C0), ( C0 = (A < B) -> C = (A =< B) ; C = C0 ).
table(end_left_out, S, W, G, V, N, R, C) :- holds_if(S, W, G, V, N, R, C0), ( C0 = (A =< B), A == R -> C = (A < B) ; C = C0 ).
% T = R/V is at most (V-N)/N means R =< (V-N)*V/N, which isn't linear. With N = 300 fixed in V = 4/3 N it is: R < 4/9 N in place of 1/3 N.
table(share_of_asked, S, W, G, V, N, R, C) :- holds_if(S, W, G, V, N, R, C0), ( S-W-G == both-more-for -> C = (R < 4/3*(V-N)), {V = 4/3*N} ; C = C0 ).
table(one_side, S, W, G, V, N, R, C) :- holds_if(S, W, G, V, N, R, C0), ( S-W-G == both-more-against -> C = (V-R =< N) ; C = C0 ).
table(nearly_is_about, under, W, G, V, N, R, C) :- holds_if(both, W, G, V, N, R, C).
table(nearly_is_about, both, W, G, V, N, R, C) :- holds_if(both, W, G, V, N, R, C).

room(both, V, N, R) :- {V > 0, N > 0, R >= 0}.
room(under, V, N, R) :- {V > 0, N > 0, R > 0}.
in(both, V, R, X) :- {X >= V-R, X =< V+R}.
in(under, V, R, X) :- {X >= V-R, X < V}.
out(both, V, R, X) :- {X < V-R} ; {X > V+R}.
out(under, V, R, X) :- {X < V-R} ; {X >= V}.
not_so(A < B) :- {A >= B}.
not_so(A =< B) :- {A > B}.
not_so(A > B) :- {A =< B}.
not_so(A >= B) :- {A < B}.
is_so(more, for, X, N, X > N). is_so(more, against, X, N, X =< N). is_so(less, for, X, N, X < N). is_so(less, against, X, N, X >= N).
is_so(least, G, X, N, C) :- turn(G, H), is_so(less, H, X, N, C).
is_so(most, G, X, N, C) :- turn(G, H), is_so(more, H, X, N, C).
turn(for, against). turn(against, for).
% The condition is met, and still some size in there doesn't give the sign.
breach(T, S, W, G, says_too_much) :- room(S, V, N, R), table(T, S, W, G, V, N, R, C), {C}, in(S, V, R, X), is_so(W, G, X, N, Q), not_so(Q), !.
% The condition isn't met, and still every size gives the sign. It is enough to look at the two ends and, for the end that is left out, at the
% middle between N and V: if one of them is in there and doesn't give the sign, not every size does.
breach(T, S, W, G, says_too_little) :- room(S, V, N, R), table(T, S, W, G, V, N, R, C), not_so(C), {A = V-R, B = V+R, M = (V+N)/2}, is_so(W, G, X, N, Q), ok(A, S, V, R, X, Q), ok(B, S, V, R, X, Q), ok(M, S, V, R, X, Q), !.
ok(P, S, V, R, X, Q) :- copy(P, X, Q, Q1), ( out(S, V, R, P) ; {Q1} ).
copy(P, X, Q, Q1) :- Q =.. [Op, L, N], L == X, Q1 =.. [Op, P, N].

% ---- 2. declared ----------------------------------------------------------------------------------------------------------------------------
t(relative(1 rdiv 50)). t(relative(1 rdiv 5)). t(absolute(150)).
subset([]). subset([A]) :- t(A). subset([A, B]) :- t(A), t(B), A \== B.
numbers(V, N) :- member(V, [250, 310, 400]), member(N, [200, 300]).
declared_case(Ds-As-V-N) :- subset(Ds), subset(As), numbers(V, N).
% What the contract wants, said without the code it checks: the one tolerance that counts, and then every size on a grid that holds the ends.
declared_ok(T, Ds-As-V-N) :- reply(T, Ds, As, V, N, State, How), ( As = [] -> L = Ds, F = default_rule ; L = As, F = assume(here) ),
    (   L = [X] -> ( X = relative(S) -> R is S*V ; X = absolute(R) ), Lo is V-R, Hi is V+R,
            ( Lo > N -> State == for, How = assumed(X, F) ; Hi =< N -> State == against, How = assumed(X, F) ; State == insufficient, How = straddles(X, F) )
    ;   State == insufficient, ( L = [] -> How == no_tolerance_declared ; How = differ(_, F) ) ).
reply(T, Ds, As, V, N, State, How) :- retractall(default_tolerance(_, _, _)), retractall(assume(_, _)),
    forall(member(D, Ds), assertz(default_tolerance(about, length, D))), forall(member(A, As), assertz(assume(here, tolerance(about, length, A)))),
    reply1(T, Ds, As, V, N, State, How), retractall(default_tolerance(_, _, _)), retractall(assume(_, _)).
ask(V, N, State, How) :- answer(said(about, V, length), more, N, here, answer(State, How, _)).
reply1(right, _, _, V, N, State, How) :- ask(V, N, State, How).
reply1(built_in, Ds, As, V, N, State, How) :- ( Ds-As == []-[] -> assertz(default_tolerance(about, length, relative(1 rdiv 10))) ; true ), ask(V, N, State, How).
reply1(says_hard, _, _, V, N, State, How) :- ask(V, N, State, H), ( H = assumed(_, _) -> How = hard ; How = H ).
reply1(rule_first, Ds, _, V, N, State, How) :- ( Ds == [] -> true ; retractall(assume(_, _)) ), ask(V, N, State, How).
reply1(first_listed, Ds, As, V, N, State, How) :- ( As = [A, _] -> retractall(assume(_, _)), assertz(assume(here, tolerance(about, length, A))) ; true ),
    ( Ds = [D, _] -> retractall(default_tolerance(_, _, _)), assertz(default_tolerance(about, length, D)) ; true ), ask(V, N, State, How).

% ---- 3. order ------------------------------------------------------------------------------------------------------------------------------
order_case(o(H, Why, As, D)) :- member(H, [for, against, contradiction, silent]), member(Why, [nothing_said, straddles, unclear, not_read]),
    member(As, [[], [for], [against], [against, for]]), member(D, [none, for, against]).
order(right, H, Why, As, D, S, T) :- settle(H, Why, As, D, S, T).
order(assumed_first, H, Why, As, D, S, T) :- ( As = [S] -> T = assumed ; settle(H, Why, As, D, S, T) ).
order(default_fills, H, _, As, D, S, T) :- settle(H, nothing_said, As, D, S, T).
order(both_is_silent, H0, Why, As, D, S, T) :- ( H0 == contradiction -> H = silent ; H = H0 ), settle(H, Why, As, D, S, T).
order(tag_lost, H, Why, As, D, S, T) :- settle(H, Why, As, D, S, T0), ( T0 == default -> T = hard ; T = T0 ).
% Hard evidence is always what comes out. "Hard" is said of nothing else. An assumption comes before a default, and a default answers only
% where nothing was said. Where none of them has an answer, none is given.
order_ok(V, o(H, Why, As, D)) :- order(V, H, Why, As, D, S, T),
    ( H \== silent -> S-T == H-hard ; T \== hard ), ( T == assumed -> As == [S] ; true ), ( T == default -> Why-As == nothing_said-[], S == D ; true ),
    ( S == insufficient -> ( As = [_, _] ; As == [], ( D == none ; Why \== nothing_said ) ) ; true ).

% ---- The check ------------------------------------------------------------------------------------------------------------------------------
check(limit, V, N, Bad) :- findall(S-W-G, ( member(S, [both, under]), member(W, [more, less, least, most]), member(G, [for, against]) ), L), length(L, N),
    findall(S-W-G-How, ( member(S-W-G, L), breach(V, S, W, G, How) ), Bad).
check(declared, V, N, Bad) :- findall(C, declared_case(C), L), length(L, N), exclude(declared_ok(V), L, Bad).
check(order, V, N, Bad) :- findall(C, order_case(C), L), length(L, N), exclude(order_ok(V), L, Bad).
main :- findall(ok, ( version(C, V, Kind, What), check(C, V, N, Bad), length(Bad, B), ( Bad = [X|_] -> true ; X = '' ),
        format("~w\t~w\t~w\t~w of ~w cases fail\t~w\t~w~n", [C, V, Kind, B, N, X, What]), ( Kind == right -> B =:= 0 ; B > 0 ) ), Ok),
    aggregate_all(count, version(_, _, _, _), All), length(Ok, All), writeln('every right version passes and every wrong one fails').

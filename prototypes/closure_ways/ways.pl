:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The ways of docs/proposals/CLOSURE_WAYS_COMPARED.md as Prolog programs, and a
% sketch of a declaration of what runs where. It says what each step has to
% give. It is no fast way to get it, and nothing is lowered from it yet.
%
%   swipl prototypes/closure_ways/ways.pl          checks them on random graphs,
%                                                  then prints what crosses
%
% The question is that of span.pl and closest.pl, which are read as they are.

:- use_module(library(aggregate)).
:- use_module(library(lists)).
:- use_module(library(ordsets)).
:- use_module(library(random)).

:- multifile broader/2.
:- dynamic broader/2, gone/2, come/2.
:- discontiguous mode/1.
mode(_).
:- [examples/ptx_category_neighbours/span, examples/ptx_category_neighbours/closest].

node(X) :- nodes(N), between(1, N, X).
:- dynamic nodes/1.

% ---- From scratch: the sweep. Ways 1 and 2 are both this program.

% a loop goes by its least member; a category on none is its own
loop(X, K) :- node(X), aggregate_all(min(Y), (Y = X ; below(X, Y), below(Y, X)), K).

% links between loops
up(J, K) :- distinct(J-K, (broader(C, P), loop(C, J), loop(P, K), J \== K)).

% a row: all that is below. The levels of the built sweep are the order in which
% rows get finished. That is a schedule and no part of the answer, so they aren't here.
:- table row/2.
row(K, Row) :-
    loop(K, K),
    findall(R, ( up(J, K), findall(X, loop(X, J), Own), row(J, Below), ord_union(Own, Below, R) ), Rs),
    ord_union(Rs, Row).

swept_span(P, N) :- loop(P, K), row(K, Row), length(Row, N).

swept_closest(X, P) :-                                    % closest/2, by these counts
    aggregate_all(min(N, P1),
                  ( broader(X, P1), children(P1, W), W >= 2, W =< 32, swept_span(P1, N) ),
                  min(_, P)).

% ---- By diffs: way 3, and way 4. gone/2 and come/2 are the diff of broader/2.

after(C, P) :- broader(C, P), \+ gone(C, P).
after(C, P) :- come(C, P).

kept(C, P) :- broader(C, P), after(C, P).

changed(C) :- broader(C, P), \+ after(C, P).
changed(C) :- after(C, P), \+ broader(C, P).

% whose membership in somebody's count can differ
:- table affected/1.
affected(D) :- changed(D).
affected(D) :- affected(P), kept(D, P).

% the links above those, before and after
:- table near_old/1, near_new/1.
near_old(D) :- affected(D).
near_old(P) :- near_old(C), broader(C, P).
near_new(D) :- affected(D).
near_new(P) :- near_new(C), after(C, P).
part_old(C, P) :- near_old(C), broader(C, P).
part_new(C, P) :- near_new(C), after(C, P).

% below/2 on each part, for the affected only
:- table old/2, new/2.
old(P, D) :- part_old(D, P), affected(D).
old(P, D) :- part_old(C, P), old(C, D).
new(P, D) :- part_new(D, P), affected(D).
new(P, D) :- part_new(C, P), new(C, D).

span_after(P, N) :-
    span(P, N0),
    aggregate_all(count, ( old(P, D), \+ old(D, P) ), Less),
    aggregate_all(count, ( new(P, D), \+ new(D, P) ), More),
    N is N0 - Less + More.

children_after(P, W) :- aggregate_all(count, after(_, P), W).

closest_after(X, P) :-
    aggregate_all(min(N, P1),
                  ( after(X, P1), children_after(P1, W), W >= 2, W =< 32, span_after(P1, N) ),
                  min(_, P)).

% ---- Where things run: a sketch. Every predicate of a way has a place, and
% both means that each side keeps a copy.

:- discontiguous place/3.
place(1, cpu, [broader/2, below/2, loop/2, up/2, row/2, swept_span/2, children/2, swept_closest/2]).
place(2, cpu, [broader/2, below/2, loop/2, up/2]).
place(2, gpu, [row/2, swept_span/2, children/2, swept_closest/2]).
place(3, both, [broader/2, after/2]).
place(3, cpu, [gone/2, come/2, kept/2, changed/1, affected/1, near_old/1, near_new/1, part_old/2, part_new/2]).
place(3, gpu, [span/2, old/2, new/2, span_after/2, children_after/2, closest_after/2]).
place(4, cpu, [gone/2, come/2]).
place(4, gpu, [broader/2, after/2, kept/2, changed/1, affected/1, near_old/1, near_new/1, part_old/2, part_new/2,
               span/2, old/2, new/2, span_after/2, children_after/2, closest_after/2]).

on(Way, PI, Side) :- place(Way, Where, PIs), memberchk(PI, PIs), ( Where == both -> member(Side, [cpu, gpu]) ; Side = Where ).

%  reads(+Way, +PI, -Q): a clause of PI calls Q. span/2 in ways 3 and 4 stands for the counts
%  that the last update left, a table that is kept and not worked out again.
reads(Way, PI, _) :- Way >= 3, PI == span/2, !, fail.
reads(_, Name/Arity, Q) :-
    functor(H, Name, Arity),
    ( predicate_property(H, defined) -> true ; throw(error(not_defined(Name/Arity), _)) ),
    clause(H, B), called(B, Q).

%  Anything that isn't understood here is an error, and not taken for a call that reads nothing.
called(V, _) :- var(V), !, throw(error(call_of_a_variable, _)).
called((A, B), Q) :- !, ( called(A, Q) ; called(B, Q) ).
called((A ; B), Q) :- !, ( called(A, Q) ; called(B, Q) ).
called(Wrapped, Q) :- wraps(Wrapped, A), !, called(A, Q).
called(G, Q) :- functor(G, Name, Arity), ( reads_nothing(Name/Arity) -> fail ; Q = Name/Arity ).

wraps(\+ A, A).
wraps(distinct(_, A), A).
wraps(findall(_, A, _), A).
wraps(aggregate_all(_, A, _), A).
wraps(start_tabling(_, A), A).

reads_nothing(PI) :- memberchk(PI, [true/0, (=)/2, (\==)/2, (>=)/2, (=<)/2, (is)/2, length/2, ord_union/2, ord_union/3,
                                    node/1]).     % the numbers 1..N, known to both

%  crosses(+Way, -PI, -From, -To): one side reads what only the other has. This is who depends on
%  whom. It is no plan of transfers: when, in what form and under which version isn't said.
crosses(Way, PI, From, To) :-
    distinct(PI-To, ( place(Way, _, PIs), member(R, PIs), on(Way, R, To), reads(Way, R, PI),
                      ( on(Way, PI, _) -> true ; throw(error(no_place(Way, PI), _)) ),
                      \+ on(Way, PI, To) )),
    on(Way, PI, From).

% ---- The check

graph(N, M) :-
    abolish_all_tables,
    maplist(retractall, [broader(_, _), gone(_, _), come(_, _), nodes(_)]),
    assertz(nodes(N)),
    forall(between(1, M, _), ( random_between(1, N, C), random_between(1, N, P), ( broader(C, P) -> true ; assertz(broader(C, P)) ) )),
    findall(C-P, broader(C, P), Ls), random_permutation(Ls, Mixed), random_between(0, 3, G),
    forall(( nth1(I, Mixed, C-P), I =< G ), assertz(gone(C, P))),
    random_between(0, 3, K),
    forall(between(1, K, _), ( random_between(1, N, C), random_between(1, N, P), ( after(C, P) -> true ; assertz(come(C, P)) ) )).

answers(Count, Pick, Cs, Ps) :-
    findall(X-N, ( node(X), call(Count, X, N) ), Cs),
    findall(X-P, ( node(X), call(Pick, X, P) ), Ps).

right :-
    random_between(1, 12, N), M is 2 * N, random_between(0, M, L), graph(N, L),
    answers(span, closest, Cs, Ps), length(Cs, N),
    answers(swept_span, swept_closest, Cs, Ps),
    answers(span_after, closest_after, Ca, Pa),
    findall(C-P, after(C, P), Ls),
    abolish_all_tables, retractall(broader(_, _)), retractall(gone(_, _)), retractall(come(_, _)),
    forall(member(C-P, Ls), assertz(broader(C, P))),
    answers(span, closest, Ca, Pa),
    nb_getval(tried, t(T, Loops, Changed)),
    ( node(X), below(X, Y), X \== Y, below(Y, X) -> L1 is Loops + 1 ; L1 = Loops ),
    ( Ca == Cs -> C1 = Changed ; C1 is Changed + 1 ),
    T1 is T + 1, nb_setval(tried, t(T1, L1, C1)).

check(Times) :-
    set_random(seed(7)), nb_setval(tried, t(0, 0, 0)),
    forall(between(1, Times, I), ( right -> true ; throw(error(wrong_answer(I), _)) )),
    nb_getval(tried, t(T, L, C)),
    format("~w graphs right, ~w with loops, ~w whose counts a diff changed~n", [T, L, C]).

main :-
    check(1500),
    forall(member(W, [1, 2, 3, 4]),
           ( findall(P-F-T, crosses(W, P, F, T), Cs),
             format("way ~w:", [W]),
             ( Cs == [] -> format(" nothing crosses") ; forall(member(P-F-T, Cs), format(" ~w ~w>~w", [P, F, T])) ), nl )).

:- initialization((catch(main, E, (print_message(error, E), halt(1))), halt)).

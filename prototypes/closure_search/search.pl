:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A trial for docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md: an update of the
% counts as three closures, what a lowering could read off them, and a
% declaration of where each step runs. Nothing is lowered from it yet.
%
%   swipl prototypes/closure_search/search.pl     checks the program on random
%                                                 graphs, then prints the plans

:- use_module(library(aggregate)).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(random)).

:- discontiguous have/3, run/4.
:- dynamic broader/2, gone/2, come/2, nodes/1.

% ---- The program. broader/2 has the links, gone/2 and come/2 what changes.

:- table below/2.
below(P, D) :- broader(D, P).
below(P, D) :- broader(C, P), below(C, D).

span(P, N) :- aggregate_all(count, ( below(P, D), \+ below(D, P) ), N).

after(C, P) :- broader(C, P), \+ gone(C, P).
after(C, P) :- come(C, P).

seed(C) :- gone(C, _).
seed(C) :- come(C, _).

% whose place in somebody's count can change
:- table affected/1.
affected(D) :- seed(D).
affected(D) :- affected(P), broader(D, P).

% below/2, for those only, before and after
:- table old/2, new/2.
old(P, D) :- broader(D, P), affected(D).
old(P, D) :- broader(C, P), old(C, D).
new(P, D) :- after(D, P), affected(D).
new(P, D) :- after(C, P), new(C, D).

lost(P, N) :- aggregate_all(count, ( old(P, D), \+ old(D, P) ), N).
won(P, N)  :- aggregate_all(count, ( new(P, D), \+ new(D, P) ), N).

span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 - L + W.

% ---- What a closure says to a search: reach{start, links, from, to, holds}.
% A set has one bit for each node, a relation one for each of its columns.

closure(Name/1, reach{predicate:Name/1, start:S/1, links:E/2, from:From, to:To, holds:bit}) :-
    clauses(Name/1, [(H1 :- B1), (H2 :- B2)]),
    H1 =.. [Name, D1], B1 =.. [S, D1], var(D1), S \== Name,
    H2 =.. [Name, D], B2 = (G1, G2), G1 =.. [Name, P], link(G2, P, D, E, From, To).
closure(Name/2, reach{predicate:Name/2, start:S/1, links:E/2, from:From, to:To, holds:columns}) :-
    clauses(Name/2, [(H1 :- B1), (H2 :- B2)]),
    H1 =.. [Name, P1, D1], B1 = (L1, W), W =.. [S, D1], link(L1, D1, P1, E, From, To),
    H2 =.. [Name, P, D], B2 = (L2, G), G =.. [Name, C, D], link(L2, C, P, E, From, To).

link(Goal, X, Y, E, From, To) :-
    var(X), var(Y), X \== Y, Goal =.. [E | Args], length(Args, 2),
    nth1(From, Args, A), A == X, nth1(To, Args, B), B == Y.

clauses(Name/Arity, Cs) :-
    functor(H, Name, Arity), predicate_property(H, tabled),
    findall((H :- B), ( clause(H, B0), ( B0 = start_tabling(_, _) -> fail ; B = B0 ) ), Cs0),
    ( Cs0 == [] -> atom_concat(Name, ' tabled', T), H =.. [_ | As], W =.. [T | As],
      findall((H :- B), clause(W, B), Cs) ; Cs = Cs0 ).

% ---- What runs where, and how: run(Build, Predicate, Side, Methods). The first method that
% fits an update is taken, so every way out is named here.

run(cpu_gpu, [after/2, seed/1],        cpu, [rows]).
run(cpu_gpu, [affected/1],             cpu, [search]).
run(cpu_gpu, [old/2, new/2],           gpu, [sweep]).
run(cpu_gpu, [lost/2, won/2],          gpu, [count]).
run(cpu_gpu, [span_after/2],           gpu, [add]).

run(mostly_gpu, [seed/1],              cpu, [rows]).
run(mostly_gpu, [affected/1],          cpu, [search]).
run(mostly_gpu, [after/2],             gpu, [rows]).
run(mostly_gpu, [old/2, new/2],        gpu, [search(64), sweep]).
run(mostly_gpu, [lost/2, won/2],       gpu, [count]).
run(mostly_gpu, [span_after/2],        gpu, [add]).

run(cpu, [after/2, seed/1],            cpu, [rows]).
run(cpu, [affected/1],                 cpu, [search]).
run(cpu, [old/2, new/2],               cpu, [search(1024)]).
run(cpu, [lost/2, won/2],              cpu, [count]).
run(cpu, [span_after/2],               cpu, [add]).

run(gpu, [after/2, seed/1],            gpu, [rows]).
run(gpu, [affected/1],                 gpu, [search]).
run(gpu, [old/2, new/2],               gpu, [search(64), sweep]).
run(gpu, [lost/2, won/2],              gpu, [count]).
run(gpu, [span_after/2],               gpu, [add]).

%  kept(Build, Table, Sides): a table that stays between updates.
kept(cpu, [broader/2, span/2], [cpu]) :- !.
kept(_, [broader/2], [cpu, gpu]).
kept(_, [span/2], [gpu]).

%  have(Method, Side, Shape): what there would be to choose from after the first step of the design.
have(rows, cpu, any).      have(rows, gpu, any).
have(search, cpu, bit).    have(search(_), cpu, columns).
have(search(_), gpu, columns).
have(sweep, gpu, columns).
have(count, cpu, any).     have(count, gpu, any).
have(add, cpu, any).       have(add, gpu, any).

shape(PI, Shape) :- ( closure(PI, R) -> Shape = R.holds ; Shape = any ).

program([after/2, seed/1, affected/1, old/2, new/2, lost/2, won/2, span_after/2]).
given([gone/2, come/2]).                                  % comes with each update, from the host

%  plan(+Build, -Crossings) or an error that names what is missing.
plan(Build, Crossings) :-
    program(PIs),
    forall(member(PI, PIs),
           ( findall(Side-Ms, ( run(Build, L, Side, Ms), memberchk(PI, L) ), Found),
             ( Found = [Side-Ms] -> true ; throw(error(not_one_place(Build, PI, Found), _)) ),
             shape(PI, Shape),
             forall(member(M, Ms), ( have(M, Side, Shape) -> true ; throw(error(no_way_to(PI, M, Side), _)) )) )),
    findall(PI-To, ( member(R, PIs), on(Build, R, To), reads(R, PI), \+ on(Build, PI, To) ), Cs),
    sort(Cs, Crossings).

on(_, PI, cpu) :- given(L), memberchk(PI, L).
on(Build, PI, Side) :- kept(Build, L, Sides), memberchk(PI, L), member(Side, Sides).
on(Build, PI, Side) :- run(Build, L, Side, _), memberchk(PI, L).

reads(R, PI) :-
    R = N/A, functor(H, N, A),
    ( predicate_property(H, tabled) -> clauses(R, Cs) ; findall((H :- B), clause(H, B), Cs) ),
    member((_ :- Body), Cs), called(Body, PI), PI \== R.

called(V, _) :- var(V), !, throw(error(call_of_a_variable, _)).
called((A, B), Q) :- !, ( called(A, Q) ; called(B, Q) ).
called(\+ A, Q) :- !, called(A, Q).
called(aggregate_all(_, A, _), Q) :- !, called(A, Q).
called(_ is _, _) :- !, fail.
called(G, N/A) :- functor(G, N, A).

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

counts(Name, Cs) :- nodes(N), findall(X-S, ( between(1, N, X), call(Name, X, S) ), Cs).

right :-
    random_between(1, 12, N), M is 2 * N, random_between(0, M, L), graph(N, L),
    counts(span, Before), counts(span_after, After),
    ( below(X, Y), X \== Y, below(Y, X) -> Loop = 1 ; Loop = 0 ),
    findall(C-P, after(C, P), Ls),
    abolish_all_tables, maplist(retractall, [broader(_, _), gone(_, _), come(_, _)]),
    forall(member(C-P, Ls), assertz(broader(C, P))),
    counts(span, After),
    nb_getval(tried, t(T, O, Ch)), T1 is T + 1, O1 is O + Loop,
    ( After == Before -> C1 = Ch ; C1 is Ch + 1 ), nb_setval(tried, t(T1, O1, C1)).

main :-
    set_random(seed(7)), nb_setval(tried, t(0, 0, 0)),
    forall(between(1, 2000, I), ( right -> true ; throw(error(wrong_answer(I), _)) )),
    nb_getval(tried, t(T, L, C)),
    format("~w updates right, ~w of graphs with loops, ~w that changed a count~n~n", [T, L, C]),
    forall(member(PI, [affected/1, old/2, new/2]), ( closure(PI, R) -> format("~w: starts at ~w, over ~w from ~w to ~w, ~w~n", [PI, R.start, R.links, R.from, R.to, R.holds]) ; throw(error(no_closure(PI), _)) )),
    nl,
    forall(member(B, [cpu_gpu, mostly_gpu, cpu, gpu]),
           ( catch(( plan(B, Cs), format("~w: crosses ~w~n", [B, Cs]) ),
                   error(Why, _), format("~w: refused, ~w~n", [B, Why])) )).

:- initialization((catch(main, E, (print_message(error, E), halt(1))), halt)).

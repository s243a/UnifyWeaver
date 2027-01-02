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
:- use_module(library(yall)).

:- discontiguous have/3, run/4.
:- dynamic broader/2, gone/2, come/2.

% ---- The program. broader/2 has the links. gone/2 and come/2 are the links that are there on one
% side only, as sets: a fact that is there twice and loses one copy is in neither, nor is one that
% goes and comes again. net/3 makes them from the edits. The edits themselves, with copies and
% their order, are what the picks and children/2 go by, and are no part of this.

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
% A set has one bit for each node, a relation one for each of its columns. The two clauses have to be
% variants of a pattern as a whole, so no variable may be another one or stand anywhere else.

closure(Name/1, reach{predicate:Name/1, start:S/1, links:E/2, from:From, to:To, holds:bit}) :-
    clauses(Name/1, [Base, Step]),
    Base = (_ :- B1), functor(B1, S, 1), S \== Name,
    H1 =.. [Name, D1], W1 =.. [S, D1], Base =@= (H1 :- W1),
    Step = (_ :- (_, L)), functor(L, E, 2), E \== Name, link(E, P, D, From, To, Link),
    H2 =.. [Name, D], G2 =.. [Name, P], Step =@= (H2 :- G2, Link), !.
closure(Name/2, reach{predicate:Name/2, start:S/1, links:E/2, from:From, to:To, holds:columns}) :-
    clauses(Name/2, [Base, Step]),
    Base = (_ :- (L1, B1)), functor(B1, S, 1), functor(L1, E, 2), S \== Name, E \== Name,
    link(E, D1, P1, From, To, Link1),
    H1 =.. [Name, P1, D1], W1 =.. [S, D1], Base =@= (H1 :- Link1, W1),
    link(E, C, P, From, To, Link2),                       % the same way round
    H2 =.. [Name, P, D], G2 =.. [Name, C, D], Step =@= (H2 :- Link2, G2), !.

link(E, X, Y, 1, 2, Link) :- Link =.. [E, X, Y].
link(E, X, Y, 2, 1, Link) :- Link =.. [E, Y, X].

clauses(Name/Arity, Cs) :-
    functor(H, Name, Arity), predicate_property(H, tabled),
    findall((H :- B), ( clause(H, B0), ( B0 = start_tabling(_, _) -> fail ; B = B0 ) ), Cs0),
    ( Cs0 == [] -> atom_concat(Name, ' tabled', T), H =.. [_ | As], W =.. [T | As],
      findall((H :- B), clause(W, B), Cs) ; Cs = Cs0 ).

% ---- What runs where, and how: run(Build, Predicates, Side, Methods). The first method that
% fits an update is taken, so every way out is named here. Something that fails is no misfit: then
% the update fails, and no other method is tried.

run(cpu_gpu, [after/2, seed/1],        cpu, [rows]).
run(cpu_gpu, [affected/1],             cpu, [search]).
run(cpu_gpu, [old/2, new/2],           gpu, [sweep]).
run(cpu_gpu, [lost/2, won/2],          gpu, [count]).
run(cpu_gpu, [span_after/2],           cpu, [add, recount]).       % recount: from scratch, a build of its own

run(mostly_gpu, [seed/1],              cpu, [rows]).
run(mostly_gpu, [affected/1],          cpu, [search]).
run(mostly_gpu, [after/2],             gpu, [rows]).
run(mostly_gpu, [old/2, new/2],        gpu, [search(64), sweep]).
run(mostly_gpu, [lost/2, won/2],       gpu, [count]).
run(mostly_gpu, [span_after/2],        gpu, [add, recount]).

run(cpu, [after/2, seed/1],            cpu, [rows]).
run(cpu, [affected/1],                 cpu, [search]).
run(cpu, [old/2, new/2],               cpu, [search(1024)]).
run(cpu, [lost/2, won/2],              cpu, [count]).
run(cpu, [span_after/2],               cpu, [add, recount]).

run(gpu, [after/2, seed/1],            gpu, [rows]).
run(gpu, [affected/1],                 gpu, [search]).
run(gpu, [old/2, new/2],               gpu, [search(64), sweep]).
run(gpu, [lost/2, won/2],              gpu, [count]).
run(gpu, [span_after/2],               gpu, [add, recount]).

%  kept(Build, Tables, Owner, Copies): what stays between updates. The owner's is the truth, and a
%  copy takes the owner's version or is thrown away.
kept(cpu,        [broader/2, span/2], cpu, []).
kept(cpu_gpu,    [broader/2, span/2], cpu, [gpu]).
kept(mostly_gpu, [broader/2, span/2], cpu, [gpu]).
kept(gpu,        [broader/2, span/2], gpu, []).

%  have(Method, Side, Shape, State): built, or planned in the design, which is no way to run anything.
have(rows, cpu, any, built).          have(rows, gpu, any, built).
have(search, cpu, bit, built).        have(search(_), cpu, columns, planned).
have(search(_), gpu, columns, planned).
have(sweep, gpu, columns, built).
have(count, cpu, any, planned).       have(count, gpu, any, built).
have(add, cpu, any, built).           have(add, gpu, any, planned).
have(recount, cpu, any, built).       have(recount, gpu, any, built).

%  A method may take something made elsewhere in place of what its clauses read: the sweep takes a
%  small graph with its levels.
wants(sweep, PI, layout(PI), cpu).

shape(PI, Shape) :- ( closure(PI, R) -> Shape = R.holds ; Shape = any ).

program([after/2, seed/1, affected/1, old/2, new/2, lost/2, won/2, span_after/2]).
given([gone/2, come/2]).                                  % comes with each update, from the host

%  plan(+Build, -Crosses, -Planned) or an error that names what is wrong. Crosses is who depends on
%  what from the other side. It is no schedule: when, in what form and who says it arrived isn't in it.
plan(Build, Crosses, Planned) :-
    findall(run(L, S, M), run(Build, L, S, M), Runs), plan(Build, Runs, Crosses, Planned).

plan(Build, Runs, Crosses, Planned) :-
    program(PIs),
    ( Runs == [] -> throw(error(no_such_build(Build), _)) ; true ),
    forall(( member(run(L, _, _), Runs), member(PI, L) ), ( memberchk(PI, PIs) -> true ; throw(error(not_in_the_program(PI), _)) )),
    forall(member(PI, PIs),
           ( findall(S-Ms, ( member(run(L, S, Ms), Runs), member(PI, L) ), Found),
             ( Found = [Side-Ms] -> true ; throw(error(not_one_place(PI, Found), _)) ),
             ( Ms = [_ | _] -> true ; throw(error(no_method(PI), _)) ),
             shape(PI, Shape),
             forall(member(M, Ms), ( sound(M), have(M, Side, Shape, _) -> true ; throw(error(no_way_to(PI, M, Side), _)) )),
             forall(reads(PI, Q), ( known(Build, Q, PIs) -> true ; throw(error(no_place(Q), _)) )) )),
    findall(Q-To, ( member(run(L, To, Ms), Runs), member(PI, L), once(( member(M, Ms), \+ wants(M, PI, _, _) )),
                    reads(PI, Q), \+ at(Build, Runs, Q, To) ), C1),
    findall(W-To, ( member(run(L, To, Ms), Runs), member(PI, L), member(M, Ms), wants(M, PI, W, From), From \== To ), C2),
    append(C1, C2, C3), sort(C3, Crosses),
    findall(M-Side, ( member(run(L, Side, Ms), Runs), member(PI, L), member(M, Ms), shape(PI, Shape), have(M, Side, Shape, planned) ), P1),
    sort(P1, Planned).

sound(M) :- ground(M), ( M = search(K) -> integer(K), K >= 1 ; atom(M) ).

known(_, Q, PIs) :- ( memberchk(Q, PIs) ; given(G), memberchk(Q, G) ), !.
known(Build, Q, _) :- kept(Build, L, _, _), memberchk(Q, L), !.

at(_, _, PI, cpu) :- given(L), memberchk(PI, L).
at(Build, _, PI, Side) :- kept(Build, L, Owner, Copies), memberchk(PI, L), member(Side, [Owner | Copies]).
at(_, Runs, PI, Side) :- member(run(L, Side, _), Runs), memberchk(PI, L).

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

%  Facts with copies, edits with copies, one of which may undo another. Only the net change of the set
%  becomes gone/2 and come/2.
net(Facts, Remove, Add, After, Gone, Come) :-
    foldl([X, L0, L]>>once(select(X, L0, L)), Remove, Facts, Left), append(Left, Add, After),
    sort(Facts, S0), sort(After, S1), subtract(S0, S1, Gone), subtract(S1, S0, Come).

links(Name, Ls) :- F =.. [Name, _, _], retractall(F), forall(member(C-P, Ls), ( G =.. [Name, C, P], assertz(G) )).

link_of(N, C-P) :- random_between(1, N, C), random_between(1, N, P).

counts(Name, N, Cs) :- findall(X-S, ( between(1, N, X), call(Name, X, S) ), Cs).

right :-
    random_between(1, 12, N), M is 2 * N, random_between(0, M, L), random_between(0, 3, G), random_between(0, 3, K),
    length(Fs, L), maplist(link_of(N), Fs), length(New, K), maplist(link_of(N), New),
    ( Fs = [F | _], maybe -> Facts = [F | Fs] ; Facts = Fs ),
    random_permutation(Facts, Mixed), length(Facts, All), G1 is min(G, All), length(Remove, G1), append(Remove, _, Mixed),
    ( Remove = [R | _], maybe(0.2) -> Add = [R | New] ; Add = New ),
    net(Facts, Remove, Add, After, Gone, Come),
    abolish_all_tables, links(broader, Facts), links(gone, Gone), links(come, Come),
    counts(span, N, Before), counts(span_after, N, Mine),
    ( below(X, Y), X \== Y, below(Y, X) -> Loop = 1 ; Loop = 0 ),
    abolish_all_tables, links(broader, After), links(gone, []), links(come, []),
    counts(span, N, Mine),
    length(Gone, Ng), length(Come, Nc), length(Add, Na),
    nb_getval(tried, t(T, O, Ch, Net)), T1 is T + 1, O1 is O + Loop,
    ( Mine == Before -> C1 = Ch ; C1 is Ch + 1 ), ( Ng + Nc < G1 + Na -> Net1 is Net + 1 ; Net1 = Net ),
    nb_setval(tried, t(T1, O1, C1, Net1)).

%  Closures that look like it and aren't, and declarations that say too little or too much.
:- table same/2, back/2, short/2, both/1, twice/1.
same(P, D) :- broader(D, P), affected(D).          % C is D in the step
same(P, D) :- broader(D, P), same(D, D).
back(P, D) :- broader(D, P), affected(D).          % the other way round in the step
back(P, D) :- broader(P, C), back(C, D).
short(P, D) :- broader(D, P), affected(D).         % P is D in the head
short(P, P) :- broader(C, P), short(C, P).
both(D) :- seed(D).                                % a condition beside the link
both(D) :- both(P), broader(D, P), \+ gone(D, P).
twice(D) :- seed(D).                               % a third clause
twice(D) :- twice(P), broader(D, P).
twice(D) :- twice(P), broader(P, D).

bad([run([after/2, seed/1, affected/1, old/2, new/2, lost/2, won/2], cpu, [rows])]).
bad(Runs) :- runs(cpu_gpu, Rs), select(run([old/2, new/2], S, _), Rs, R1), member(M, [[], [search(0)], [search(_)], [guess]]), Runs = [run([old/2, new/2], S, M) | R1].
bad([run([seed/1], gpu, [rows]) | Rs]) :- runs(cpu_gpu, Rs).
bad([run([elsewhere/2], cpu, [rows]) | Rs]) :- runs(cpu_gpu, Rs).

runs(Build, Rs) :- findall(run(L, S, M), run(Build, L, S, M), Rs).

main :-
    set_random(seed(7)), nb_setval(tried, t(0, 0, 0, 0)),
    forall(between(1, 2000, I), ( right -> true ; throw(error(wrong_answer(I), _)) )),
    nb_getval(tried, t(T, L, C, Net)),
    format("~w updates right, ~w of graphs with loops, ~w that changed a count, ~w that change fewer links than they have edits~n~n", [T, L, C, Net]),
    forall(member(PI, [affected/1, old/2, new/2]),
           ( closure(PI, R) -> format("~w: starts at ~w, over ~w from ~w to ~w, ~w~n", [PI, R.start, R.links, R.from, R.to, R.holds])
           ; throw(error(no_closure(PI), _)) )),
    forall(member(PI, [same/2, back/2, short/2, both/1, twice/1]), ( closure(PI, _) -> throw(error(taken(PI), _)) ; true )),
    format("five that look like it are refused~n~n"),
    forall(member(B, [cpu_gpu, mostly_gpu, cpu, gpu]),
           catch(( plan(B, Cs, Ps), format("~w: crosses ~w, still to be built ~w~n", [B, Cs, Ps]) ),
                 error(Why, _), format("~w: refused, ~w~n", [B, Why]))),
    forall(bad(Runs), ( catch(plan(cpu_gpu, Runs, _, _), error(Why, _), ( format("  refused: ~w~n", [Why]), fail )) -> throw(error(taken(Runs), _)) ; true )).

:- initialization((catch(main, E, (print_message(error, E), halt(1))), halt)).

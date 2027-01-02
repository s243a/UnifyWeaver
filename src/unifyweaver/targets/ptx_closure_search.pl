:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_closure_search.pl - counts that change with the links: from the clauses
% to searches, and from a declaration to what runs where.
%
% docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md. A tabled closure that starts at
% some nodes,
%
%   :- table affected/1.                          :- table old/2.
%   affected(D) :- seed(D).                       old(P, D) :- broader(D, P), affected(D).
%   affected(D) :- affected(P), broader(D, P).    old(P, D) :- broader(C, P), old(C, D).
%
% becomes the dict that wam_circuit_py/ptx_search.py prints as C++ and runs:
%
%   search{predicate, start, links,        as "Name/Arity"
%          from, to,                       the columns of `links` (1-based) that a
%                                          bit goes from and to
%          holds,                          "bit": in the set or not. "columns": a bit
%                                          for each node of `start`
%          begin: [Op, ...],               one node of `start`
%          visit: [Op, ...]}               one node with something fresh
%
% Ops, on a node's bits V: `seen`, and `fresh` for what it hasn't passed on.
%
%   [give, v]        v goes to this node
%   [take, v]        v := fresh of this node, which is then empty
%   [send, v]        v goes to every node that this one has a link to
%
% where "v goes to p" is: f := v without seen[p]; seen[p] |= f; fresh[p] |= f; and
% p is visited, or visited again, if f isn't empty.
%
% ptx_closure_update/3 takes a whole program of that kind, which says how the
% counts of a span/2 change with the links (examples/ptx_category_neighbours/
% updates.pl). Every clause has to be a variant of the one that is meant, so no
% variable may be another one or stand anywhere else.
%
% ptx_update_plan/5 puts a declaration beside it, run/4 and kept/4, and says
% what then runs where, and what has to cross. It refuses a build that has no
% way to do a part.
%
% What can't be taken is refused with error(ptx_sweep_refused(Reason), _), as in
% ptx_closure_sweep.pl.

:- module(ptx_closure_search, [
    ptx_closure_search/3,      % +Name/Arity, +Program, -Search
    ptx_closure_update/3,      % +Name/2, +Program, -Update
    ptx_update_plan/5          % +Name/2, +Pick, +Program, +Build, -Plan
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(ptx_closure_sweep).

refuse(Reason) :- throw(error(ptx_sweep_refused(Reason), _)).

pi_string(PI, S) :- format(string(S), "~w", [PI]).

% ---------------------------------------------------------------------------
% One closure
% ---------------------------------------------------------------------------

%% ptx_closure_search(+PI, +Program, -Search)
ptx_closure_search(PI, Program, search{predicate:PS, start:SS, links:LS, from:From, to:To, holds:Holds,
                                       begin:Begin, visit:[[take, v], [send, v]]}) :-
    must_be(list, Program),
    search(PI, Program, s(Start, Links, From, To, Holds)),
    plainly_tabled(PI, Program),
    nothing_else_said([PI, Start, Links], [PI, Start], Program),
    ( Holds == bit -> Begin = [[give, v]] ; Begin = [[send, v]] ),
    maplist(pi_string, [PI, Start, Links], [PS, SS, LS]).

search(Name/1, Program, s(Start/1, Links/2, From, To, bit)) :- !,
    two_clauses(Name/1, Program, Base, Step),
    (   Base = (_ :- B), callable(B), functor(B, Start, 1), Start \== Name,
        call_of(Name, [D1], H1), call_of(Start, [D1], W1), Base =@= (H1 :- W1),
        Step = (_ :- (_, L)), callable(L), functor(L, Links, 2), Links \== Name,
        link(Links, P, D, From, To, Link),
        call_of(Name, [D], H2), call_of(Name, [P], G2), Step =@= (H2 :- G2, Link)
    ->  true ; refuse(not_a_search(Name/1)) ).
search(Name/2, Program, s(Start/1, Links/2, From, To, columns)) :- !,
    two_clauses(Name/2, Program, Base, Step),
    (   Base = (_ :- (L, B)), callable(L), callable(B), functor(B, Start, 1), functor(L, Links, 2),
        Start \== Name, Links \== Name,
        link(Links, D1, P1, From, To, Link1),
        call_of(Name, [P1, D1], H1), call_of(Start, [D1], W1), Base =@= (H1 :- Link1, W1),
        link(Links, C, P, From, To, Link2),                 % the same way round
        call_of(Name, [P, D], H2), call_of(Name, [C, D], G2), Step =@= (H2 :- Link2, G2)
    ->  true ; refuse(not_a_search(Name/2)) ).
search(PI, _, _) :- refuse(not_a_search(PI)).

two_clauses(PI, Program, Base, Step) :-
    clauses(PI, Program, Cs),
    ( Cs = [Base, Step] -> true ; length(Cs, N), refuse(clauses(PI, N, 2)) ).

call_of(Name, Args, Goal) :- Goal =.. [Name | Args].

link(Links, X, Y, 1, 2, Goal) :- Goal =.. [Links, X, Y].
link(Links, X, Y, 2, 1, Goal) :- Goal =.. [Links, Y, X].

%  Tabled once, by its name alone: then its answers are the least set that the clauses allow.
plainly_tabled(PI, Program) :-
    PI = Name/_,
    findall(T, ( member((:- table(Ts)), Program), in_list(Ts, T), mentions(T, Name) ), Found),
    ( Found = [T1], T1 == PI -> true ; refuse(not_tabled(PI)) ).

%  Every directive on one of these predicates is known, only some may be tabled, none of those can
%  change as it runs, and no rule rewrites them.
nothing_else_said(PIs, Tabled, Program) :-
    findall(N, member(N/_, PIs), Names),
    forall(( member((:- D), Program), \+ \+ ( member(N, Names), mentions(D, N) ) ),
           ( harmless(D, Names, Tabled) -> true ; refuse(directive(D)) )),
    forall(( member(N, Names), member((:- table(Ts)), Program), mentions(Ts, N), member((:- dynamic(Ds)), Program) ),
           ( mentions(Ds, N) -> refuse(dynamic(N)) ; true )),
    forall(( member(T, Program), nonvar(T), T \= (:- _), ( T = (H :- _) -> true ; H = T ), callable(H), functor(H, F, A) ),
           ( taken(F/A) -> refuse(rewriting_rule(F)) ; true )).

taken(term_expansion/_).     taken(goal_expansion/_).
taken(aggregate_all/3).      taken((is)/2).      taken((\+)/1).

harmless(V, _, _) :- var(V), !, fail.
harmless(mode(M), _, _) :- callable(M).
harmless(table(Ts), Names, Tabled) :-
    forall(( in_list(Ts, T), \+ \+ ( member(N, Names), mentions(T, N) ) ), ( ground(T), memberchk(T, Tabled) )).
harmless(dynamic(_), _, _).
harmless(discontiguous(_), _, _).
harmless(ptx_table(_, _), _, _).
harmless(ptx_id_domain(_), _, _).

% ---------------------------------------------------------------------------
% The change of a count
% ---------------------------------------------------------------------------

%% ptx_closure_update(+PI, +Program, -Update)
%  update{predicate, span, links, gone, come, after, seed,      names
%         affected, old, new,                                   searches
%         lost, won, count: [Op, ...], combine: [Op, ...],
%         sweep}                                                span/2 from scratch
%
%  Ops of `count`, on a node's bits V when its search is over:
%    [popc, n, v]       n := number of bits in v
%    [less_own, n, v]   n := n less the bits of nodes d that have this node's own bit
%  and of `combine`, in the order of the clause:
%    [sub, lost], [add, won]
ptx_closure_update(PI, Program, update{
        predicate:PS, span:SpanS, links:TS, gone:GoneS, come:ComeS, after:AfterS, seed:SeedS,
        affected:Affected, old:Old, new:New, lost:LostS, won:WonS,
        count:[[popc, n, v], [less_own, n, v]], combine:[[sub, lost], [add, won]], sweep:Sweep}) :-
    must_be(list, Program),
    (   PI = Name/2, atom(Name) -> true ; refuse(not_an_update(PI)) ),
    clauses(PI, Program, Cs),
    (   Cs = [(H :- B)], B = (G1, G2, G3, _), callable(G1), callable(G2), callable(G3),
        functor(G1, Span, 2), functor(G2, Lost, 2), functor(G3, Won, 2),
        call_of(Name, [P, N1], H1), call_of(Span, [P, N0], S1), call_of(Lost, [P, L], S2), call_of(Won, [P, W], S3),
        (H :- B) =@= (H1 :- S1, S2, S3, N1 is N0 - L + W)
    ->  true ; refuse(not_an_update(PI)) ),
    ptx_closure_sweep(Span/2, Program, [], Sweep),
    ( get_dict(own_loop, Sweep, excluded) -> true ; refuse(own_loop_included(Span/2)) ),
    get_dict(node, Sweep, Node), get_dict(next, Sweep, Next),
    counts(Lost/2, Program, OldPI), counts(Won/2, Program, NewPI),
    ptx_closure_search(OldPI, Program, Old), ptx_closure_search(NewPI, Program, New),
    search(OldPI, Program, s(AffectedPI, T, From, To, _)),
    search(NewPI, Program, s(AffectedPI1, AfterPI, From1, To1, _)),
    ( AffectedPI == AffectedPI1 -> true ; refuse(two_starts(AffectedPI, AffectedPI1)) ),
    pi_string(T, TS),
    ( get_dict(table, Sweep, TS) -> true ; refuse(two_tables(T, Span/2)) ),
    (   From-To == Next-Node, From1-To1 == Next-Node -> true ; refuse(mixed_directions(OldPI, NewPI)) ),
    ptx_closure_search(AffectedPI, Program, Affected),
    search(AffectedPI, Program, s(SeedPI, Over, Back, Down, _)),
    ( memberchk(Over, [T, AfterPI]) -> true ; refuse(two_tables(T, Over)) ),
    ( Back-Down == Node-Next -> true ; refuse(mixed_directions(AffectedPI, OldPI)) ),
    after_change(AfterPI, Program, T, GonePI, ComePI),
    seeds(SeedPI, Program, Next, GonePI, ComePI),
    forall(member(F, [T, GonePI, ComePI]), fact_table(F, Program)),
    Closure = C/2, get_dict(closure, Sweep, CS), term_string(Closure, CS), atom(C),
    PIs = [PI, Span/2, Closure, T, GonePI, ComePI, AfterPI, SeedPI, AffectedPI, OldPI, NewPI, Lost/2, Won/2],
    sort(PIs, Distinct), length(PIs, K), ( length(Distinct, K) -> true ; refuse(one_name_twice(PIs)) ),
    nothing_else_said(PIs, [Closure, AffectedPI, OldPI, NewPI], Program),
    maplist(pi_string, [PI, Span/2, GonePI, ComePI, AfterPI, SeedPI, Lost/2, Won/2],
            [PS, SpanS, GoneS, ComeS, AfterS, SeedS, LostS, WonS]).

%  lost(P, N) :- aggregate_all(count, ( old(P, D), \+ old(D, P) ), N).
counts(Name/2, Program, Closure/2) :-
    clauses(Name/2, Program, Cs),
    (   Cs = [(H :- B)], nonvar(B), B = aggregate_all(_, G, _), nonvar(G), G = (G1, _), callable(G1), functor(G1, Closure, 2),
        call_of(Name, [P, N], H1), call_of(Closure, [P, D], A), call_of(Closure, [D, P], A1),
        (H :- B) =@= (H1 :- aggregate_all(count, ( A, \+ A1 ), N))
    ->  true ; refuse(not_a_count_of_a_search(Name/2)) ).

%  after(C, P) :- broader(C, P), \+ gone(C, P).    after(C, P) :- come(C, P).
after_change(After/2, Program, T/2, Gone/2, Come/2) :-
    two_clauses(After/2, Program, C1, C2),
    (   C1 = (_ :- (_, \+ G)), callable(G), functor(G, Gone, 2), C2 = (_ :- K), callable(K), functor(K, Come, 2),
        call_of(After, [X, Y], H), call_of(T, [X, Y], A), call_of(Gone, [X, Y], B), call_of(Come, [X, Y], C),
        C1 =@= (H :- A, \+ B), C2 =@= (H :- C)
    ->  true ; refuse(not_the_links_after(After/2)) ).

%  seed(C) :- gone(C, _).    seed(C) :- come(C, _).
seeds(Seed/1, Program, Column, Gone/2, Come/2) :-
    two_clauses(Seed/1, Program, C1, C2),
    (   call_of(Seed, [X], H), link(Gone, X, _, Column, _, A), link(Come, X, _, Column, _, B),
        C1 =@= (H :- A), C2 =@= (H :- B)
    ->  true ; refuse(not_the_changed_links(Seed/1)) ).

% ---------------------------------------------------------------------------
% What runs where
% ---------------------------------------------------------------------------

%  The ways there are: way(Method, Role, Side, State). `planned` is in the design
%  and can't be run. ptx_search.WAYS has the same list, and a test holds them together.
way(rows, after, cpu, built).           way(rows, after, gpu, planned).
way(rows, seed, cpu, built).            way(rows, seed, gpu, planned).
way(search, affected, cpu, built).
way(search(K), R, cpu, built) :- relation(R), ( integer(K) -> K =< 1024 ; true ).
way(search(_), R, gpu, planned) :- relation(R).
way(sweep, R, cpu, built) :- relation(R).
way(sweep, R, gpu, built) :- relation(R).
way(count, R, cpu, built) :- change(R).
way(count, R, gpu, built) :- change(R).
way(add, predicate, cpu, built).        way(add, predicate, gpu, planned).
way(recount, predicate, cpu, built).
way(sweep, span, cpu, built).           way(sweep, span, gpu, built).
way(pick, pick, cpu, built).            way(pick, pick, gpu, built).

relation(old).  relation(new).
change(lost).   change(won).

%% ptx_update_plan(+PI, +PickPI, +Program, +Build, -Plan)
%  plan{build, abi, update, pick,
%       degree:  "children/2", or "",    what the pick counts of the links beside the closure
%       runs:    _{Role: run{predicate, side, methods: [[Name | Args], ...]}},
%       kept:    [table{...}],            what stays, whose it is and who has a copy
%       crosses: [cross{...}]}            what goes from one side to the other, and when
%  A role is a key of the update, or `pick`. The rest of a table or a crossing is
%  the contract that the code which runs it has to keep: see contract/2.
ptx_update_plan(PI, PickPI, Program, Build, plan{build:Build, abi:1, update:Update, pick:Pick, degree:Degree, runs:Runs,
                                                 kept:Kept, crosses:Crosses}) :-
    must_be(atom, Build),
    exclude(declares, Program, Rest),
    ptx_closure_update(PI, Rest, Update),
    ptx_closure_pick(PickPI, Rest, Pick),
    ( Pick.sweep == Update.sweep -> true ; refuse(two_counts(PickPI, PI)) ),
    findall(R-S, ( member(R, [after, seed, affected, old, new, lost, won, predicate, span]), get_dict(R, Update, V), name_of(V, S) ), Roles0),
    pi_string(PickPI, PickS),
    append(Roles0, [pick-PickS], Roles),
    declared(run(Build, _, _, _), Program, Lines),
    ( Lines == [] -> refuse(no_such_build(Build)) ; true ),
    findall(run(P, Side, Ms), ( member(run(_, Ps, Side, Ms), Lines), one_of(Ps, P) ), Said),
    forall(member(run(P, _, _), Said),
           ( pi_string(P, S), memberchk(_-S, Roles) -> true ; refuse(not_in_the_program(P)) )),
    maplist(placed(Said), Roles, Pairs),
    dict_pairs(Runs, runs, Pairs),
    forall(( member(C-Of, [lost-old, won-new]), runs(Runs, C, CS, CSide, _), runs(Runs, Of, _, Side, _) ),
           ( CSide == Side -> true ; refuse(counted_elsewhere(CS)) )),
    runs(Runs, old, OldS, OldSide, OldWays), runs(Runs, new, NewS, NewSide, NewWays),
    ( OldSide-OldWays == NewSide-NewWays -> true ; refuse(before_and_after_differ(OldS, NewS)) ),
    (   runs(Runs, pick, _, cpu, _), member(R1, [old, new, span]), runs(Runs, R1, S1, gpu, _)      % one engine has both, so far
    ->  refuse(sweeps_without_the_pick(S1)) ; true ),
    kept(Build, Program, Rest, PickPI, Update, Runs, Degree, Kept),
    crossings(Update, Runs, Kept, Crosses).

runs(Runs, Role, Name, Side, Methods) :- get_dict(Role, Runs, run{predicate:Name, side:Side, methods:Methods}).

name_of(V, S) :- ( is_dict(V) -> S = V.predicate ; S = V ).

declares(T) :- nonvar(T), ( T = run(_, _, _, _) ; T = kept(_, _, _, _) ), !.

declared(Pattern, Program, Lines) :-
    functor(Pattern, F, 4), arg(1, Pattern, Build),
    forall(( member(T, Program), nonvar(T), ( T = (H :- _) -> true ; H = T ), callable(H), functor(H, F, 4) ),
           ( ground(T), T = H -> true ; refuse(declaration(T)) )),
    findall(T, ( member(T, Program), nonvar(T), functor(T, F, 4), arg(1, T, Build) ), Lines).

one_of(Ps, P) :- ( is_list(Ps), Ps \== [] -> member(P, Ps) ; refuse(declaration(Ps)) ).

placed(Said, Role-Name, Role-run{predicate:Name, side:Side, methods:Methods}) :-
    findall(S-Ms, ( member(run(P, S, Ms), Said), pi_string(P, Name) ), Found),
    (   Found = [Side-Ms0] -> true
    ;   Found == [] -> refuse(no_place(Name))
    ;   refuse(places(Name, Found)) ),
    ( memberchk(Side, [cpu, gpu]) -> true ; refuse(side(Name, Side)) ),
    (   is_list(Ms0), Ms0 \== [], sort(Ms0, Sorted), same_length(Ms0, Sorted) -> true ; refuse(methods(Name, Ms0)) ),
    maplist(usable(Role, Name, Side), Ms0, Methods),
    in_order(Name, Ms0).

usable(Role, Name, Side, M, List) :-
    ( M = search(K) -> ( integer(K), K >= 1 -> true ; refuse(limit(Name, M)) ) ; true ),
    (   way(M, Role, Side, built) -> true
    ;   way(M, Role, Side, planned) -> refuse(only_planned(Name, M, Side))
    ;   refuse(no_way_to(Name, M, Side)) ),
    M =.. List.

%  A method that always fits leaves nothing for the ones behind it, and a smaller limit never fits after a larger.
in_order(Name, Ms) :-
    forall(( append(_, [M | Later], Ms), member(L, Later) ),
           (   ( M = search(K) -> \+ ( L = search(J), J =< K ) ; M == add ) -> true
           ;   refuse(never_reached(Name, L)) )),
    ( memberchk(recount, Ms), \+ memberchk(add, Ms) -> refuse(methods(Name, Ms)) ; true ).

%  kept/4 has to name the links, the counts, and what the pick counts of the links. So far the
%  processor owns them, and the side of the pick has them too.
kept(Build, Program, Rest, PickPI, Update, Runs, Degree, Tables) :-
    declared(kept(Build, _, _, _), Program, Lines),
    findall(k(S, Owner, Copies), ( member(kept(_, Ps, Owner, Copies), Lines), one_of(Ps, P), pi_string(P, S) ), Said),
    clauses(PickPI, Rest, [(_ :- aggregate_all(_, Goals, _))]),
    findall(S, ( in_list(Goals, G), callable(G), functor(G, N, 2), \+ memberchk(N, [<, =<, >, >=]), pi_string(N/2, S) ), Read0),
    sort([Update.links, Update.span | Read0], Read),
    subtract(Read, [Update.links, Update.span], Counts),
    ( Counts == [] -> Degree = "" ; Counts = [Degree] ),
    findall(S, member(k(S, _, _), Said), Names0), msort(Names0, Names),
    ( Names == Read -> true ; refuse(kept(Names, Read)) ),
    ( Runs.pick.side == gpu -> Want = [gpu] ; Want = [] ),
    maplist(table(Want), Said, Tables).

table(Want, k(S, Owner, Copies), T) :-
    ( Owner == cpu -> true ; refuse(only_planned(S, owner, Owner)) ),
    ( Copies == Want -> true ; refuse(copies(S, Copies, Want)) ),
    contract(table, More),
    T = More.put(_{table:S, owner:Owner, copies:Copies}).

%  What the code that runs a plan goes by. `version`: the number of the update that it belongs to.
%  `done`: how the sender knows that it has arrived. `fails`: what an error on the way means.
%  ptx_search.CONTRACTS has the same, and a plan that says anything else isn't run.
contract(table,   _{form:rows_or_words_u32, version:committed, fails:host_keeps_the_last}).
contract(copy,    _{form:rows_or_words_u32, version:committed, done:waited_for, fails:copy_unusable}).
contract(layout,  _{form:layout_u32,        version:staged,    done:waited_for, fails:copy_unusable}).
contract(counts,  _{form:words_u32,         version:staged,    done:waited_for, fails:copy_unusable}).
contract(answers, _{form:words_u32,         version:committed, done:waited_for, fails:copy_unusable}).

crossings(Update, Runs, Kept, Crosses) :-
    findall(C, ( crossing(Update, Runs, Kept, What, Kind, From, To, When), contract(Kind, More),
                 C = More.put(_{what:What, kind:Kind, from:From, to:To, when:When}) ), Crosses).

crossing(_, _, Kept, S, copy, Owner, To, [start, commit, rebuild]) :-
    member(K, Kept), get_dict(table, K, S), get_dict(owner, K, Owner), get_dict(copies, K, Copies), member(To, Copies).
crossing(_, Runs, _, S, layout, cpu, gpu, [update]) :- relation(R), runs(Runs, R, S, gpu, _).
crossing(_, Runs, _, S, counts, gpu, cpu, [update]) :- change(R), runs(Runs, R, S, gpu, _).
crossing(Update, Runs, _, S, layout, cpu, gpu, When) :- runs(Runs, span, _, gpu, _), whole(Runs, When), S = Update.sweep.closure.
crossing(_, Runs, _, S, counts, gpu, cpu, When) :- runs(Runs, span, S, gpu, _), whole(Runs, When).
crossing(_, Runs, _, S, answers, gpu, cpu, [answer]) :- runs(Runs, pick, S, gpu, _).

whole(Runs, When) :- runs(Runs, predicate, _, _, Ms), ( memberchk([recount], Ms) -> When = [start, recount] ; When = [start] ).

:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_closure_sweep.pl - count a tabled closure for every node at once: from
% the clauses to a sweep over the graph's levels.
%
% docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md. The program
%
%   :- table below/2.
%   below(P, D) :- broader(D, P).                      % base: seed D's bit
%   below(P, D) :- broader(C, P), below(C, D).         % step: push C's row
%   :- mode(span(+, -)).
%   span(P, N) :- aggregate_all(count, ( below(P, D), \+ below(D, P) ), N).
%
% becomes the dict that wam_circuit_py/ptx_sweep.py prints as PTX and runs:
%
%   sweep{predicate, closure, table,      as "Name/Arity"
%         node, next,                     the table's columns (1-based): a link
%                                         goes from node to next
%         own_loop,                       "excluded" or "included"
%         seed:  [Op, ...],               one link of the base clause
%         visit: [Op, ...]}               one finished row, children first
%
% Ops, on a row's slice of bits V (u64 words) and a count N (u32):
%
%   [or_bit]           state[row]  |= the link's bit                (atomic)
%   [ld, v]            v := state[row]
%   [skip_if_zero, v]  nothing below this row in these columns
%   [popc, n, v]       n := number of bits in v
%   [add_count, n]     count[row] += n                              (atomic)
%   [clear]            state[row] := 0, ready for the next columns
%   [push_or, v]       state[p] |= v for every node p with a link here (atomic)
%
% A program of any other shape is refused with
% error(ptx_sweep_refused(Reason), _); see refuse/1's callers.
%
% ptx_closure_pick/3 takes one more step (the design's section 8): a predicate
% that goes over the links of a node and keeps the one with the smallest count,
%
%   :- mode(closest(+, -)).
%   closest(X, P) :-
%       aggregate_all(min(N, P1),
%                     ( broader(X, P1), children(P1, W), W >= 2, W =< 32, span(P1, N) ),
%                     min(_, P)).
%
% becomes
%
%   pick{predicate, table,
%        asker, offered,                 the table's columns with X and P1
%        degree,                         the column that children/2 counts, or 0
%        visit: [Op, ...],               one link, in the order of the facts
%        sweep}                          of span/2, as above
%
% Ops, on u32 registers:
%
%   [ld_count, r, degree]      r := how many facts name P1 in column `degree`
%   [ld_count, r, closure]     r := the sweep's count of P1
%   [skip_unless, Cmp, r, K]   next link unless r Cmp K; Cmp is lt, le, gt or ge
%   [keep_min, r]              P1 is the answer so far if r is strictly smaller
%
% ptx_sweep_oracle/5 runs the program itself in SWI-Prolog, for the tests.

:- module(ptx_closure_sweep, [
    ptx_closure_sweep/4,       % +Name/Arity, +Program, +Options, -Sweep
    ptx_closure_pick/3,        % +Name/Arity, +Program, -Pick
    ptx_sweep_oracle/5,        % +Name/Arity, +Program, +Facts, +N, -Answers
    % for ptx_closure_search.pl, which refuses a program in the same way
    clauses/3,                 % +Name/Arity, +Program, -Clauses
    fact_table/2,              % +Name/Arity, +Program
    in_list/2,                 % +(A, B, ...), -Member
    mentions/2                 % +Term, +Name
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(library(gensym)).
:- use_module(library(yall)).

refuse(Reason) :- throw(error(ptx_sweep_refused(Reason), _)).

%% ptx_closure_sweep(+PI, +Program, +Options, -Sweep)
%  Program is a list of clauses and directives, as read. Options:
%  count(exact), the default; the sketches of the design's section 6 are
%  refused by name.
ptx_closure_sweep(PI, Program, Options, Sweep) :-
    must_be(list, Program),
    count_option(Options),
    counted(PI, Program, First, Closure, OwnLoop),
    closure(Closure, Program, Table, From, To),
    nothing_else_said(PI, Closure, Table, Program),
    (   First == node -> Node = From, Next = To ; Node = To, Next = From ),
    maplist(pi_string, [PI, Closure, Table], [PS, CS, TS]),
    Sweep = sweep{predicate:PS, closure:CS, table:TS, node:Node, next:Next,
                  own_loop:OwnLoop, seed:Seed, visit:Visit},
    % the base clause; the merge is OR because the answers are a set (:- table)
    Seed = [[or_bit]],
    % count, then the recursive clause
    append([[[ld, v], [skip_if_zero, v]],
            [[popc, n, v], [add_count, n]],
            [[clear]],
            [[push_or, v]]], Visit).

pi_string(PI, S) :- format(string(S), "~w", [PI]).

count_option(Options) :-
    forall(member(O, Options),
           (   O = count(How)
           ->  ( How == exact -> true ; refuse(count_not_built(How)) )
           ;   domain_error(ptx_sweep_option, O)
           )).

% ---------------------------------------------------------------------------
% The counting predicate
% ---------------------------------------------------------------------------

%  First: node if the closure's first argument is the node asked about, next
%  if its second is.
counted(PI, Program, First, Closure, OwnLoop) :-
    (   PI = Name/2, atom(Name) -> true ; refuse(not_a_count(PI)) ),
    mode_is_in_out(Name, Program),
    clauses(PI, Program, Cs),
    (   Cs = [(Head :- Body)] -> true ; refuse(one_clause(PI)) ),
    Head =.. [_, P, N],
    (   var(P), var(N), P \== N -> true ; refuse(head_arguments(PI)) ),
    (   nonvar(Body), Body = aggregate_all(What, Goal, Result) -> true
    ;   refuse(not_an_aggregate(PI)) ),
    (   What == count -> true ; refuse(aggregate(What)) ),
    (   Result == N -> true ; refuse(result_not_the_output(PI)) ),
    (   var(Goal) -> refuse(meta_call(PI))
    ;   Goal = (Below, Rest)
    ->  (   nonvar(Rest), Rest = (\+ Back) -> OwnLoop = excluded
        ;   refuse(goal_beside_the_closure(Rest)) )
    ;   Below = Goal, OwnLoop = included
    ),
    (   callable(Below), Below =.. [C, A, B] -> Closure = C/2
    ;   refuse(not_a_closure(Below)) ),
    (   A == P, free(B, [P, N]) -> First = node, D = B
    ;   B == P, free(A, [P, N]) -> First = next, D = A
    ;   refuse(closure_arguments(Below))
    ),
    (   OwnLoop == included -> true
    ;   ( First == node -> Want =.. [C, D, P] ; Want =.. [C, P, D] ),
        (   Back == Want -> true ; refuse(goal_beside_the_closure(\+ Back)) )
    ).

mode_is_in_out(Name, Program) :-
    findall(M, ( member((:- mode(M)), Program), callable(M), functor(M, Name, 2) ), Ms),
    (   Ms = [M], M =.. [_, +, -] -> true
    ;   refuse(needs_mode_in_out(Name/2)) ).

free(V, Others) :- var(V), \+ ( member(O, Others), O == V ).

% ---------------------------------------------------------------------------
% The closure
% ---------------------------------------------------------------------------

%  From and To: the table's columns that hold the closure's first and second
%  argument in the base clause.
closure(PI, Program, Table, From, To) :-
    clauses(PI, Program, Cs),
    ( Cs == [] -> refuse(undefined(PI)) ; true ),
    (   tabled(PI, Program) -> true ; refuse(not_tabled(PI)) ),
    partition(calls(PI), Cs, Steps, Bases),
    (   Bases = [Base] -> true ; refuse(one_base_clause(PI)) ),
    (   Steps = [Step] -> true ; refuse(one_recursive_clause(PI)) ),
    base_clause(PI, Base, Table, From, To),
    fact_table(Table, Program),
    step_clause(PI, Step, Table, From, To).

calls(PI, (_ :- Body)) :- goal_in(Body, G), callable(G), functor(G, F, A), PI == F/A, !.

goal_in(V, V) :- var(V), !.
goal_in((A, B), G) :- !, ( goal_in(A, G) ; goal_in(B, G) ).
goal_in((A ; B), G) :- !, ( goal_in(A, G) ; goal_in(B, G) ).
goal_in((A -> B), G) :- !, ( goal_in(A, G) ; goal_in(B, G) ).
goal_in(\+ A, G) :- !, goal_in(A, G).
goal_in(G, G).

base_clause(PI, (Head :- Body), Table, From, To) :-
    head_vars(PI, Head, X, Y),
    link(Body, Body, X, Y, Table, From, To).

%  The step on either side of the recursive call, the goals in either order:
%  with the closure tabled, the order changes no answer.
step_clause(PI, (Head :- Body), Table, From, To) :-
    head_vars(PI, Head, X, Z),
    PI = Name/_,
    (   nonvar(Body), Body = (G1, G2), callable(G1), callable(G2) -> true
    ;   refuse(recursive_clause(PI)) ),
    (   functor(G1, Name, 2), functor(G2, Name, 2) -> refuse(nonlinear_recursion(PI))
    ;   functor(G2, Name, 2) -> Edge = G1, Call = G2
    ;   functor(G1, Name, 2) -> Edge = G2, Call = G1
    ;   refuse(recursive_clause(PI))
    ),
    Call =.. [_, A, B],
    (   B == Z, free(A, [X, Z]) -> link(Edge, Body, X, A, T1, F1, To1)      % link, then closure
    ;   A == X, free(B, [X, Z]) -> link(Edge, Body, B, Z, T1, F1, To1)      % closure, then link
    ;   refuse(recursive_call(Call))
    ),
    (   T1 == Table -> true ; refuse(two_tables(Table, T1)) ),
    (   F1 == From, To1 == To -> true ; refuse(mixed_directions(PI)) ).

head_vars(PI, Head, X, Y) :-
    Head =.. [_, X, Y],
    (   var(X), var(Y), X \== Y -> true ; refuse(head_arguments(PI)) ).

%  One goal over the fact table that holds X and Y once each; its other
%  arguments are variables that occur nowhere else (written _).
link(Goal, Body, X, Y, Name/Arity, From, To) :-
    (   callable(Goal), Goal \= (_, _), Goal \= (_ ; _), Goal \= (\+ _),
        functor(Goal, Name, Arity), Arity >= 2 -> true
    ;   refuse(not_a_link(Goal)) ),
    Goal =.. [_ | Args],
    findall(I, ( nth1(I, Args, A), A == X ), Xs),
    findall(I, ( nth1(I, Args, A), A == Y ), Ys),
    (   Xs = [From], Ys = [To] -> true ; refuse(not_a_link(Goal)) ),
    forall(( nth1(I, Args, A), I =\= From, I =\= To ),
           (   var(A), occurrences(A, Body, 1) -> true ; refuse(link_condition(Goal)) )).

occurrences(V, T, N) :- term_leaves(T, Ls), include(==(V), Ls, Same), length(Same, N).

term_leaves(T, [T]) :- ( var(T) ; atomic(T) ), !.
term_leaves(T, Ls) :- T =.. [_ | As], maplist(term_leaves, As, Lss), append(Lss, Ls).

% ---------------------------------------------------------------------------
% Picking by a count
% ---------------------------------------------------------------------------

%% ptx_closure_pick(+PI, +Program, -Pick)
%  The goals are taken in the order written, never moved.
ptx_closure_pick(PI, Program, pick{predicate:PS, table:TS, asker:From, offered:To,
                                   degree:Degree, visit:Visit, sweep:Sweep}) :-
    must_be(list, Program),
    (   PI = Name/2, atom(Name) -> true ; refuse(not_a_pick(PI)) ),
    mode_is_in_out(Name, Program),
    clauses(PI, Program, Cs),
    (   Cs = [Clause] -> true ; refuse(one_clause(PI)) ),
    Clause = (Head :- Body),
    Head =.. [_, X, P],
    (   var(X), var(P), X \== P -> true ; refuse(head_arguments(PI)) ),
    (   nonvar(Body), Body = aggregate_all(What, Goals, Result) -> true
    ;   refuse(not_an_aggregate(PI)) ),
    (   nonvar(What), What = min(N, P1) -> true ; refuse(aggregate(What)) ),
    (   nonvar(Result), Result = min(Least, P2), P2 == P, var(Least), occurrences(Least, Clause, 1),
        occurrences(P, Clause, 2) -> true
    ;   refuse(result_not_the_output(PI)) ),
    goal_list(Goals, [Link | Rest]),
    (   free(P1, [X, P]), occurrences(X, Clause, 2) -> true ; refuse(link_condition(Link)) ),
    link(Link, Body, X, P1, Table, From, To),
    fact_table(Table, Program),
    nothing_else_said(PI, '$none'/2, Table, Program),
    visit(Rest, P1, [X, P, P1], Table, Program, [], Regs, Visit0),
    (   member(reg(V, R, _), Regs), V == N -> append(Visit0, [[keep_min, R]], Visit)
    ;   refuse(key_not_a_count(PI)) ),
    (   member(reg(_, _, closure(Sweep)), Regs) -> true ; refuse(no_closure_counted(PI)) ),
    (   member(reg(_, _, degree(Degree)), Regs) -> true ; Degree = 0 ),
    format(string(TS), "~w", [Table]),
    pi_string(PI, PS).

goal_list(G, _) :- var(G), !, refuse(not_a_link(G)).
goal_list((A, B), Gs) :- !, goal_list(A, As), goal_list(B, Bs), append(As, Bs, Gs).
goal_list(G, [G]).

%  Regs: reg(Variable, Register, What), for the counts read so far.
visit([], _, _, _, _, Regs, Regs, []).
visit([G | Gs], P1, Taken, Table, Program, Regs0, Regs, [Op | Ops]) :-
    (   comparison(G, Cmp, A, K)
    ->  (   member(reg(V, R, _), Regs0), V == A -> true ; refuse(not_a_count_yet(G)) ),
        (   integer(K), K >= 0, K < 2 ** 32 -> true ; refuse(not_a_u32(K)) ),
        Op = [skip_unless, Cmp, R, K], Regs1 = Regs0, Taken1 = Taken
    ;   callable(G), G =.. [Name, A, V], A == P1, free(V, Taken)
    ->  counted_by(Name/2, Table, Program, What),
        What =.. [Kind, _],
        (   member(reg(_, _, Same), Regs0), functor(Same, Kind, _) -> refuse(two_counts(Kind)) ; true ),
        length(Regs0, I),
        atom_concat(r, I, R),
        Op = [ld_count, R, Kind], Regs1 = [reg(V, R, What) | Regs0], Taken1 = [V | Taken]
    ;   refuse(not_a_count(G))
    ),
    visit(Gs, P1, Taken1, Table, Program, Regs1, Regs, Ops).

comparison(G, Cmp, A, K) :-
    nonvar(G), G =.. [Op, A, K],
    memberchk(Op-Cmp, [(<)-lt, (=<)-le, (>)-gt, (>=)-ge]).

%  The facts that name P in one column, or a closure of the same table. A node
%  with no row in the sweep has nothing below it only if loops are left out.
counted_by(PI, Table, Program, What) :-
    clauses(PI, Program, Cs),
    (   Cs = [(Head :- Body)], nonvar(Body), Body = aggregate_all(count, Goal, N0),
        callable(Goal), functor(Goal, Name, Arity), Name/Arity == Table
    ->  PI = Count/2,
        mode_is_in_out(Count, Program),
        nothing_else_said(PI, '$none'/2, Table, Program),
        Head =.. [_, P, N],
        (   var(P), var(N), P \== N, N0 == N -> true ; refuse(head_arguments(PI)) ),
        Goal =.. [_ | Args],
        findall(I, ( nth1(I, Args, A), A == P ), Is),
        (   Is = [Column], forall(( nth1(I, Args, A), I =\= Column ), ( var(A), occurrences(A, Body, 1) )) -> true
        ;   refuse(link_condition(Goal)) ),
        What = degree(Column)
    ;   ptx_closure_sweep(PI, Program, [], Sweep),
        format(string(TS), "~w", [Table]),
        (   get_dict(table, Sweep, TS) -> true ; refuse(two_tables(Table, PI)) ),
        (   get_dict(own_loop, Sweep, excluded) -> true ; refuse(own_loop_included(PI)) ),
        What = closure(Sweep)
    ).

% ---------------------------------------------------------------------------
% The program's parts
% ---------------------------------------------------------------------------

clauses(Name/Arity, Program, Cs) :-
    findall(C, ( member(T, Program), as_clause(T, C), C = (H :- _),
                 callable(H), functor(H, Name, Arity) ), Cs).

as_clause(T, _) :- var(T), !, fail.
as_clause((:- _), _) :- !, fail.
as_clause((H :- B), (H :- B)) :- !.
as_clause(H, (H :- true)).

%  Plainly tabled, and nothing else said of it. A mode, as in below(_, min),
%  keeps some of the answers only, and a dynamic closure can change.
tabled(Name/Arity, Program) :-
    findall(T, ( member((:- table(Ts)), Program), in_list(Ts, T), mentions(T, Name) ), Tabled),
    Tabled = [T1], T1 == Name/Arity,
    (   member((:- dynamic(Ds)), Program), in_list(Ds, D), D == Name/Arity
    ->  refuse(dynamic(Name/Arity)) ; true ).

%  Name is an atom in T, or the name of a compound in it.
mentions(T, Name) :- nonvar(T), functor(T, F, _), F == Name, !.
mentions(T, Name) :- compound(T), arg(_, T, A), mentions(A, Name), !.

%  A directive or a rewriting rule could change what the three predicates mean
%  to SWI-Prolog, a tabled table of facts for one, so only known ones pass.
nothing_else_said(Count/2, Closure/2, Table/Arity, Program) :-
    forall(( member((:- D), Program), member(Name, [Count, Closure, Table]), mentions(D, Name) ),
           (   harmless(D, Count, Closure/2, Table/Arity) -> true
           ;   refuse(directive(D)) )),
    (   member(T, Program), as_clause(T, (H :- _)), callable(H), functor(H, F, _),
        memberchk(F, [term_expansion, goal_expansion])
    ->  refuse(rewriting_rule(F)) ; true ).

harmless(V, _, _, _) :- var(V), !, fail.
harmless(mode(M), Count, _, _) :- callable(M), functor(M, Count, 2).
harmless(table(PI), _, Closure, _) :- PI == Closure.
harmless(table(PIs), Count, Closure, Table) :-            % several at once, the other two not among them
    in_list(PIs, C), C == Closure,
    Table = T/_, \+ ( in_list(PIs, O), O \== Closure, member(N, [Count, T]), mentions(O, N) ).
harmless(dynamic(PIs), Count, Closure/_, _) :-
    \+ ( in_list(PIs, O), member(N, [Count, Closure]), mentions(O, N) ).
harmless(discontiguous(_), _, _, _).
harmless(ptx_table(PI, _), _, _, Table) :- PI == Table.
harmless(ptx_id_domain(_), _, _, _).

in_list(V, _) :- var(V), !, fail.
in_list((A, B), T) :- !, ( in_list(A, T) ; in_list(B, T) ).
in_list(T, T).

%  Declared with dynamic/1 or ptx_table/2, or given by ground facts; no rules.
fact_table(PI, Program) :-
    clauses(PI, Program, Cs),
    (   member((_ :- B), Cs), B \== true -> refuse(not_a_fact_table(PI)) ; true ),
    (   member((H :- true), Cs), \+ ground(H) -> refuse(fact_not_ground(H)) ; true ),
    (   Cs \== [] -> true
    ;   member((:- D), Program), nonvar(D),
        ( D = dynamic(Ds), in_list(Ds, T), T == PI ; D = ptx_table(T, _), T == PI ) -> true
    ;   refuse(undefined(PI)) ).

% ---------------------------------------------------------------------------
% The program itself
% ---------------------------------------------------------------------------

%% ptx_sweep_oracle(+PI, +Program, +Facts, +N, -Answers)
%  The answers of PI for the nodes 1..N, from the clauses run by SWI-Prolog;
%  null for a node that has none.
ptx_sweep_oracle(Name/2, Program, Facts, N, Answers) :-
    gensym(ptx_sweep_oracle_, M),
    partition(is_directive, Program, Ds, Cs),
    findall(D, ( member(D, Ds), D = (:- G), nonvar(G), ( G = table(_) ; G = dynamic(_) ) ), Keep),
    append([Keep, Cs, Facts], Terms0),
    msort_by_name(Terms0, Terms),
    setup_call_cleanup(
        tmp_file_stream(text, File, Out),
        ( forall(member(T, Terms), ( \+ \+ ( numbervars(T, 0, _, [singletons(true)]),
              write_term(Out, T, [quoted(true), numbervars(true), ignore_ops(false)]) ),
              write(Out, ' .\n') )), close(Out) ),
        true),
    load_files(M:File, [silent(true)]),
    delete_file(File),
    numlist(1, N, Is),
    findall(C, ( member(I, Is), G =.. [Name, I, C], ( M:G -> true ; C = null ) ), Answers).

is_directive((:- _)).

%  Directives first, then each predicate's clauses together, in their order.
msort_by_name(Ts, Sorted) :-
    maplist([T, K-T]>>( T = (:- _) -> K = 0
                      ; ( T = (H :- _) -> true ; H = T ), functor(H, F, A), K = F/A ), Ts, KTs),
    keysort(KTs, S), pairs_values(S, Sorted).

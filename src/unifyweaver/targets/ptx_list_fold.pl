:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_list_fold.pl - lists of flat terms and the fold over them, as the
% classifier (ptx_body_shape.pl) and the row lowering (ptx_row_lower.pl)
% both read them (docs/proposals/PTX_PREDICATE_BODIES.md §10.9).
%
% A list element is an integer or a flat term such as Y-D: a functor of
% fixed name and arity whose arguments, its fields, are variables or
% integers. Its shape is `scalar` or Functor/Arity. A row has no wire for a
% term, only for each field, so everything that takes an element apart is
% settled here, before a circuit is built.
%
%   foldl(Step, List, A0, A)
%
% calls Step with an element, the accumulator so far and the next one. When
% the element or the accumulator is a flat term, the step's clauses are
% rewritten to take the fields as arguments of their own:
%
%   closer(Y-D, _-D0, Y-D) :- D < D0.          foldl(closer, L, Y0-D0, Y-D)
%
% becomes a clause of an arity-6 predicate, named after the step and the
% shapes:
%
%   'closer/3 on (-)/2 into (-)/2'(Y, D, _, D0, Y, D) :- D < D0.
%
% ptx_fold_program/3 adds those clauses to the program. The new name is
% reserved: a program that uses it already, as it may quoted, has its fold
% refused, so a call can't reach the author's clauses by accident ([dot] on
% #4623). So the program given is the author's, never one already rewritten.
% The oracle
% (ptx_row_oracle.pl) doesn't use this file: it calls the author's clauses.

:- module(ptx_list_fold, [
    ptx_fold_program/3,        % +Program, -Program with the rewritten steps, -Taken
    ptx_term_shape/3,          % +Term, -Shape, -Fields
    ptx_written_list/2,        % +Term, -Written
    ptx_item_fields/3,         % +Pattern, +ListShape, -Fields
    ptx_list_shapes/2,         % +Shapes, -Shape
    ptx_max_fields/1,          % -N
    ptx_member_search/1,       % +Goal
    ptx_fold_step/6            % +Step, +ElemShape, +AccShape, -PI, -Goal, -Args
]).

:- use_module(library(lists)).
:- use_module(library(apply)).

% The most fields an element or an accumulator may have. Each is a wire per
% answer, and a column block of a list output.
ptx_max_fields(8).

%% ptx_term_shape(+Term, -Shape, -Fields)
%  scalar and [Term] for a variable or an atomic term; F/N and the
%  arguments for a compound term. Fails for a compound term with an
%  argument that is compound, or with none or too many arguments.
ptx_term_shape(T, Shape, Fields) :-
    (   compound(T)
    ->  compound_name_arguments(T, F, Fields),
        length(Fields, N),
        ptx_max_fields(Max),
        N >= 1, N =< Max,
        \+ ( member(X, Fields), compound(X) ),
        Shape = F/N
    ;   Shape = scalar, Fields = [T]
    ).

%% ptx_written_list(+Term, -Written)
%  Term is a list written in the program (note §10.14), as [1, 2] or [X-1]:
%  Written is items(Shape, Items) with the fields of each item, or no(Why).
%  Its items have one shape. An empty list has the shape `empty`, which goes
%  with any other. Fails when Term is no list at all.
ptx_written_list(T, W) :-
    nonvar(T),
    (   T == [] -> W = items(empty, [])
    ;   T = [_|_],
        (   \+ is_list(T) -> W = no(list_tail_open)
        ;   member(X, T), \+ item(X, _, _) -> W = no(list_item(X))
        ;   maplist(item, T, Shapes, Items),
            (   ptx_list_shapes(Shapes, Shape) -> W = items(Shape, Items)
            ;   W = no(list_items_differ(Shapes))
            )
        )
    ).

item(X, Shape, Fields) :-
    \+ ( nonvar(X), X = [_|_] ),
    ptx_term_shape(X, Shape, Fields),
    \+ ( member(F, Fields), nonvar(F), \+ integer(F) ).

%% ptx_list_shapes(+Shapes, -Shape)
%  The one shape of lists that may each be the one a goal reads: that of
%  those that aren't empty. Fails when they have several.
ptx_list_shapes(Shapes, Shape) :-
    exclude(==(empty), Shapes, Ss),
    (   Ss == [] -> Shape = empty ; sort(Ss, [Shape]) ).

%% ptx_item_fields(+Pattern, +ListShape, -Fields)
%  The fields of Pattern when an item of the list may be an instance of it.
%  An empty list has no item, so any flat pattern will do.
ptx_item_fields(T, Shape, Fields) :-
    ptx_term_shape(T, S, Fields),
    ( Shape == empty -> true ; S = Shape ).

%% ptx_member_search(+Goal)
%  Goal tries a list's items: member/2 is one of the goals that Goal's own
%  proofs go through. Under once/1, \+ or as an if-then-else's condition such
%  a goal is a search for its first proof (note §10.10). A member/2 inside
%  another of those, or in the goal of an aggregate, is that one's.
ptx_member_search(G) :- var(G), !, fail.
ptx_member_search((A, B)) :- !, ( ptx_member_search(A) -> true ; ptx_member_search(B) ).
ptx_member_search((A ; B)) :- !, ( ptx_member_search(A) -> true ; ptx_member_search(B) ).
ptx_member_search((_ -> T)) :- !, ptx_member_search(T).
ptx_member_search(member(_, _)).

%% ptx_fold_step(+Step, +ElemShape, +AccShape, -PI, -Goal, -Args)
%  The goal one element's step runs, with fresh variables for its three
%  arguments: Args = args(ElemFields, AccFields, NextFields). PI is the
%  predicate it calls: the step itself when both shapes are scalar, else
%  its rewritten form. Fails when Step is not an atom or a compound term.
ptx_fold_step(Step, ES, AS, PI, Goal, args(Es, As, Ns)) :-
    callable(Step), Step \= _:_,
    Step =.. [Name|Extra],
    length(Extra, K),
    Arity0 is K + 3,
    shape_fields(ES, Es), shape_fields(AS, As), shape_fields(AS, Ns),
    append([Extra, Es, As, Ns], Args),
    length(Args, Arity),
    (   ES == scalar, AS == scalar
    ->  Name1 = Name
    ;   step_name(Name/Arity0, ES, AS, Name1)
    ),
    PI = Name1/Arity,
    Goal =.. [Name1|Args].

shape_fields(scalar, [_]).
shape_fields(_/N, Fs) :- length(Fs, N).

step_name(PI, ES, AS, Name) :-
    maplist(shape_text, [ES, AS], [ET, AT]),
    format(atom(Name), '~q on ~w into ~w', [PI, ET, AT]).

shape_text(scalar, integers).
shape_text(F/N, T) :- format(atom(T), '~q', [F/N]).

%% ptx_fold_program(+Program0, -Program, -Taken)
%  Program0 and, for every foldl/4 in it over a list of flat terms or into a
%  flat accumulator, the step's clauses for those shapes. Taken holds the
%  names of rewritten steps that Program0 itself uses, anywhere and at any
%  arity: a fold that needs one is to be refused. A program with its own
%  foldl/4 is left as it is.
ptx_fold_program(P0, P, Taken) :-
    (   defines(P0, foldl/4)
    ->  P = P0, Taken = []
    ;   findall(S, ( member(C, P0), C \= (:- _), sub_term(FA, C), built_shape(FA, S) ), Shapes0),
        sort(Shapes0, Shapes),
        findall(U, ( member(C, P0), clause_use(Shapes, C, U) ), Us0),
        sort(Us0, Us),
        add_steps(Us, Shapes, P0, [], Names, [], Added),
        include(names_in(P0), Names, Taken),
        (   Added == [] -> P = P0 ; append(P0, Added, P) )
    ).

names_in(P0, Name) :-
    member(C, P0), sub_term(T, C), nonvar(T),
    ( T == Name ; compound(T), compound_name_arity(T, Name, _) ), !.

defines(P, N/A) :-
    functor(H, N, A),
    (   member(C, P), C \= (:- _), ( C = H ; C = (H :- _) )
    ;   member((:- ptx_table(N/A, _)), P)
    ;   member((:- ptx_named(N/A)), P)
    ;   member((:- dynamic(Ds)), P), sub_term(X, Ds), X == N/A
    ), !.

add_steps([], _, _, Names, Names, Added, Added).
add_steps([use(Name/A, ES, AS)|Us], Shapes, P0, Names0, Names, Added0, Added) :-
    step_name(Name/A, ES, AS, New),
    (   memberchk(New, Names0)
    ->  add_steps(Us, Shapes, P0, Names0, Names, Added0, Added)
    ;   functor(H, Name, A),
        findall(C, ( member(C1, P0), clause_head(C1, H1), subsumes_term(H, H1),
                     step_clause(C1, New, A, ES, AS, C) ), Cs),
        append(Added0, Cs, Added1),
        % A step may fold too, over lists of its own.
        findall(U, ( member(C, Cs), clause_use(Shapes, C, U) ), Us1),
        append(Us, Us1, Us2),
        add_steps(Us2, Shapes, P0, [New|Names0], Names, Added1, Added)
    ).

clause_head(C, H) :-
    C \= (:- _),
    ( C = (H0 :- _) -> H = H0 ; H = C ),
    callable(H).

% built_shape(+T, -Shape): T is a findall/3, or a list written in the program
% that isn't empty, whose items have Shape.
built_shape(FA, S) :- nonvar(FA), FA = findall(T, _, _), !, ptx_term_shape(T, S, _).
built_shape(L, S) :- ptx_written_list(L, items(S, _)), S \== empty.

% clause_use(+Shapes, +Clause, -Use): a foldl/4 in the clause whose step has
% to be rewritten. Its list's shape is its own when it is written there, or
% that of the template of the findall/3 in the same clause that builds it. A
% list that comes from L = [...] or a helper, or that the clause's own predicate
% is given (§10.12), can have any shape that the program writes or builds
% (Shapes): only the call says which, and that may differ from
% one call to the next. So there is a rewriting for each of them, and the call
% picks one by its name. One that no call picks is never looked at, whether or
% not the step could take its shape ([dot]).
clause_use(Shapes, C, use(Name/A, ES, AS)) :-
    C = (_ :- B),
    sub_term(G, B), nonvar(G), G = foldl(S, L, A0, _),
    callable(S), S \= _:_,
    ptx_term_shape(A0, AS, _),
    (   nonvar(L)
    ->  built_shape(L, ES)
    ;   findall(ES1, ( sub_term(FA, B), nonvar(FA), FA = findall(_, _, L1), L1 == L,
                       built_shape(FA, ES1) ), ESs), ESs \== []
    ->  member(ES, ESs)
    ;   member(ES, Shapes)
    ),
    \+ ( ES == scalar, AS == scalar ),
    S =.. [Name|Extra], length(Extra, K), A is K + 3.

% step_clause: one clause of the step with its last three arguments spread
% into fields. A variable there stands for the whole term, so it becomes one
% in the body too, and a unification of two such terms becomes one of each
% field. An argument of another shape can't match any element: the clause is
% kept as a goal that the classifier refuses, not dropped ([dot]: an
% unsupported shape is a refusal). So is one where a variable stands both for
% a pair and for a field, an integer or an argument of the closure: looked at
% after all three are spread, since the last can bind the first's.
step_clause(C0, New, A, ES, AS, C) :-
    copy_term(C0, C1),
    ( C1 = (H :- B) -> true ; H = C1, B = true ),
    H =.. [_|Args],
    K is A - 3,
    length(Extra, K),
    append(Extra, [E, A0, A1], Args),
    foldl(spread, [E-ES, A0-AS, A1-AS], Fs, []-[], _-Bad),
    append([Extra|Fs], NewArgs0),
    (   ( Bad = [T|_] ; member(T, NewArgs0), compound(T) )
    ->  same_length(NewArgs0, NewArgs),
        B2 = '$fold_step_shape'(T)
    ;   NewArgs = NewArgs0,
        split_unify(B, B1),
        ( B1 == true -> B2 = (true, true) ; B2 = B1 )     % a rule, never a fact table
    ),
    H2 =.. [New|NewArgs],
    C = (H2 :- B2).

spread(T-Shape, Fields, X-Bad0, X-Bad) :-
    shape_fields(Shape, Fresh),
    (   Shape == scalar
    ->  Fields = [T], Bad = Bad0
    ;   Shape = F/N,
        compound_name_arguments(Term, F, Fresh),
        (   T = Term, \+ ( member(V, Fresh), compound(V) )
        ->  Fields = Fresh, Bad = Bad0
        ;   length(Fields, N), Bad = [T|Bad0]
        )
    ).

split_unify(G, G) :- var(G), !.
split_unify((A, B), (A1, B1)) :- !, split_unify(A, A1), split_unify(B, B1).
split_unify((A ; B), (A1 ; B1)) :- !, split_unify(A, A1), split_unify(B, B1).
split_unify((A -> B), (A1 -> B1)) :- !, split_unify(A, A1), split_unify(B, B1).
split_unify(\+ A, \+ A1) :- !, split_unify(A, A1).
split_unify(once(A), once(A1)) :- !, split_unify(A, A1).
split_unify(X = Y, G) :-
    compound(X), compound(Y),
    ptx_term_shape(X, S, Xs), ptx_term_shape(Y, S, Ys), !,
    maplist(eq_goal, Xs, Ys, Eqs),
    list_conj(Eqs, G).
split_unify(G, G).

eq_goal(X, Y, X = Y).

list_conj([G], G) :- !.
list_conj([G|Gs], (G, C)) :- list_conj(Gs, C).

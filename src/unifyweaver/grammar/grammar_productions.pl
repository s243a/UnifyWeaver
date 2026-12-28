:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% From DCG rules to a finite set of productions (step G3 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
% A DCG rule passes terms: a tree going up, and features such as singular or
% plural that two parts must share. A chart on a GPU has one number per cell,
% so a rule has to be split into cases first:
%
%   sentence(passive(V, A, P)) --> np(P, Number), function(be_past(Number)), ...
%
% becomes one production where the noun phrase is singular and the word is
% "was", and one where it is plural and the word is "were". The compiler
% finds those cases by running the rules over word classes in place of words:
%
%   - a *key* is what the rest of the grammar can see of a phrase. For np/2
%     it is the number, because the passive looks at it. The tree is not in
%     the key, because no rule looks inside it.
%   - a *production* is prod(NT, Clause, Key, ChildKeys).
%
% Words, positions and dictionary forms stay unknown here. A rule that
% compares or inspects one of them is refused, so the result holds for any
% word table with the same word classes.
%
% Two parses can also give one tree: "the sheep" is singular or plural, and
% the tree doesn't say which. key_values/4 answers which *sets* of keys one
% tree can have, which is what counting trees (and not derivations) needs.

:- module(grammar_productions, [
    load_productions/3,         % load_productions(+Module, +Shapes, +Root)
    clear_productions/0,
    prod/4,                     % prod(?NT, ?Clause, ?Key, ?ChildKeys)
    clause_rule/4,              % clause_rule(?NT, ?Clause, ?Head, ?Items)
    child_refs/4,               % child_refs(+Mode, +NT, +Clause, -Refs)
    child_offsets/4,            % child_offsets(+NT, +Clause, -Offsets, -Width)
    part_width/2,               % part_width(+Part, -Width)
    nested_part/2,              % nested_part(+NT, +Part)
    has_nested_parts/0,
    parts/2,                    % parts(+Items, -Parts)
    keys_of/2,                  % keys_of(+Ref, -Keys)
    key_values/4,               % key_values(+Mode, +Ref, +Universe, -Sets)
    cases/5,                    % cases(+Mode, +NT, +Clauses, +Wanted, -Cases)
    shown_parts_agree/3,        % shown_parts_agree(+NT, ?Goal, ?Head)
    word_group/3,               % word_group(+How, +Class, -Group)
    simple_ref/2,               % simple_ref(+Ref, +Universe)
    call_test/1,                % call_test(?Test)
    refuse/1
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(ordsets)).
:- use_module(library(pairs)).

:- thread_local
    rules_module/1,
    clause_rule/4,      % (NT, Clause, Head, Items)
    shape/2,            % (ClassTerm, OpenVariables)
    demand/3,           % (NT, ArgNumber, Mask)
    answer/2,           % (NT, Key)
    prod/4,
    shown/3,            % (NT, ArgNumber, yes|no): does the root's tree show it?
    values_memo/3,
    width_memo/2,
    offsets_memo/4,
    ring_memo/2,        % (NT, NTs that hold it and that it holds)
    assumed/2.          % (NT, Universe): simple_ref/2 is at work on it

refuse(What) :-
    throw(error(domain_error(chart_grammar, What), _)).

clear_productions :-
    maplist(retractall, [rules_module(_), clause_rule(_, _, _, _), shape(_, _), demand(_, _, _),
                         answer(_, _), prod(_, _, _, _), shown(_, _, _),
                         values_memo(_, _, _), width_memo(_, _), offsets_memo(_, _, _, _),
                         assumed(_, _), ring_memo(_, _)]).

%% load_productions(+Module, +Shapes, +Root) is det.
%  Module:grammar_rule/1 gives the (Head --> Body) terms, and tests such as
%  agrees/3 are called there. Shapes are shape(Class, Open): a word
%  class whose Open variables hold a dictionary form. Root is Name/Arity of
%  the rule whose first argument is the tree to report.
load_productions(Module, Shapes, Root) :-
    clear_productions,
    assertz(rules_module(Module)),
    findall(Rule, Module:grammar_rule(Rule), Rules),
    forall(member(shape(C, Open), Shapes), assertz(shape(C, Open))),
    word_rule(Rules, Rest),
    findall(N/A, ( member((H --> _), Rest), functor(H, N, A) ), NTs0),
    sort(NTs0, NTs),
    foldl(load_rule(NTs), Rest, [], _),
    find_demands,
    find_answers,
    find_productions,
    find_shown(Root),
    check_trees_tell_apart(Root).

% The one rule that reads a word. Everything else goes through it.
word_rule(Rules, Rest) :-
    (   select((word(I, W, C) --> Body), Rules, Rest),
        Body = ([token(I1, W1, Cs)], {member(C1, Cs1)}),
        term_variables([I, W, C, Cs], [_, _, _, _]),
        [I1, W1, C1, Cs1] == [I, W, C, Cs]
    ->  true
    ;   refuse(word_rule)
    ).

load_rule(NTs, (Head --> Body), Seen, [NT | Seen]) :-
    ( Head = (_, _) -> refuse(pushback(Head)) ; true ),
    functor(Head, N, A),
    NT = N/A,
    aggregate_count(NT, Seen, Before),
    C is Before + 1,
    phrase(items(Body, NTs), Items),
    assertz(clause_rule(NT, C, Head, Items)).

aggregate_count(X, Xs, N) :- include(==(X), Xs, Same), length(Same, N).

items(Body, _) --> { var(Body) }, !, { refuse(variable_body) }.
items((A, B), NTs) --> !, items(A, NTs), items(B, NTs).
items([], _) --> !, [].
items({Test}, _) --> !,
    { known_test(Test), \+ own_test(Test) -> true ; refuse(test(Test)) },
    [test(Test)].
items(word(I, W, C), _) --> !, [leaf(I, W, C)].
items(Goal, NTs) -->
    { callable(Goal), functor(Goal, N, A), memberchk(N/A, NTs) }, !,
    [child(N/A, Goal)].
items(Goal, _) --> { refuse(body(Goal)) }.

% Pure tests with a finite set of answers. agrees/3 is the one written next to
% the rules; it never looks at a word or its place.
known_test(Test) :-
    nonvar(Test),
    memberchk(Test, [agrees(_, _, _), member(_, _), memberchk(_, _)]).

% The rules' module has a test of that name of its own, which could do anything.
own_test(Test) :-
    rules_module(Module),
    predicate_property(Module:Test, defined),
    predicate_property(Module:Test, implementation_module(From)),
    \+ memberchk(From, [bounded_grammar_rules, lists, system]).

call_test(agrees(D, N, C)) :- bounded_grammar_rules:agrees(D, N, C).
call_test(member(X, Xs)) :- member(X, Xs).
call_test(memberchk(X, Xs)) :- memberchk(X, Xs).

% ---------------------------------------------------------------------------
% What each argument has to say. A mask is
%   skip                nobody looks at it
%   full                all of it can matter
%   tops([F/N-Masks])   only the functor, and then its arguments' masks
% ---------------------------------------------------------------------------

find_demands :-
    forall(( clause_rule(N/A, 1, _, _), between(1, A, K) ),
           assertz(demand(N/A, K, skip))),
    grow_demands.

grow_demands :-
    findall(d(Y, K, Mask),
            ( clause_rule(X, _, Head, Items),
              nth1(At, Items, child(Y, Goal)),
              argument(K, Goal, Arg),
              arg_mask(Arg, X, Head, Items, At-K, Mask) ),
            Found),
    foldl(join_demand, Found, no, Changed),
    ( Changed == yes -> grow_demands ; true ).

join_demand(d(Y, K, Mask), Changed0, Changed) :-
    demand(Y, K, Old),
    join(Old, Mask, New),
    (   New == Old -> Changed = Changed0
    ;   retract(demand(Y, K, Old)), assertz(demand(Y, K, New)), Changed = yes
    ).

arg_mask(Arg, X, Head, Items, Site, Mask) :-
    (   var(Arg) -> var_mask(Arg, X, Head, Items, Site, Mask)
    ;   functor(Arg, F, N),
        Arg =.. [_ | Args],
        arg_masks(Args, X, Head, Items, Site, Masks),
        Mask = tops([F/N-Masks])
    ).

arg_masks([], _, _, _, _, []).
arg_masks([A | As], X, Head, Items, Site, [M | Ms]) :-
    arg_mask(A, X, Head, Items, Site, M),
    arg_masks(As, X, Head, Items, Site, Ms).

% arg/3 that also takes a goal without arguments.
argument(K, Goal, Arg) :- compound(Goal), arg(K, Goal, Arg).

var_mask(V, X, Head, Items, At-K, Mask) :-
    (   used_elsewhere(V, Items, At-K) -> Mask = full
    ;   findall(M, ( argument(HK, Head, HArg), demand(X, HK, HM), mask_at(HArg, V, HM, M) ), Ms),
        foldl(join, Ms, skip, Mask)
    ).

% V is shared with a test, a word, or another phrase that sets it.
used_elsewhere(V, Items, At-K) :-
    nth1(At, Items, child(Y, Goal)),
    \+ free_arg(Y, K),
    (   nth1(Other, Items, Item), Other =\= At,
        (   Item = child(Z, G2), argument(K2, G2, T2), \+ free_arg(Z, K2), holds(T2, V)
        ;   Item = test(T), holds(T, V)
        ;   Item = leaf(I, W, C), holds(f(I, W, C), V)
        )
    ;   arg(K2, Goal, T2), K2 =\= K, holds(T2, V)
    ), !.

holds(T, V) :- term_variables(T, Vs), member(X, Vs), X == V, !.

% An argument that every clause passes through without looking at it.
free_arg(Y, K) :-
    forall(clause_rule(Y, _, Head, Items),
           ( argument(K, Head, V), var(V), \+ holds(Items, V),
             forall(( arg(K2, Head, T), K2 =\= K, holds(T, V) ), demand(Y, K2, skip)) )).

mask_at(T, V, Mask, M) :-
    (   T == V -> M = Mask
    ;   compound(T),
        (   Mask == skip -> holds(T, V), M = skip
        ;   Mask == full -> holds(T, V), M = full
        ;   Mask = tops(Tops), functor(T, F, N),
            memberchk(F/N-Masks, Tops),
            nth1(I, Masks, Sub), arg(I, T, A), mask_at(A, V, Sub, M)
        )
    ).

join(A, B, C) :-
    (   A == skip -> C = B
    ;   B == skip -> C = A
    ;   ( A == full ; B == full ) -> C = full
    ;   A = tops(As), B = tops(Bs), foldl(join_top, As, Bs, Cs0), sort(Cs0, Cs), C = tops(Cs)
    ).

join_top(F-Ms, Tops0, Tops) :-
    (   select(F-Ns, Tops0, Rest) -> maplist(join, Ms, Ns, Ks), Tops = [F-Ks | Rest]
    ;   Tops = [F-Ms | Tops0]
    ).

% ---------------------------------------------------------------------------
% Running the rules over word classes
% ---------------------------------------------------------------------------

% The part of a term that its mask lets through, as a ground key.
key_part(_, skip, *) :- !.
key_part(T, full, v(Key)) :- !,
    copy_term(T, Key),
    term_variables(Key, Vs),
    maplist(=('$open'), Vs).
key_part(T, tops(Tops), k(F, N, Parts)) :-
    ( var(T) -> refuse(unknown_shape) ; true ),
    functor(T, F, N),
    T =.. [_ | Args],
    (   memberchk(F/N-Masks, Tops) -> maplist(key_part, Args, Masks, Parts)
    ;   maplist([_, *]>>true, Args, Parts)
    ).

% Put a key back into a rule. Unknown parts come back as new variables.
use_part(*, _) --> [].
use_part(v(Key), T) --> { reopen(Key, T0, Open), T = T0 }, Open.
use_part(k(F, N, Parts), T) --> { functor(T, F, N), T =.. [_ | Args] }, use_parts(Parts, Args).

use_parts([], []) --> [].
use_parts([P | Ps], [T | Ts]) --> use_part(P, T), use_parts(Ps, Ts).

reopen(Key, T, Open) :- phrase(reopen(Key, T), Open).
reopen(Key, T) --> { Key == '$open' }, !, [T].
reopen(Key, T) --> { compound(Key) }, !,
    { Key =.. [F | Ks] }, reopen_all(Ks, Ts), { T =.. [F | Ts] }.
reopen(Key, Key) --> [].
reopen_all([], []) --> [].
reopen_all([K | Ks], [T | Ts]) --> reopen(K, T), reopen_all(Ks, Ts).

rule_case(X, C, Key, ChildKeys) :-
    clause_rule(X, C, Head, Items),
    phrase(run_items(Items, ChildKeys), Open),
    (   term_variables(Open, Vs), same_length(Vs, Open), maplist(var, Open) -> true
    ;   refuse(looks_inside_a_word(X, C))
    ),
    Head =.. [_ | Args],
    findall(M, ( nth1(K, Args, _), demand(X, K, M) ), Masks),
    maplist(key_part, Args, Masks, Key).

run_items([], []) --> [].
run_items([child(Y, Goal) | Items], [Key | Keys]) -->
    { answer(Y, Key), Goal =.. [_ | Args] },
    use_parts(Key, Args),
    run_items(Items, Keys).
run_items([leaf(I, W, C) | Items], [Shape | Keys]) -->
    { shape(C, Lemmas), copy_term(C, Shape), term_variables(Shape, Vs), maplist(=('$open'), Vs) },
    [I, W], Lemmas,
    run_items(Items, Keys).
run_items([test(T) | Items], Keys) -->
    { call_test(T) },
    run_items(Items, Keys).

find_answers :-
    findall(X-Key, ( rule_case(X, _, Key, _), \+ answer(X, Key) ), New0),
    sort(New0, New),
    (   New == [] -> true
    ;   forall(member(X-Key, New), assertz(answer(X, Key))),
        find_answers
    ).

find_productions :-
    findall(prod(X, C, Key, Ks), rule_case(X, C, Key, Ks), Ps0),
    msort(Ps0, Ps),
    sort(Ps, Distinct),
    (   same_length(Ps, Distinct) -> true
    ;   refuse(test_succeeds_twice)
    ),
    maplist(assertz, Ps).

% ---------------------------------------------------------------------------
% What the root's tree shows
% ---------------------------------------------------------------------------

find_shown(Root) :-
    ( clause_rule(Root, _, _, _) -> true ; refuse(no_rule(Root)) ),
    Root = _/A,
    forall(between(1, A, K), ( K =:= 1 -> set_shown(Root, K, yes) ; set_shown(Root, K, no) )).

set_shown(X, K, YesNo) :-
    (   shown(X, K, Old)
    ->  ( Old == YesNo -> true ; refuse(shown_and_hidden(X, K)) )
    ;   assertz(shown(X, K, YesNo)),
        X = _/A,
        ( aggregate_all(count, shown(X, _, _), A) -> show_children(X) ; true )
    ).

show_children(X) :-
    forall(( clause_rule(X, _, Head, Items), member(child(Y, Goal), Items) ),
           ( shown_vars(X, Head, Vs),
             forall(argument(K, Goal, T),
                    ( free_arg(Y, K) -> set_shown(Y, K, no)
                    ; var(T), holds(Vs, T) -> set_shown(Y, K, yes)
                    ; set_shown(Y, K, no) )) )).

shown_vars(X, Head, Vs) :-
    findall(K, shown(X, K, yes), Ks),
    pick_args(Ks, Head, Ts),
    term_variables(Ts, Vs).

pick_args([], _, []).
pick_args([K | Ks], Goal, [T | Ts]) :-
    arg(K, Goal, T),
    pick_args(Ks, Goal, Ts).

shows_tree(X) :- shown(X, _, yes), !.

% shows_tree/1 for every rule name in turn.
each_shown(X) :-
    findall(Y, shown(Y, _, yes), Ys0),
    sort(Ys0, Ys),
    member(X, Ys).

%% shown_parts_agree(+NT, ?Goal, ?Head) is semidet.
%  Pass the tree between a goal and a rule for it, and leave the features out.
shown_parts_agree(X, Goal, Head) :-
    findall(K, ( shown(X, K, yes) ; shown(X, K, no), free_arg(X, K) ), Ks),
    pick_args(Ks, Goal, Args),
    pick_args(Ks, Head, Args).

% ---------------------------------------------------------------------------
% Phrases inside phrases of their own kind
%
% All nested phrases use the same places, so a place no longer says how deep a
% word is. The words of a tree with their places, read from left to right, must
% still tell which tree it is: np(pair(A, B)) --> np(A), np(B) would give "a b
% c" the same places for both bracketings. So such a rule is accepted only if a
% reader who sees one place at a time always knows which clause comes next and
% where each part ends. That is the LL(1) condition on the grammar whose words
% are the places. A grammar that meets it is never ambiguous. It is a stricter
% test than needed, and it refuses some rules that would do no harm.
%
% The reader works on instances, NT-From: a rule name and where its places
% start. Parts that hold no nested phrase have a finite set of layouts, which
% check_places_tell_apart/1 compares. Here such a part is one piece:
%   plain(Firsts, Places, End)   Firsts are the places it can start at. End is
%                  `clear` if no layout is the beginning of another, as with a
%                  noun phrase, which ends at its noun. Otherwise it is `open`
%   open(Instance) a part that can hold a nested phrase
% ---------------------------------------------------------------------------

check_nesting(Root) :-
    findall(Ring, ( clause_rule(X, _, _, _), ring(X, Ring) ), Rings0),
    sort(Rings0, Rings),
    (   Rings = [] -> true
    ;   ( Rings = [Ring] -> true ; refuse(recursive_tree(Rings)) ),
        findall(Y, ( clause_rule(Z, _, _, Items), \+ memberchk(Z, Ring),
                     member(child(Y, _), Items), memberchk(Y, Ring) ), Ys),
        sort(Ys, Entries),
        ( Entries = [_] -> true ; refuse(recursive_tree(entered_as(Entries))) ),
        part_width(child(Root, _), Nested),
        findall(I-C-Pieces, reached(Root, Nested, I, C, Pieces), Cs0),
        sort(Cs0, Cs),
        grow_places(Cs, [], Known),
        forall(member(I-C-Pieces, Cs), parts_end_clearly(I, C, Pieces, Known)),
        forall(( member(I-C1-P1, Cs), I \== Root-0, member(I-C2-P2, Cs), C1 < C2 ),
               clauses_start_apart(I, C1-P1, C2-P2, Known))
    ).

% Every clause of every instance, as pieces.
reached(Root, Nested, I, C, Pieces) :-
    all_instances([Root-0], Nested, [], Is),
    member(I, Is),
    clause_pieces(I, Nested, C, Pieces).

all_instances([], _, Is, Is).
all_instances([I | Todo], Nested, Seen, Is) :-
    (   memberchk(I, Seen) -> all_instances(Todo, Nested, Seen, Is)
    ;   findall(J, ( clause_pieces(I, Nested, _, Ps), member(open(J), Ps) ), Js),
        append(Js, Todo, Todo1),
        all_instances(Todo1, Nested, [I | Seen], Is)
    ).

clause_pieces(X-From, Nested, C, Pieces) :-
    clause_rule(X, C, _, Items),
    parts(Items, Parts),
    child_offsets(X, C, Offsets, _),
    findall(Piece, ( nth1(N, Parts, Part), nth1(N, Offsets, Offset), Offset \== hidden,
                     piece(Part, Offset, From, Nested, Piece) ), Pieces).

piece(child(Y, _), nested, _, Nested, open(Y-Nested)) :- !.
piece(leaf(_, _, _), Offset, From, _, plain([P], [P], clear)) :- !, P is From + Offset.
piece(child(Y, _), Offset, From, _, Piece) :-
    P is From + Offset,
    (   holds_nested(Y) -> Piece = open(Y-P)
    ;   findall(Ps, ( clause_rule(Y, C, _, _), word_layout(Y, C, L),
                      findall(Q, ( member(P0-_, L), Q is P + P0 ), Ps) ), Ls0),
        sort(Ls0, Ls),
        findall(F, member([F | _], Ls), Fs0), sort(Fs0, Fs),
        append(Ls, All0), sort(All0, All),
        ( member(L1, Ls), member(L2, Ls), L1 \== L2, append(L1, _, L2) -> End = open ; End = clear ),
        ( Ls = [[]] -> Piece = plain([], [], open) ; Piece = plain(Fs, All, End) )
    ).

holds_nested(Y) :-
    ( ring(Y, _) ; reaches(Y, Z), ring(Z, _) ), !.

% Known is an ordered set of
%   first(I, P)    a tree of the instance can start at place P
%   none(I)        it can show no word at all
%   next(I, P)     place P can come right after it
grow_places(Cs, Known0, Known) :-
    findall(Fact, ( member(I-_-Pieces, Cs), place_fact(I, Pieces, Known0, Fact) ), Facts),
    sort(Facts, New),
    ord_union(Known0, New, Known1),
    ( Known1 == Known0 -> Known = Known0 ; grow_places(Cs, Known1, Known) ).

place_fact(I, Pieces, Known, Fact) :-
    (   first_of(Pieces, Known, P), Fact = first(I, P)
    ;   may_be_empty(Pieces, Known), Fact = none(I)
    ;   append(_, [open(J) | After], Pieces), comes_next(After, I, Known, P), Fact = next(J, P)
    ).

first_of([Piece | Pieces], Known, P) :-
    (   places_of(Piece, Known, P)
    ;   may_be_empty([Piece], Known), first_of(Pieces, Known, P)
    ).

places_of(plain(Firsts, _, _), _, X) :- member(X, Firsts).
places_of(open(I), Known, X) :- member(first(I, X), Known).

may_be_empty(Pieces, Known) :-
    forall(member(Piece, Pieces),
           ( Piece = plain(_, _, open) ; Piece = open(I), memberchk(none(I), Known) )).

% What can follow in the clause, or after the instance I when the clause ends.
comes_next(After, I, Known, P) :-
    (   first_of(After, Known, P)
    ;   may_be_empty(After, Known), member(next(I, P), Known)
    ).

% A part without an end of its own ends where a place that isn't its own comes.
parts_end_clearly(I, C, Pieces, Known) :-
    (   append(_, [plain(_, Places, open) | After], Pieces), comes_next(After, I, Known, X), memberchk(X, Places)
    ->  I = NT-_, refuse(recursive_tree(part_has_no_clear_end(NT, C)))
    ;   true
    ).

clauses_start_apart(I, C1-P1, C2-P2, Known) :-
    (   comes_next(P1, I, Known, X), comes_next(P2, I, Known, X)
    ->  I = NT-_, refuse(recursive_tree(clauses_start_alike(NT, C1, C2)))
    ;   may_be_empty(P1, Known), may_be_empty(P2, Known)
    ->  I = NT-_, refuse(recursive_tree(clauses_start_alike(NT, C1, C2)))
    ;   true
    ).

% A tree must fix the clause that built it, and which words each part covers.
check_trees_tell_apart(Root) :-
    forall(( each_shown(X), clause_rule(X, C1, H1, _), clause_rule(X, C2, H2, _), C1 < C2 ),
           ( copy_term(H1, A), copy_term(H2, B),
             (   shown(X, K, yes), arg(K, A, T1), arg(K, B, T2), \+ T1 = T2 -> true
             ;   refuse(two_clauses_one_tree(X, C1, C2))
             ) )),
    forall(( each_shown(X), clause_rule(X, C, _, Items), nth1(_, Items, child(Y, _)),
             \+ shows_tree(Y) ),
           ( one_word(Y) -> true ; refuse(hidden_phrase(X, C, Y)) )),
    check_places_tell_apart(Root),
    check_nesting(Root).

% The kernel gives the tree as a place for each word it shows, with the word's
% class, and only the root's clause by name. So of two clauses for the same
% part, no two of their layouts may be alike: `determiner(none) --> []` beside
% `determiner(nothing) --> []` would give one answer for two trees. Parts have
% places of their own, so it is enough to look at each rule name by itself.
check_places_tell_apart(Root) :-
    forall(( each_shown(X), X \== Root,
             clause_rule(X, C1, _, _), clause_rule(X, C2, _, _), C1 < C2,
             layout(X, C1, L1), layout(X, C2, L2) ),
           ( L1 = L2 -> refuse(two_clauses_one_layout(X, C1, C2)) ; true )).

%% layout(+NT, +Clause, -Layout) is nondet.
%  Place-Class for the words that one tree of the clause shows, by place.
layout(X, C, Layout) :-
    word_layout(X, C, Layout0),
    keysort(Layout0, Layout).

% The same in the order of the words.
word_layout(X, C, Layout) :-
    clause_rule(X, C, _, Items),
    parts(Items, Parts),
    child_refs(tree, X, C, _),                  % refuses a word without its place
    child_offsets(X, C, Offsets, _),
    part_layouts(Parts, Offsets, Layout).

part_layouts([], [], []).
part_layouts([_ | Parts], [hidden | Offsets], Layout) :- !,
    part_layouts(Parts, Offsets, Layout).
part_layouts([_ | Parts], [nested | Offsets], Layout) :- !,
    part_layouts(Parts, Offsets, Layout).
part_layouts([Part | Parts], [Offset | Offsets], Layout) :-
    (   Part = leaf(_, _, Class0) -> copy_term(Class0, Class), Mine = [0-Class]
    ;   Part = child(Y, _), clause_rule(Y, C, _, _), word_layout(Y, C, Mine)
    ),
    findall(P-K, ( member(P0-K, Mine), P is P0 + Offset ), Shifted),
    append(Shifted, Rest, Layout),
    part_layouts(Parts, Offsets, Rest).

one_word(Y) :-
    forall(clause_rule(Y, _, _, Items),
           ( parts(Items, [Item]),
             ( Item = leaf(_, _, _) -> true ; Item = child(Z, _), Z \== Y, one_word(Z) ) )).

parts([], []).
parts([Item | Items], Parts) :-
    ( Item = test(_) -> Parts = Rest ; Parts = [Item | Rest] ),
    parts(Items, Rest).

%% child_refs(+Mode, +NT, +Clause, -Refs) is det.
%  One ref per part of the body: nt(Y), or word(How) for a word. How says
%  which rows of the word table count as one: `rows` (each its own),
%  `hidden` (all of them together) or `shown(F, Flags)` (rows that agree in
%  the arguments flagged y).
child_refs(Mode, X, C, Refs) :-
    clause_rule(X, C, Head, Items),
    parts(Items, Parts),
    ( Mode == tree -> shown_vars(X, Head, Vs) ; Vs = [] ),
    child_refs_(Parts, Mode, Vs, Refs).

child_refs_([], _, _, []).
child_refs_([P | Ps], Mode, Vs, [R | Rs]) :-
    child_ref(Mode, Vs, P, R),
    child_refs_(Ps, Mode, Vs, Rs).

child_ref(_, _, child(Y, _), nt(Y)).
child_ref(Mode, Vs, leaf(I, _, C), word(How)) :-
    (   Mode == rows -> How = rows
    ;   \+ holds(Vs, I)
    ->  term_variables(C, Cs),
        ( member(V, Cs), holds(Vs, V) -> refuse(word_without_position(C)) ; How = hidden )
    ;   nonvar(C) -> C =.. [F | Args], shown_flags(Args, Vs, Flags),
        How = shown(F, Flags)
    ;   refuse(open_word)
    ).

shown_flags([], _, []).
shown_flags([A | As], Vs, [Flag | Flags]) :-
    ( var(A), holds(Vs, A) -> Flag = y ; Flag = n ),
    shown_flags(As, Vs, Flags).

%% nested_part(+NT, +Part) is semidet.
%  The part is a phrase of a kind that the rule itself stands in, such as the
%  noun phrase in a relative clause. Of the kinds that hold each other in
%  turn, the one that is entered from outside counts: a noun phrase holds a
%  clause, and only the noun phrase in that clause is nested.
nested_part(X, child(Y, _)) :-
    ring(Y, Ring), memberchk(X, Ring),
    once(( clause_rule(Z, _, _, Items), \+ memberchk(Z, Ring), member(child(Y, _), Items) )).

% The kinds of phrase that Y holds and that hold Y, Y among them. It fails if
% there are none.
ring(Y, Ring) :-
    (   ring_memo(Y, Ring0) -> true
    ;   ( shows_tree(Y) -> findall(Z, ( reaches(Y, Z), reaches(Z, Y) ), Zs), sort(Zs, Ring0) ; Ring0 = [] ),
        assertz(ring_memo(Y, Ring0))
    ),
    Ring0 \== [], Ring = Ring0.

reaches(X, Y) :-
    grow_reach([X], [], Found), member(Y, Found).

grow_reach([], Found, Found).
grow_reach([X | Xs], Found0, Found) :-
    findall(Y, ( clause_rule(X, _, _, Items), member(child(Y, _), Items), \+ memberchk(Y, Found0) ), Ys0),
    sort(Ys0, Ys),
    append(Found0, Ys, Found1),
    append(Xs, Ys, Todo),
    grow_reach(Todo, Found1, Found).

has_nested_parts :-
    clause_rule(X, _, _, Items), member(Item, Items), nested_part(X, Item), !.

%% child_offsets(+NT, +Clause, -Offsets, -Width) is det.
%  A number for every place in the tree where a word can go. Offsets has one
%  entry per part of the body: `hidden`, or where the part's numbers start.
%  Places are numbered in the order in which the tree lists them.
%
%  A phrase inside a phrase of its own kind is `nested`. A tree with those has
%  no end of places, so all nested phrases use the same numbers, and the order
%  of the words says which phrase is which. For that, each clause of such a
%  rule has numbers of its own: the first word of the phrase then names the
%  clause, and with it all that follows.
child_offsets(X, C, Offsets, Width) :-
    (   offsets_memo(X, C, Offsets0, Width0) -> true
    ;   find_child_offsets(X, C, Offsets0, Width0),
        assertz(offsets_memo(X, C, Offsets0, Width0))
    ),
    Offsets = Offsets0,
    Width = Width0.

find_child_offsets(X, C, Offsets, Width) :-
    clause_rule(X, C, Head, Items),
    parts(Items, Parts),
    shown_vars(X, Head, Vs),
    findall(At-N, ( nth1(N, Parts, Part), tree_place(Part, Vs, At) ), Places0),
    keysort(Places0, Places),
    pairs_values(Places, Order),
    findall(W, ( member(N, Order), nth1(N, Parts, P),
                 ( nested_part(X, P) -> W = 0 ; part_width(P, W) ) ), Widths),
    (   C > 1, ring(X, _)
    ->  Before is C - 1, child_offsets(X, Before, _, From)
    ;   From = 0
    ),
    starts(Order, Widths, From, Width, Starts),
    findall(O, ( nth1(N, Parts, P),
                 (   \+ memberchk(N-_, Starts) -> O = hidden
                 ;   nested_part(X, P) -> O = nested
                 ;   memberchk(N-O, Starts) ) ), Offsets).

starts([], [], Width, Width, []).
starts([N | Ns], [W | Ws], From, Width, [N-From | Starts]) :-
    Next is From + W,
    starts(Ns, Ws, Next, Width, Starts).

tree_place(Part, Vs, At) :-
    (   Part = leaf(I, _, _) -> Vars = [I]
    ;   Part = child(Y, Goal), findall(K, shown(Y, K, yes), Ks), Ks \== [],
        pick_args(Ks, Goal, Vars)
    ),
    nth1(At, Vs, V), holds(Vars, V), !.

part_width(leaf(_, _, _), 1).
part_width(child(Y, _), W) :-
    (   width_memo(Y, W0) -> ( W0 == busy -> refuse(recursive_tree(Y)) ; W = W0 )
    ;   assertz(width_memo(Y, busy)),
        findall(W1, ( clause_rule(Y, C, _, _), child_offsets(Y, C, _, W1) ), Ws),
        max_list(Ws, W),
        retract(width_memo(Y, busy)),
        assertz(width_memo(Y, W))
    ).

% ---------------------------------------------------------------------------
% Sets of keys
% ---------------------------------------------------------------------------

keys_of(nt(X), Keys) :- findall(K, answer(X, K), Ks), sort(Ks, Keys).
keys_of(word(_), Keys) :-
    findall(S, ( shape(S, _), term_variables(S, Vs), maplist(=('$open'), Vs) ), Ks),
    sort(Ks, Keys).

%% key_values(+Mode, +Ref, +Universe, -Sets) is det.
%  Sets are the sets of keys, out of Universe, that one tree can have (Mode
%  tree), or one derivation (Mode rows: always one key).
key_values(rows, _, U, Sets) :- !,
    findall([K], member(K, U), Sets).
key_values(tree, word(How), U, Sets) :- !,
    findall(G-K, ( member(K, U), word_group(How, K, G) ), GKs0),
    keysort(GKs0, GKs),
    group_pairs_by_key(GKs, Groups),
    findall(S, ( member(_-Ks, Groups),
                 ( length(Ks, N), N > 4 -> refuse(too_many_hidden_classes(Ks)) ; true ),
                 sort(Ks, K1), nonempty_subset(K1, S) ), Sets0),
    sort(Sets0, Sets).
key_values(tree, nt(X), U, Sets) :-
    (   values_memo(X, U, Sets0) -> ( Sets0 = busy(Sets1) -> Sets = Sets1 ; Sets = Sets0 )
    ;   grow_key_values(X, U, [], Sets),
        assertz(values_memo(X, U, Sets))
    ).

% For a phrase that can hold another of its kind: what is known so far stands
% in for the inner one, until nothing new comes out.
grow_key_values(X, U, Known, Sets) :-
    ( ring(X, Ring) -> true ; Ring = [X] ),
    forall(( member(Y, Ring), values_memo(Y, V, Old), Old \= busy(_) ), retract(values_memo(Y, V, Old))),
    setup_call_cleanup(
        assertz(values_memo(X, U, busy(Known))),
        findall(R, ( clause_rule(X, C, _, _), clause_value(tree, X, C, U, R, _) ), Rs),
        retract(values_memo(X, U, busy(Known)))),
    sort(Rs, Found),
    (   ( Found == Known ; Ring = [X], \+ ring(X, _) ) -> Sets = Found
    ;   grow_key_values(X, U, Found, Sets)
    ).

nonempty_subset(Set, Sub) :- sub(Set, Sub), Sub \== [].
sub([], []).
sub([X | Xs], [X | Ys]) :- sub(Xs, Ys).
sub([_ | Xs], Ys) :- sub(Xs, Ys).

%% word_group(+How, +Class, -Group): Class may be a shape or a full class.
word_group(rows, K, K).
word_group(hidden, _, all).
word_group(shown(F, Flags), K, Group) :-
    K =.. [F | Args],
    findall(A, ( nth1(N, Flags, y), nth1(N, Args, A) ), Group).

% clause_value(+Mode, +NT, +Clause, +Universe, -Set, -ChildSets): one choice of
% key set per child, and the set of keys the clause then gives.
clause_value(Mode, X, C, U, R, Sets) :-
    child_universes(X, C, U, Us),
    child_refs(Mode, X, C, Refs),
    maplist(key_values(Mode), Refs, Us, Choices),
    pick_each(Choices, Sets),
    findall(K, ( prod(X, C, K, Ks), memberchk(K, U), maplist(memberchk, Ks, Sets) ), Rs),
    sort(Rs, R),
    R \== [].

pick_each([], []).
pick_each([Vs | Rest], [V | Picked]) :- member(V, Vs), pick_each(Rest, Picked).

child_universes(X, C, U, Us) :-
    findall(Ks, ( prod(X, C, K, Ks), memberchk(K, U) ), Rows),
    Rows = [First | _],
    findall(Column, ( nth1(N, First, _),
                      findall(V, ( member(Row, Rows), nth1(N, Row, V) ), Vs), sort(Vs, Column) ), Us).

%% simple_ref(+Ref, +Universe) is semidet.
%  No tree under Ref has two derivations, so trees and derivations count
%  the same and can share a cell.
simple_ref(word(How), U) :-
    (   How == rows -> true
    ;   How == hidden -> U = [K], ground_class(K)
    ;   findall(G, ( member(K, U), word_group(How, K, G) ), Gs),
        sort(Gs, Ds), same_length(Gs, Ds)
    ).
simple_ref(nt(X), U) :-
    shows_tree(X),
    key_values(tree, nt(X), U, Sets),
    maplist([[_]]>>true, Sets),
    simple_children(X, U).
simple_ref(nt(X), U) :-
    \+ shows_tree(X),
    U = [_],
    simple_children(X, U).

simple_children(X, U) :-
    assumed(X, U), !.
simple_children(X, U) :-
    setup_call_cleanup(assertz(assumed(X, U)), simple_children_(X, U), retract(assumed(X, U))).

simple_children_(X, U) :-
    forall(( clause_rule(X, C, _, _), child_universes(X, C, U, Us) ),
           ( child_refs(tree, X, C, Refs), maplist(simple_ref, Refs, Us) )).

ground_class(K) :- \+ ( sub_term('$open', K) ).
sub_term(X, T) :- X == T, !.
sub_term(X, T) :- compound(T), arg(_, T, A), sub_term(X, A), !.

%% cases(+Mode, +NT, +Clauses, +Wanted, -Cases) is det.
%  Wanted is want(Universe, Family): the phrase's key set must be in Family.
%  Cases is a list of case(Clause, Children), one child(Ref, Universe, Family)
%  per part of the body. No phrase fits two cases, so counts may be added.
cases(Mode, X, Clauses, want(U, Family), Cases) :-
    findall(case(C, Children),
            ( member(C, Clauses),
              child_refs(Mode, X, C, Refs),
              findall(Box, ( clause_value(Mode, X, C, U, R, Sets), memberchk(R, Family),
                             findall([S], member(S, Sets), Box) ), Boxes0),
              Boxes0 \== [],
              child_universes(X, C, U, Us),
              merge_boxes(Boxes0, Boxes),
              member(Box, Boxes),
              maplist(as_child, Refs, Us, Box, Children) ),
            Cases).

as_child(Ref, Universe, Family, child(Ref, Universe, Family)).

% Join boxes that differ in one part only: first in the last part, then in the
% one before it, and again until nothing changes. The order decides how much is
% shared. Here "some" and "no determiner" end up together, because they allow
% the same nouns.
merge_boxes(Boxes0, Merged) :-
    sort(Boxes0, Boxes),
    Boxes = [Box | _],
    findall(N, nth1(N, Box, _), Up),
    reverse(Up, Down),
    foldl(merge_part, Down, Boxes, Boxes1),
    ( Boxes1 == Boxes -> Merged = Boxes ; merge_boxes(Boxes1, Merged) ).

merge_part(N, Boxes0, Boxes) :-
    findall(Others-Family, ( member(Box, Boxes0), nth1(N, Box, Family, Others) ), Pairs0),
    keysort(Pairs0, Pairs),
    group_pairs_by_key(Pairs, Groups),
    findall(Box, ( member(Others-Families, Groups), ord_union(Families, Family),
                   nth1(N, Box, Family, Others) ), Boxes1),
    sort(Boxes1, Boxes).

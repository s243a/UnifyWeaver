:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Who did what, straight from the grammar kernel's numbers (follows step G3 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
% For parse K the kernel gives the sentence pattern and a tag for each word:
% its place in the tree and its row of the word table. That is the whole tree.
% So which entity or event a word belongs to is a lookup by (pattern, place),
% and its dictionary form is a lookup by row. This file writes those tables,
% and wam_circuit_py/grammar_facts.py reads a batch through them with array
% steps, without a Prolog tree.
%
% Nothing about roles is said here. bounded_grammar.pl turns trees into facts;
% the tables are read off its answers for one tree of every shape that the
% rules can build. Then the same reading that the array steps do is repeated
% on every shape, and must give back every fact. A grammar where it doesn't is
% refused.

:- module(grammar_facts, [
    grammar_facts_tables/2,     % grammar_facts_tables(+Options, -Tables)
    grammar_facts_of/4          % grammar_facts_of(+Inputs, +Options, +Rows, -Facts)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(grammar_productions).
:- use_module(grammar_chart).
:- use_module(bounded_grammar, [parse_sentence/3, numbered_parses/2]).
:- use_module(bounded_grammar_rules, [grammar_identity/2]).

%% grammar_facts_tables(+Options, -Tables) is det.
%  Options are those of grammar_chart_lower/2. Tables is a dict:
%    patterns    one dict per clause of sentence//1, in order:
%                  places    [Kind, Owner] for each place of a tag, from 1
%                  events    the mode of e1, e2, ...
%                  roles     [Event, Role, Entity]
%                  purposes  [Event, Event]
%    rows        [Word, Lemma, DeterminerTag] for each row of the word table;
%                null where the class has none.
%  Kind is determiner, adjective, noun or verb. Owner is x1, x2, ... or e1, ...
grammar_facts_tables(Options, Tables) :-
    with_grammar(Options,
        ( ( has_nested_parts -> refuse(no_tables_for_nested_phrases) ; true ),
          findall(C, clause_rule(sentence/1, C, _, _), Cs),
          maplist(pattern_table, Cs, Patterns) )),
    word_rows(Options, Lexicon),
    maplist(row_fields, Lexicon, Rows),
    Tables0 = _{patterns:Patterns, rows:Rows},
    grammar_identity(Options, Identity),
    ( Identity == full -> Tables = Tables0 ; Tables = Tables0.put(grammar, Identity) ).

% As strings, so that a word such as `null` or `true` stays a word in JSON.
row_fields(lex(Word0, Class), [Word, Lemma, Tag]) :-
    atom_string(Word0, Word),
    (   Class = determiner(T) -> Lemma = null, atom_string(T, Tag)
    ;   memberchk(Class, [adjective(L), noun(L, _, _), verb(L, _, _)]) -> atom_string(L, Lemma), Tag = null
    ;   Lemma = null, Tag = null
    ).

pattern_table(C, _{places:Places, events:Modes, roles:Roles, purposes:Purposes}) :-
    findall(Shape, tree_shape(C, Shape), Shapes0),
    sort(Shapes0, Shapes),
    maplist(shape_table, Shapes, PlaceLists, Frames),
    append(PlaceLists, Owners0),
    sort(Owners0, Owners),
    pairs_keys(Owners, Numbers),
    sort(Frames, FrameSet),
    (   is_set(Numbers), FrameSet = [frame(Events, Roles0, Purposes0)] -> true
    ;   refuse(facts_depend_on_more_than_the_place(C))
    ),
    forall(( member(shape(Words, Facts), Shapes),
             read_facts(Owners, frame(Events, Roles0, Purposes0), Words, Again) ),
           (   msort(Facts, F), msort(Again, F) -> true
           ;   refuse(facts_not_in_the_places(C, Facts, Again)) )),
    max_list([0 | Numbers], Last),
    findall(Place, ( between(1, Last, N),
                     ( memberchk(N-owner(Kind, Owner), Owners) -> Place = [Kind, Owner]
                     ; Place = [null, null] ) ), Places),
    findall(Mode, member(_-Mode, Events), Modes),
    findall([E, R, X], member(role(E, R, X), Roles0), Roles),
    findall([E, G], member(purpose(E, G), Purposes0), Purposes).

% ---------------------------------------------------------------------------
% One tree of every shape
% ---------------------------------------------------------------------------

%% tree_shape(+C, -Shape) is nondet.
%  Shape is shape(Words, Facts) for a tree that clause C of sentence//1 can
%  build, with made-up words. Words has word(Place, I, Surface, Class) for the
%  words that the tree shows. The tree can't be recursive, so they are few.
tree_shape(C, shape(Words, Facts)) :-
    shape_of(sentence/1, C, 0, sentence(Tree), 0-_, Words0, []),
    maplist(made_up, Words0),
    exclude([word(P, _, _, _)]>>(P == hidden), Words0, Words),
    (   numbered_parses([Tree], [parse(_, _, Facts)]) -> true
    ;   refuse(no_facts_for(Tree))
    ).

% The word at position 3 is w3, with dictionary form l3.
made_up(word(_, I, W, Class)) :-
    atom_concat(w, I, W),
    atom_concat(l, I, L),
    term_variables(Class, Vs),
    maplist(=(L), Vs).

shape_of(X, C, From, Head, Range, Words0, Words) :-
    clause_rule(X, C, Head, Items),
    child_offsets(X, C, Offsets, _),
    walk(Items, Offsets, From, Range, Words0, Words).

walk([], [], _, I-I, Words, Words).
walk([test(Test) | Items], Offsets, From, Range, Words0, Words) :-
    call_test(Test),
    walk(Items, Offsets, From, Range, Words0, Words).
walk([Item | Items], [Offset | Offsets], From, I0-I, Words0, Words) :-
    Item \= test(_),
    ( ( From == hidden ; Offset == hidden ) -> Low = hidden ; Low is From + Offset ),
    walk_item(Item, Low, I0-I1, Words0, Words1),
    walk(Items, Offsets, From, I1-I, Words1, Words).

walk_item(leaf(I0, W, Class), Low, I0-I, [word(Place, I0, W, Class) | Words], Words) :-
    I is I0 + 1,
    ( Low == hidden -> Place = hidden ; Place is Low + 1 ).
walk_item(child(Y, Goal), Low, Range, Words0, Words) :-
    clause_rule(Y, C, _, _),
    shape_of(Y, C, Low, Goal, Range, Words0, Words).

% ---------------------------------------------------------------------------
% From the facts of one shape to the tables, and back
% ---------------------------------------------------------------------------

% shape_table(+Shape, -[Place-owner(Kind, Owner)], -Frame)
shape_table(shape(Words, Facts), Owners, frame(Events, Roles, Purposes)) :-
    findall(Place-owner(Kind, Owner),
            ( member(word(Place, I, W, _), Words),
              (   word_owner(Facts, I, W, Kind, Owner) -> true
              ;   refuse(word_without_a_fact(W, Facts)) ) ), Owners),
    findall(E-Mode, member(event(_, E, _, Mode), Facts), Events),
    findall(role(E, R, X), member(role(_, E, R, X), Facts), Roles),
    findall(purpose(E, G), member(purpose(_, E, G), Facts), Purposes).

word_owner(Facts, I, _, noun, X) :- member(np(_, X, _, head(I), _), Facts).
word_owner(Facts, _, W, determiner, X) :- member(np(_, X, _, _, det(W, _)), Facts).
word_owner(Facts, I, _, adjective, X) :-
    member(modifier(_, X, _, span(I, _)), Facts).
word_owner(Facts, I, _, verb, E) :-
    member(unit(_, _, E, span(I, _), _, _), Facts),
    memberchk(event(_, E, _, _), Facts).

% read_facts(+Owners, +Frame, +Words, -Facts): what grammar_facts.py does.
read_facts(Owners, frame(Events, Roles, Purposes), Words, Facts) :-
    findall(I-owned(Owner, Kind, W, Class),
            ( member(word(Place, I, W, Class), Words),
              memberchk(Place-owner(Kind, Owner), Owners) ), Owned0),
    keysort(Owned0, Owned),
    findall(Fact, entity_from(Owned, Fact), Entities),
    findall(event(h1, E, Lemma, Mode),
            ( member(E-Mode, Events), member(_-owned(E, verb, _, verb(Lemma, _, _)), Owned) ), EventFacts),
    findall(role(h1, E, R, X), member(role(E, R, X), Roles), RoleFacts),
    findall(purpose(h1, E, G), member(purpose(E, G), Purposes), PurposeFacts),
    exclude([_-owned(_, determiner, _, _)]>>true, Owned, Units),
    findall(unit(h1, U, Owner, span(I, End), token, W),
            ( nth1(N, Units, I-owned(Owner, _, W, _)), atom_concat(u, N, U), End is I + 1 ), UnitFacts),
    append([Entities, EventFacts, RoleFacts, PurposeFacts, UnitFacts], Facts).

entity_from(Owned, Fact) :-
    member(Head-owned(X, noun, _, noun(Lemma, _, _)), Owned),
    findall(I, member(I-owned(X, _, _, _), Owned), [Start | _]),
    End is Head + 1,
    (   member(_-owned(X, determiner, W, determiner(Tag)), Owned) -> Det = det(W, Tag)
    ;   Det = det(none, unexpressed)
    ),
    (   Fact = entity(h1, X, Lemma)
    ;   Fact = np(h1, X, span(Start, End), head(Head), Det)
    ;   member(I-owned(X, adjective, _, adjective(L)), Owned), Next is I + 1,
        Fact = modifier(h1, X, L, span(I, Next))
    ).

% ---------------------------------------------------------------------------
% The reference, one parse at a time
% ---------------------------------------------------------------------------

%% grammar_facts_of(+Inputs, +Options, +Rows, -Facts) is det.
%  Rows are the kernel's answers for K = 0, 1, ... as grammar_chart_decode/4
%  takes them. Facts has, for each input, the facts of each of those parses:
%  tree K is rebuilt and bounded_grammar.pl writes its facts down. Together
%  they must be the facts that parse_sentence/3 gives for the sentence, or an
%  error is raised.
grammar_facts_of(Inputs, Options, Rows, Facts) :-
    with_grammar(Options, maplist(decoded_trees, Inputs, Rows, Trees)),
    maplist(facts_of_trees(Options), Inputs, Trees, Facts).

facts_of_trees(Options, Input, Trees, Facts) :-
    maplist([Tree, Fs]>>numbered_parses([Tree], [parse(_, _, Fs)]), Trees, Facts),
    length(Trees, N),
    parse_sentence(Input, [max_parses(N) | Options], result(_, _, _, Parses)),
    findall(Own, ( member(parse(H, _, Fs), Parses), maplist(renamed(H), Fs, Own) ), Want0),
    msort(Facts, Got),
    msort(Want0, Want),
    ( Got == Want -> true ; throw(error(grammar_facts_differ(Input, Got, Want), _)) ).

renamed(H, Fact, Same) :-
    Fact =.. [F, H | Args],
    Same =.. [F, h1 | Args].

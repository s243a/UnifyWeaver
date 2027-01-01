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
%
% With nested(true) a tree has no end of places, so there are tables for one
% level at a time: see "Phrases inside phrases" below.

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
%  A grammar with nested phrases gets the tables of level_tables/1 in place of
%  `patterns`.
grammar_facts_tables(Options, Tables) :-
    with_grammar(Options,
        (   has_nested_parts -> level_tables(Tables1)
        ;   findall(C, clause_rule(sentence/1, C, _, _), Cs),
            maplist(pattern_table, Cs, Patterns),
            Tables1 = _{patterns:Patterns}
        )),
    word_rows(Options, Lexicon),
    maplist(row_fields, Lexicon, Rows),
    Tables0 = Tables1.put(rows, Rows),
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
    findall([E, R], member(role(E, R, _), Roles0), Filled),
    findall([G], member(purpose(_, G), Purposes0), Goals),
    one_of_each(Filled, Goals),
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

% A column holds one entity for each role of an event, and one event that an
% intended one is done for.
one_of_each(Filled, Goals) :-
    (   is_set(Filled), is_set(Goals) -> true
    ;   refuse(two_facts_for_one_column(Filled, Goals))
    ).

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
    unit_facts(Owned, UnitFacts),
    append([Entities, EventFacts, RoleFacts, PurposeFacts, UnitFacts], Facts).

unit_facts(Owned, UnitFacts) :-
    exclude([_-owned(_, determiner, _, _)]>>true, Owned, Units),
    findall(unit(h1, U, Owner, span(I, End), token, W),
            ( nth1(N, Units, I-owned(Owner, _, W, _)), atom_concat(u, N, U), End is I + 1 ), UnitFacts).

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
% Phrases inside phrases
%
% grammar_levels.py opens a nested sentence level by level. A level is the
% sentence itself, or one phrase of the kind that can hold itself: here a noun
% phrase, with the words of its relative clause but not those of the phrases in
% that clause. The tables say what one level's own words mean, and how its
% events reach the entities around them:
%
%   x         the entity of the level itself
%   s1, s2    the entities of the phrases right inside it, from left to right
%   e1, e2    its own events, by the position of their verbs
%
% A sentence level is known by its pattern, and a phrase by the place of its
% first verb (0 if it has none). That is enough only if every fact stays
% within a level and the phrases right inside it. The tables are read off
% bounded_grammar.pl's answers, and the same reading then has to give back
% every fact of every shape tried, or the grammar is refused. There is no end
% of nested shapes, so these are tried:
%
%   - each form of a phrase in full (all determiners, adjectives and numbers),
%     in each phrase of each pattern, with the shortest phrases inside it;
%   - each kind of clause inside each kind of clause, three deep, in each
%     phrase of each pattern, with the shortest words.
%
% That is evidence, not a proof: neither for the depths that aren't tried, nor
% for rules of one's own where a rarer mix of forms has facts of another kind.
% For the repository's grammar the tests compare deeper sentences.
% ---------------------------------------------------------------------------

%% level_tables(-Tables) is det.
%  Tables is a dict:
%    patterns    one dict per clause of sentence//1:
%                  places     [Kind, Owner] for each place of its own words
%                  events, roles, purposes    as above, roles with x, s1, ...
%                  slots      how many phrases are right inside it
%                  words      the fewest words of its own that it can have
%    phrases     _{places:Places, forms:Forms}. A form is a dict like those
%                of the patterns, without places, and with
%                  anchor     the place of its first verb, or 0
%                  describes  the event that says which entity is meant, or null
%    made_from   the hash that the kernels of these tables have
level_tables(_{patterns:Patterns, phrases:_{places:PhrasePlaces, forms:Forms}, made_from:Hash}) :-
    made_from(Hash),
    clause_rule(X, _, _, Items), member(Item, Items), nested_part(X, Item), !,
    Item = child(Entry, _),
    findall(S, level_shape(Entry, S), Shapes0),
    sort(Shapes0, Shapes),
    maplist(level_entries, Shapes, OwnerLists, FormLists, WordLists),
    append(OwnerLists, Owners0), sort(Owners0, Owners),
    append(FormLists, Forms0), sort(Forms0, AllForms),
    append(WordLists, Sizes0), sort(Sizes0, Sizes),
    pairs_keys(Owners, OwnerKeys), pairs_keys(AllForms, FormKeys),
    (   is_set(OwnerKeys), is_set(FormKeys) -> true
    ;   refuse(facts_depend_on_more_than_the_place(Entry))
    ),
    forall(member(shape(Words, Nodes, Facts), Shapes),
           (   read_levels(Owners, AllForms, Words, Nodes, Again),
               msort(Facts, F), msort(Again, F) -> true
           ;   refuse(facts_not_in_the_places(Facts)) )),
    part_width(child(Entry, _), Width),
    findall(P, ( between(1, Width, P), \+ memberchk((phrase-P)-_, Owners) ), Unseen),
    ( Unseen == [] -> true ; refuse(places_without_a_shape(Unseen)) ),
    level_places(phrase, Owners, PhrasePlaces),
    findall(Form, ( member(phrase(Anchor)-F1, AllForms), form_dict(phrase(Anchor), F1, Sizes, Form0),
                    Form = Form0.put(anchor, Anchor) ), Forms),
    findall(Pattern,
            ( clause_rule(sentence/1, C, _, _),
              ( memberchk(pattern(C)-F2, AllForms) -> true ; refuse(no_facts_for(pattern(C))) ),
              form_dict(pattern(C), F2, Sizes, Pattern0),
              level_places(pattern(C), Owners, Places),
              Pattern = Pattern0.put(places, Places) ), Patterns).

level_places(Level, Owners, Places) :-
    findall(P, member((Level-P)-_, Owners), Ps),
    max_list([0 | Ps], Last),
    findall(Place, ( between(1, Last, P),
                     ( memberchk((Level-P)-owner(Kind, Owner), Owners) -> Place = [Kind, Owner]
                     ; Place = [null, null] ) ), Places).

form_dict(Key, form(Slots, Modes, Roles, Purposes, Describes), Sizes,
          _{slots:Slots, events:Modes, roles:Roles, purposes:Purposes, describes:Describes, words:Fewest}) :-
    memberchk(Key-Fewest, Sizes).       % sorted, so the smallest comes first

%% level_shape(+Entry, -Shape) is nondet.
%  Shape is shape(Words, Nodes, Facts) for one tree. Words has
%  word(Node, Place, I, Surface, Class) for the words that the tree shows, with
%  the place counted from the start of the level. Nodes has
%  node(Node, Parent, Start, End, Of) for each level, where Of is `phrase` or
%  the clause of sentence//1. A Node is the position of its first word, or `s`
%  for the sentence.
level_shape(Entry, shape(Words, [node(s, none, 0, End, C) | Nodes], Facts)) :-
    findall(Y, ( clause_rule(Y, 1, _, _), leads_to([Y], [], Entry) ), Above),
    clause_rule(sentence/1, C, _, _),
    member(How, [full-1, short-3]),
    level_of(sentence/1, C, ctx(Entry, Above, s, How), 0, sentence(Tree), 0-End, free-_, Words0-[], Nodes-[]),
    maplist(made_up_word, Words0),
    exclude([word(_, P, _, _, _)]>>(P == hidden), Words0, Words),
    (   numbered_parses([Tree], [parse(_, _, Facts)]) -> true
    ;   refuse(no_facts_for(Tree))
    ).

made_up_word(word(_, P, I, W, Class)) :- made_up(word(P, I, W, Class)).

% leads_to(+Todo, +Seen, +Entry): a phrase of the kind Entry can be in one of these.
leads_to([Y | Ys], Seen, Entry) :-
    findall(Z, ( clause_rule(Y, _, _, Items), member(child(Z, _), Items) ), Zs0),
    sort(Zs0, Zs),
    (   memberchk(Entry, Zs) -> true
    ;   findall(Z, ( member(Z, Zs), \+ memberchk(Z, [Y | Seen]) ), New),
        append(Ys, New, Todo),
        leads_to(Todo, [Y | Seen], Entry)
    ).

% level_of(+NT, +Clause, +Ctx, +From, -Head, ?Range, ?Taken, ?Words, ?Nodes)
% Ctx is ctx(Entry, Above, Node, Forms-Deep). Of the phrases of the Entry kind
% right inside a level, one at most is `taken`: tried in every form, Deep levels
% down. The others are the shortest that the rules give. Forms is `full`, or
% `short` for one choice of all that has no such phrase inside it. With Deep
% `none` no such phrase may come at all.
level_of(X, C, Ctx, From, Head, Range, Taken, Words, Nodes) :-
    clause_rule(X, C, Head, Items),
    child_offsets(X, C, Offsets, _),
    level_items(Items, Offsets, Ctx, From, Range, Taken, Words, Nodes).

level_items([], [], _, _, I-I, T-T, Ws-Ws, Ns-Ns).
level_items([test(Test) | Items], Offsets, Ctx, From, Range, Taken, Ws, Ns) :- !,
    call_test(Test),
    level_items(Items, Offsets, Ctx, From, Range, Taken, Ws, Ns).
level_items([Item | Items], [Offset | Offsets], Ctx, From, I0-I, T0-T, Ws0-Ws, Ns0-Ns) :-
    ( ( From == hidden ; Offset == hidden ) -> Low = hidden ; Offset == nested -> Low = 0 ; Low is From + Offset ),
    level_item(Item, Low, Ctx, I0-I1, T0-T1, Ws0-Ws1, Ns0-Ns1),
    level_items(Items, Offsets, Ctx, From, I1-I, T1-T, Ws1-Ws, Ns1-Ns).

level_item(leaf(I0, W, Class), Low, ctx(_, _, Node, _), I0-I, T-T, [word(Node, Place, I0, W, Class) | Ws]-Ws, Ns-Ns) :-
    I is I0 + 1,
    ( Low == hidden -> Place = hidden ; Place is Low + 1 ).
level_item(child(Entry, Goal), Low, ctx(Entry, Above, Node, Forms-Deep), I0-I, T0-T, Ws, Ns) :- !,
    Deep \== none,
    (   Low == hidden -> Inside = Node, From = hidden, Ns = Ns1
    ;   Inside = I0, From = 0, Ns = [node(I0, Node, I0, I, phrase) | More]-End, Ns1 = More-End
    ),
    (   T0 = free, T = taken, Deep > 0, Next is Deep - 1,
        clause_rule(Entry, C, _, _),
        level_of(Entry, C, ctx(Entry, Above, Inside, Forms-Next), From, Goal, I0-I, free-_, Ws, Ns1)
    ;   T = T0,
        once(( clause_rule(Entry, C, _, _),
               level_of(Entry, C, ctx(Entry, Above, Inside, short-none), From, Goal, I0-I, free-_, Ws, Ns1) ))
    ).
level_item(child(Y, Goal), Low, Ctx, Range, Taken, Ws, Ns) :-
    Ctx = ctx(_, Above, _, Forms-_),
    (   Forms == short, \+ memberchk(Y, Above)
    ->  once(( clause_rule(Y, C, _, _), level_of(Y, C, Ctx, Low, Goal, Range, Taken, Ws, Ns) ))
    ;   clause_rule(Y, C, _, _), level_of(Y, C, Ctx, Low, Goal, Range, Taken, Ws, Ns)
    ).

% level_entries(+Shape, -Owners, -Forms, -Sizes): what one shape says about
% each of its levels.
level_entries(shape(Words, Nodes, Facts), Owners, Forms, Sizes) :-
    findall((Level-Place)-owner(Kind, Owner),
            ( member(word(Node, Place, I, W, _), Words),
              memberchk(node(Node, _, _, _, Of), Nodes), ( Of == phrase -> Level = phrase ; Level = pattern(Of) ),
              (   word_owner(Facts, I, W, Kind, Who), local_owner(Words, Nodes, Facts, Node, Who, Owner) -> true
              ;   refuse(word_without_a_fact(W, Facts)) ) ), Owners),
    findall(Key-Form, ( member(N, Nodes), level_form(N, Words, Nodes, Facts, Key, Form) ), Forms),
    findall(Key-Own,
            ( member(N, Nodes), level_key(N, Words, Facts, Key), N = node(Node, _, From, To, _),
              findall(L, ( member(node(_, Node, A, B, _), Nodes), L is B - A ), Ls), sum_list(Ls, Inner),
              Own is To - From - Inner ), Sizes).

level_key(node(Node, _, _, _, Of), Words, Facts, Key) :-
    (   Of \== phrase -> Key = pattern(Of)
    ;   level_events(Words, Facts, Node, [I-_ | _]) -> memberchk(word(Node, Place, I, _, _), Words), Key = phrase(Place)
    ;   Key = phrase(0)
    ).

level_form(N, Words, Nodes, Facts, Key, form(Slots, Modes, Roles, Purposes, Describes)) :-
    level_key(N, Words, Facts, Key),
    N = node(Node, _, _, _, _),
    findall(I, member(node(I, Node, _, _, _), Nodes), Is), length(Is, Slots),
    level_events(Words, Facts, Node, Events),
    findall(Mode, ( member(_-E, Events), memberchk(event(_, E, _, Mode), Facts) ), Modes),
    findall([Own, Role, To],
            ( member(_-E, Events), member(role(_, E, Role, X), Facts),
              ( local_owner(Words, Nodes, Facts, Node, E, Own), local_owner(Words, Nodes, Facts, Node, X, To) -> true
              ; refuse(role_across_levels(E, Role, Facts)) ) ), Roles),
    findall([Own, Goal],
            ( member(_-E, Events), member(purpose(_, E, G), Facts),
              ( local_owner(Words, Nodes, Facts, Node, E, Own), local_owner(Words, Nodes, Facts, Node, G, Goal) -> true
              ; refuse(purpose_across_levels(E, Facts)) ) ), Purposes),
    findall([Own, Role], member([Own, Role, _], Roles), Filled),
    findall([Goal], member([_, Goal], Purposes), Goals),
    one_of_each(Filled, Goals),
    (   member(_-E, Events), member(clause(_, X, E), Facts)
    ->  (   local_owner(Words, Nodes, Facts, Node, X, x), local_owner(Words, Nodes, Facts, Node, E, Describes) -> true
        ;   refuse(clause_across_levels(E, Facts)) )
    ;   Describes = null
    ).

% level_events(+Words, +Facts, +Node, -[I-E]): the level's own events by verb.
level_events(Words, Facts, Node, Events) :-
    findall(I-E, ( member(word(Node, _, I, W, _), Words), word_owner(Facts, I, W, verb, E) ), Events0),
    keysort(Events0, Events).

local_owner(Words, Nodes, Facts, Node, Who, Owner) :-
    (   level_events(Words, Facts, Node, Events), nth1(N, Events, _-Who) -> atom_concat(e, N, Owner)
    ;   level_entity(Words, Facts, Node, Who) -> Owner = x
    ;   findall(I, member(node(I, Node, _, _, _), Nodes), Is0), sort(Is0, Is),
        nth1(N, Is, Inner), level_entity(Words, Facts, Inner, Who) -> atom_concat(s, N, Owner)
    ).

% One entity to a phrase, and none to a sentence.
level_entity(Words, Facts, Node, X) :-
    Node \== s,
    findall(Y, ( member(word(Node, _, I, _, _), Words), member(np(_, Y, _, head(I), _), Facts) ), [X]).

% read_levels(+Owners, +Forms, +Words, +Nodes, -Facts): what NestedFactReader
% does.
read_levels(Owners, Forms, Words, Nodes, Facts) :-
    findall(I-in(Node, Owner, Kind, W, Class),
            ( member(word(Node, Place, I, W, Class), Words),
              memberchk(node(Node, _, _, _, Of), Nodes), ( Of == phrase -> Level = phrase ; Level = pattern(Of) ),
              memberchk((Level-Place)-owner(Kind, Owner), Owners) ), Read0),
    keysort(Read0, Read),
    findall(Node, ( member(I-in(Node, x, _, _, _), Read), \+ ( member(J-in(Node, x, _, _, _), Read), J < I ) ), Phrases),
    findall((Node-x)-X, ( nth1(N, Phrases, Node), atom_concat(x, N, X) ), Entities),
    findall((s-E)-E, member(_-in(s, E, verb, _, _), Read), Main),
    length(Main, Before),
    findall(Node-E, ( member(_-in(Node, E, verb, _, _), Read), Node \== s ), Inner),
    findall((Node-Own)-E, ( nth1(N, Inner, Node-Own), M is Before + N, atom_concat(e, M, E) ), Later),
    append([Entities, Main, Later], Names),
    findall(I-owned(Who, Kind, W, Class),
            ( member(I-in(Node, Owner, Kind, W, Class), Read), memberchk((Node-Owner)-Who, Names) ), Owned),
    findall(Fact, entity_from(Owned, Fact), EntityFacts),
    findall(Fact, ( member(N, Nodes), event_from(N, Forms, Words, Nodes, Read, Names, Fact) ), EventFacts),
    unit_facts(Owned, UnitFacts),
    append([EntityFacts, EventFacts, UnitFacts], Facts).

event_from(node(Node, _, _, _, Of), Forms, Words, Nodes, Read, Names, Fact) :-
    (   Of \== phrase -> Key = pattern(Of)
    ;   member(At-in(Node, _, verb, _, _), Read) -> memberchk(word(Node, Place, At, _, _), Words), Key = phrase(Place)
    ;   Key = phrase(0)
    ),
    memberchk(Key-form(_, Modes, Roles, Purposes, Describes), Forms),
    findall(I, member(node(I, Node, _, _, _), Nodes), Is0), sort(Is0, Is),
    (   nth1(N, Modes, Mode), atom_concat(e, N, Own), memberchk((Node-Own)-E, Names),
        memberchk(_-in(Node, Own, verb, _, verb(Lemma, _, _)), Read),
        Fact = event(h1, E, Lemma, Mode)
    ;   member([Own, Role, To], Roles), memberchk((Node-Own)-E, Names),
        (   To == x -> Whose = Node ; atom_concat(s, A, To), atom_number(A, N), nth1(N, Is, Whose) ),
        memberchk((Whose-x)-X, Names),
        Fact = role(h1, E, Role, X)
    ;   member([Own, Goal], Purposes), memberchk((Node-Own)-E, Names), memberchk((Node-Goal)-G, Names),
        Fact = purpose(h1, E, G)
    ;   Describes \== null, memberchk((Node-Describes)-E, Names), memberchk((Node-x)-X, Names),
        Fact = clause(h1, X, E)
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

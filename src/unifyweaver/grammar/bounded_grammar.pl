:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The CPU reference parser (step G1 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
%   ?- parse_sentence("The cat chased the dog.", R).
%   R = result(complete, none, counts(1, 1), [parse(h1, Tree, Facts)]).
%
% It returns every parse of a sentence, or the reason there is none. The
% rules are in bounded_grammar_rules.pl, the words in bounded_lexicon.pl.
% This file splits the text, checks it, runs the rules and writes the result
% down as entities, events and roles. README.md describes the output.

:- module(bounded_grammar, [
    parse_sentence/2,       % parse_sentence(+Input, -Result)
    parse_sentence/3,       % parse_sentence(+Input, +Options, -Result)
    tokenize/2,             % tokenize(+Text, -Tokens)
    classify/3,             % classify(+Tokens, +ExtraWords, -Classified)
    read_input/2,           % read_input(+Input, -Read)
    check_words/2,          % check_words(+Classified, -Checked)
    canonical_trees/2,      % canonical_trees(+Trees, -Distinct)
    numbered_parses/2,      % numbered_parses(+Trees, -Parses)
    keyed_facts/3,          % keyed_facts(+Key, +Result, -Rows)
    show_parse/1            % show_parse(+Input)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(option)).
:- use_module(library(error)).
:- use_module(bounded_lexicon).
:- use_module(bounded_grammar_rules).

% Limits, chosen for engineering reasons (proposal, section 4.3).
max_words(16).
max_classes(4).
default_max_parses(16).

%% parse_sentence(+Input, -Result) is det.
%% parse_sentence(+Input, +Options, -Result) is det.
%
%  Input is a string or atom, or tokens(List) as made by tokenize/2.
%  Options: extra_words(Rows), lex/2 rows used beside the word table;
%           max_parses(N), how many parses may be returned;
%           without(Names), rules to leave out, by the names of rule_name/2.
%           `complete` then means complete for that smaller grammar;
%           nested(true), read relative clauses, also inside each other;
%           rules(Module), another module with sentence//1 and unsupported//1.
%           The tests of step G3 use it to change a rule. Trees must keep the
%           shapes of the four patterns.
%
%  Result is result(Status, Detail, Counts, Parses). Counts is `none` when
%  the sentence was stopped before parsing, otherwise
%  counts(Interpretations, Derivations): different trees, and ways to build
%  them. Only the status `complete` promises that Parses is the full list.
parse_sentence(Input, Result) :-
    parse_sentence(Input, [], Result).

parse_sentence(Input, Options, Result) :-
    option(extra_words(Extra), Options, []),
    must_be(list, Extra),
    maplist(must_be_word_row, Extra),
    default_max_parses(Default),
    option(max_parses(MaxParses), Options, Default),
    must_be(nonneg, MaxParses),
    rules_in_force(Options, Module),        % first, so that a wrong name never passes unseen
    check_input(Input, Extra, Checked),
    (   Checked = stop(Status, Detail)
    ->  Result = result(Status, Detail, none, [])
    ;   Checked = ready(Classified),
        parse_classified(Module, Classified, MaxParses, Result)
    ).

must_be_word_row(Row) :-
    (   nonvar(Row), Row = lex(Word, _), atom(Word)
    ->  true
    ;   type_error(lex_row, Row)
    ).

% ---------------------------------------------------------------------------
% Checks before parsing, in the order of the status table
% ---------------------------------------------------------------------------

%% check_input(+Input, +Extra, -Checked) is det.
%  Checked is stop(Status, Detail) or ready(Classified). The shape of the
%  input comes first, then its length, and only then the words.
check_input(Input, Extra, Checked) :-
    read_input(Input, Read),
    (   Read = stop(_, _)
    ->  Checked = Read
    ;   Read = tokens(Tokens),
        length(Tokens, Words),
        max_words(Max),
        (   Words > Max
        ->  Checked = stop(incomplete(length), words(Words, Max))
        ;   classify(Tokens, Extra, Classified),
            check_words(Classified, Checked)
        )
    ).

%% read_input(+Input, -Read) is det.
%  Read is tokens(Tokens), or stop(malformed, Detail).
read_input(Input, Read) :-
    (   input_tokens(Input, Tokens)
    ->  (   given_tokens(Input),        % tokenize/2 makes no broken ones
            first_broken_token(Tokens, I)
        ->  Read = stop(malformed, token(I))
        ;   Read = tokens(Tokens)
        )
    ;   Read = stop(malformed, input)
    ), !.

given_tokens(tokens(_)).

input_tokens(Input, Tokens) :-
    nonvar(Input),
    (   Input = tokens(Tokens)
    ->  is_list(Tokens)
    ;   ( string(Input) ; atom(Input) )
    ->  tokenize(Input, Tokens)
    ).

% Tokens are numbered from 0 and cover the text from left to right.
first_broken_token(Tokens, I) :-
    nth0(I, Tokens, Token),
    \+ ( ground(Token),
         Token = token(I, Word, span(From, To)),
         atom(Word),
         integer(From), integer(To),
         0 =< From, From < To,
         \+ ( nth0(J, Tokens, token(_, _, span(_, End))), J =:= I - 1, End > From )
       ),
    !.

%% classify(+Tokens, +Extra, -Classified) is det.
%  Look every word up. Classified is a list of token(I, Word, Classes).
classify(Tokens, Extra, Classified) :-
    maplist(classify_token(Extra), Tokens, Classified).

classify_token(Extra, token(I, Word, _), token(I, Word, Classes)) :-
    findall(Class, ( lex(Word, Class) ; member(lex(Word, Class), Extra) ), Classes).

%% check_words(+Classified, -Checked) is det.
%  Checked is stop(Status, Detail) or ready(Classified).
check_words(Classified, Checked) :-
    (   member(token(I, Word, Classes), Classified),
        append(Before, [Class | _], Classes),
        bad_class(Class, Before)
    ->  Checked = stop(invalid_candidate, class(I, Word, Class))
    ;   member(token(I, Word, []), Classified)
    ->  Checked = stop(oov(Word), token(I))
    ;   max_classes(Max),
        member(token(I, Word, Classes), Classified),
        length(Classes, Found),
        Found > Max
    ->  Checked = stop(incomplete(cap), classes(I, Word, Found, Max))
    ;   Checked = ready(Classified)
    ).

% A repeated row would count every parse that uses it twice.
bad_class(Class, Before) :-
    (   \+ ground(Class) -> true
    ;   \+ valid_class(Class) -> true
    ;   memberchk(Class, Before)
    ).

% ---------------------------------------------------------------------------
% Parsing
% ---------------------------------------------------------------------------

%  phrase/2 succeeds only when the rules use up every word.
parse_classified(Module, Tokens, MaxParses, result(Status, Detail, counts(Found, Derivations), Parses)) :-
    findall(Tree, phrase(Module:sentence(Tree), Tokens), Trees),
    length(Trees, Derivations),
    canonical_trees(Trees, Distinct),
    length(Distinct, Found),
    (   Found > MaxParses
    ->  Status = incomplete(cap),
        Detail = parses(Found, MaxParses),
        length(Kept, MaxParses),
        append(Kept, _, Distinct)
    ;   Kept = Distinct,
        Detail = none,
        (   phrase(Module:unsupported(Name), Tokens) -> Status = unsupported(Name)
        ;   Kept == []                        -> Status = no_parse
        ;   Status = complete
        )
    ),
    numbered_parses(Kept, Parses).

%% numbered_parses(+Trees, -Parses) is det.
%  Name the trees h1, h2, ... and write down the facts of each.
numbered_parses(Trees, Parses) :-
    findall(parse(H, Tree, Facts),
            ( nth1(N, Trees, Tree), atom_concat(h, N, H), tree_facts(H, Tree, Facts) ),
            Parses).

%% canonical_trees(+Trees, -Distinct) is det.
%  Each tree once. The order is by sentence pattern, then by the position of
%  the verb, then by the rest of the tree in SWI's standard order.
canonical_trees(Trees, Distinct) :-
    findall(Rank-Tree,
            ( member(Tree, Trees),
              functor(Tree, Pattern, _),
              once(nth0(Rank, [transitive, passive, motion, motion_purpose], Pattern))
            ),
            Keyed),
    sort(Keyed, Sorted),
    pairs_values(Sorted, Distinct).

% ---------------------------------------------------------------------------
% From a tree to entities, events and roles
%
% IDs follow positions in the sentence, never the order of discovery: x1 is
% the leftmost noun phrase and u1 the leftmost adjective, noun or verb. e1 is
% the main event and e2 the intended one. H names the parse (h1, h2, ...).
% All of them start again in every sentence, so rows from several sentences
% need the sentence's own key beside them: see keyed_facts/3.
% ---------------------------------------------------------------------------

tree_facts(H, Tree, Facts) :-
    tree_events(Tree, MainEvents),
    length(MainEvents, Main),
    clause_events(Tree, Main, ClauseEvents, Links),
    append(MainEvents, ClauseEvents, Events),
    findall(Start-NP,
            ( member(event(_, _, _, Roles), Events),
              member(_-Whole, Roles),
              core(Whole, NP),
              np_span(NP, Start, _)
            ),
            Found),
    sort(Found, Sorted),
    findall(X-NP, ( nth1(N, Sorted, _-NP), atom_concat(x, N, X) ), Entities),
    findall(Fact, ( member(X-NP, Entities), entity_fact(H, X, NP, Fact) ), EntityFacts),
    findall(Fact, ( member(Event, Events), event_fact(H, Entities, Event, Fact) ), EventFacts),
    findall(purpose(H, e1, e2), memberchk(event(e2, _, _, _), MainEvents), PurposeFacts),
    findall(Fact, ( member(Link, Links), link_fact(H, Entities, Link, Fact) ), LinkFacts),
    findall(word(I, Owner, W),
            (   member(Owner-np(_, _, noun(I, W, _)), Entities)
            ;   member(Owner-np(_, Adjectives, _), Entities), member(adj(I, W, _), Adjectives)
            ;   member(event(Owner, verb(I, W, _), _, _), Events)
            ),
            Words),
    sort(Words, ByPosition),
    findall(unit(H, U, Owner, span(I, End), token, W),
            ( nth1(N, ByPosition, word(I, Owner, W)), atom_concat(u, N, U), End is I + 1 ),
            UnitFacts),
    append([EntityFacts, EventFacts, PurposeFacts, LinkFacts, UnitFacts], Facts).

% The events of a sentence, with who fills each role. A purpose is an event
% that was intended, never one that is reported as done.
tree_events(transitive(V, A, P), [event(e1, V, asserted, [agent-A, theme-P])]).
tree_events(passive(V, A, P),    [event(e1, V, asserted, [agent-A, theme-P])]).
tree_events(motion(V, A, D),     [event(e1, V, asserted, [agent-A, destination-D])]).
tree_events(motion_purpose(V, A, D, intended(V2, A2, P)),
            [ event(e1, V, asserted, [agent-A, destination-D]),
              event(e2, V2, intended, [agent-A2, theme-P]) ]).

% clause_events(+Tree, +Main, -Events, -Links): the events of the relative
% clauses, by the position of their verbs, numbered after the Main events of
% the sentence. Their mode is `described`: "the cat that chased the dog went"
% tells which cat went. It doesn't report the chase as its own claim, so a
% search must not count it as one. Links are clause(NP, E), the event that
% says which NP is meant, and purpose(E, Goal).
clause_events(Tree, Main, Events, Links) :-
    findall(I-Raw, ( sub_term(Clause, Tree), nonvar(Clause), raw_event(Clause, I, Raw) ), Raws0),
    sort(Raws0, Raws),              % each once: one who travels to do something is in the tree twice
    findall(I-event(E, V, Mode, Roles),
            ( nth1(N, Raws, I-raw(V, Mode, Roles, _)), M is Main + N, atom_concat(e, M, E) ),
            Keyed),
    pairs_values(Keyed, Events),
    findall(Link,
            ( member(I-raw(_, _, _, Of), Raws), memberchk(I-event(E, _, _, _), Keyed),
              (   Of = describes(NP) -> Link = clause(NP, E)
              ;   Of = goal_of(I1), memberchk(I1-event(E1, _, _, _), Keyed), Link = purpose(E1, E)
              ) ),
            Links).

raw_event(rel(NP, Clause), I, raw(V, described, Roles, describes(NP))) :-
    arg(1, Clause, V),
    V = verb(I, _, _),
    clause_roles(Clause, NP, Roles).
raw_event(rel(NP, motion_purpose(verb(I0, _, _), gap, _, intended(V, gap, P))), I,
          raw(V, intended, [agent-NP, theme-P], goal_of(I0))) :-
    V = verb(I, _, _).

clause_roles(transitive(_, gap, P), NP, [agent-NP, theme-P]) :- !.
clause_roles(transitive_object(_, A, gap), NP, [agent-A, theme-NP]).
clause_roles(passive(_, A, gap), NP, [agent-A, theme-NP]).
clause_roles(motion(_, gap, D), NP, [agent-NP, destination-D]).
clause_roles(motion_purpose(_, gap, D, _), NP, [agent-NP, destination-D]).

link_fact(H, Entities, clause(NP, E), clause(H, X, E)) :- entity_of(Entities, NP, X).
link_fact(H, _, purpose(E, Goal), purpose(H, E, Goal)).

entity_fact(H, X, np(_, _, noun(_, _, Lemma)), entity(H, X, Lemma)).
entity_fact(H, X, NP, np(H, X, span(Start, End), head(Head), det(Word, Tag))) :-
    NP = np(Det, _, noun(Head, _, _)),
    np_span(NP, Start, End),
    determiner_fields(Det, Word, Tag).
entity_fact(H, X, np(_, Adjectives, _), modifier(H, X, Lemma, span(I, End))) :-
    member(adj(I, _, Lemma), Adjectives),
    End is I + 1.

determiner_fields(none, none, unexpressed).
determiner_fields(det(_, Word, Tag), Word, Tag).

event_fact(H, _, event(E, verb(_, _, Lemma), Mode, _), event(H, E, Lemma, Mode)).
event_fact(H, Entities, event(E, _, _, Roles), role(H, E, Role, X)) :-
    member(Role-NP, Roles),
    entity_of(Entities, NP, X).

entity_of(Entities, NP, X) :-
    core(NP, Core),
    once(( member(X-Other, Entities), Other == Core )).

% The noun phrase without its relative clause.
core(NP, Core) :- ( NP = rel(Core0, _) -> Core = Core0 ; Core = NP ).

% A noun phrase starts at its first word and ends just after its noun.
np_span(np(Det, Adjectives, noun(Head, _, _)), Start, End) :-
    (   Det = det(Start, _, _)      -> true
    ;   Adjectives = [adj(Start, _, _) | _] -> true
    ;   Start = Head
    ),
    End is Head + 1.

%% keyed_facts(+Key, +Result, -Rows) is det.
%  Rows is a list of fact(Key, Fact), for tables that hold many sentences.
%  Key must be different for each sentence. Join on Key and the parse name.
keyed_facts(Key, result(_, _, _, Parses), Rows) :-
    findall(fact(Key, Fact),
            ( member(parse(_, _, Facts), Parses), member(Fact, Facts) ),
            Rows).

% ---------------------------------------------------------------------------
% Splitting text into words
% ---------------------------------------------------------------------------

%% tokenize(+Text, -Tokens) is det.
%  Tokens is a list of token(I, Word, span(From, To)). Word is in lower case,
%  and From and To are character positions in Text. A word is a run of
%  letters, digits, apostrophes and hyphens. Any other mark is a word of its
%  own, except one full stop at the very end, which is dropped.
tokenize(Text, Tokens) :-
    string_chars(Text, Chars),
    split_words(Chars, 0, Spans),
    (   append(Rest, [span(Last, _)], Spans), nth0(Last, Chars, '.')
    ->  Kept = Rest
    ;   Kept = Spans
    ),
    findall(token(I, Word, span(From, To)),
            ( nth0(I, Kept, span(From, To)),
              Length is To - From,
              sub_atom(Text, From, Length, _, Surface),
              downcase_atom(Surface, Word)
            ),
            Tokens).

split_words([], _, []).
split_words([Char | Chars], From, Spans) :-
    (   char_type(Char, space)
    ->  Next is From + 1,
        split_words(Chars, Next, Spans)
    ;   word_char(Char)
    ->  take_word(Chars, Rest, 1, Length),
        To is From + Length,
        Spans = [span(From, To) | More],
        split_words(Rest, To, More)
    ;   To is From + 1,
        Spans = [span(From, To) | More],
        split_words(Chars, To, More)
    ).

take_word([Char | Chars], Rest, N, Length) :-
    word_char(Char),
    !,
    N1 is N + 1,
    take_word(Chars, Rest, N1, Length).
take_word(Rest, Rest, Length, Length).

word_char(Char) :-
    (   char_type(Char, alnum) -> true
    ;   memberchk(Char, ['\'', '\u2019', '-'])
    ).

% ---------------------------------------------------------------------------
% For people
% ---------------------------------------------------------------------------

%% show_parse(+Input) is det.
%  Print the status and the facts of every parse.
show_parse(Input) :-
    parse_sentence(Input, result(Status, Detail, Counts, Parses)),
    format("status: ~q~ndetail: ~q~ncounts: ~q~n", [Status, Detail, Counts]),
    forall(member(parse(H, Tree, Facts), Parses),
           ( format("~n~w: ~q~n", [H, Tree]),
             forall(member(Fact, Facts), format("  ~q.~n", [Fact])) )).

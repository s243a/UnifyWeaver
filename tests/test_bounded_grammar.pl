:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for the bounded grammar's CPU reference parser (step G1 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
% The parser is held against three things that don't share its code:
%   - the hand-written answers in fixtures/bounded_grammar_fixtures.pl;
%   - a brute-force parser (below), which also settles the status, on every
%     short sentence over two small vocabularies and on random longer ones;
%   - the translated grammar over row numbers, on the same sentences.
% Results are compared whole, so a missing or an extra row fails.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_bounded_grammar.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module(fixtures/bounded_grammar_fixtures).
:- use_module('../src/unifyweaver/grammar/bounded_grammar').
:- use_module('../src/unifyweaver/grammar/bounded_grammar_rules').
:- use_module('../src/unifyweaver/grammar/bounded_lexicon').
:- use_module('../src/unifyweaver/grammar/indexed_grammar').

% ---------------------------------------------------------------------------
% From a hand-written reading to the full output
% ---------------------------------------------------------------------------

expected_result(expect(Status, Detail, none, []), result(Status, Detail, none, [])) :- !.
expected_result(expect(Status, Detail, Derivations, Readings),
                result(Status, Detail, counts(Found, Derivations), Parses)) :-
    (   Detail = parses(Found, _) -> true
    ;   length(Readings, Found)
    ),
    findall(parse(H, Tree, Facts),
            ( nth1(N, Readings, Reading),
              atom_concat(h, N, H),
              reading_tree(Reading, Tree),
              reading_facts(H, Reading, Facts)
            ),
            Parses).

reading_tree(reading(Pattern, V, Roles), Tree) :-
    verb_leaf(V, Verb),
    role_trees(Roles, NPs),
    Tree =.. [Pattern, Verb | NPs].
reading_tree(reading(motion_purpose, V, Roles, V2, Roles2),
             motion_purpose(Verb, A, D, intended(Verb2, A2, P))) :-
    verb_leaf(V, Verb),
    verb_leaf(V2, Verb2),
    role_trees(Roles, [A, D]),
    role_trees(Roles2, [A2, P]).

verb_leaf(v(I, Surface, Lemma), verb(I, Surface, Lemma)).

role_trees(Roles, NPs) :-
    findall(NP, ( member(_-Short, Roles), np_tree(Short, NP) ), NPs).

np_tree(Short, np(Det, Adjectives, noun(Head, Surface, Lemma))) :-
    np_parts(Short, DetWord, Tag, AdjectiveWords, Head, Surface, Lemma),
    Short = np(Start, _, _, _),
    (   DetWord == none -> Det = none
    ;   Det = det(Start, DetWord, Tag)
    ),
    findall(adj(I, W, L), member(I-W/L, AdjectiveWords), Adjectives).

% np_parts(+Short, -DetWord, -Tag, -[Position-Surface/Lemma], -Head, -Surface, -Lemma)
np_parts(np(Start, DetWord, Words, Noun), DetWord, Tag, Adjectives, Head, Surface, Lemma) :-
    memberchk(DetWord-Tag, [the-definite, a-indefinite_singular,
                            some-indefinite_quantity, none-unexpressed]),
    ( DetWord == none -> First = Start ; First is Start + 1 ),
    findall(I-W/L, ( nth0(K, Words, Word), spelling(Word, W, L), I is First + K ), Adjectives),
    length(Words, Count),
    Head is First + Count,
    spelling(Noun, Surface, Lemma).

spelling(Word, Surface, Lemma) :-
    ( Word = Surface/Lemma -> true ; Surface = Word, Lemma = Word ).

reading_facts(H, Reading, Facts) :-
    (   Reading = reading(_, V1, Roles1)
    ->  Events = [e1-asserted-V1-Roles1]
    ;   Reading = reading(_, V1, Roles1, V2, Roles2),
        Events = [e1-asserted-V1-Roles1, e2-intended-V2-Roles2]
    ),
    findall(NP, ( member(_-Roles, Events), member(_-NP, Roles) ), All),
    sort(All, NPs),                                 % by Start, their first field
    findall(NP-X, ( nth1(N, NPs, NP), atom_concat(x, N, X) ), IDs),
    findall(F, ( member(NP-X, IDs), np_fact(H, X, NP, F) ), Part1),
    findall(F, ( member(E-Mode-v(_, _, Lemma)-Roles, Events),
                 (   F = event(H, E, Lemma, Mode)
                 ;   member(Role-NP, Roles), memberchk(NP-X, IDs), F = role(H, E, Role, X)
                 ) ), Part2),
    ( Events = [_, _] -> Part3 = [purpose(H, e1, e2)] ; Part3 = [] ),
    findall(I-(Owner-W),
            (   member(NP-Owner, IDs), np_parts(NP, _, _, Adjectives, Head, Noun, _),
                ( I = Head, W = Noun ; member(I-W/_, Adjectives) )
            ;   member(Owner-_-v(I, W, _)-_, Events)
            ), Words),
    keysort(Words, Sorted),
    findall(unit(H, U, Owner, span(I, J), token, W),
            ( nth1(N, Sorted, I-(Owner-W)), atom_concat(u, N, U), J is I + 1 ), Part4),
    append([Part1, Part2, Part3, Part4], Facts).

np_fact(H, X, Short, Fact) :-
    np_parts(Short, DetWord, Tag, Adjectives, Head, _, Lemma),
    Short = np(Start, _, _, _),
    End is Head + 1,
    (   Fact = entity(H, X, Lemma)
    ;   Fact = np(H, X, span(Start, End), head(Head), det(DetWord, Tag))
    ;   member(I-_/L, Adjectives), J is I + 1, Fact = modifier(H, X, L, span(I, J))
    ).

parse_fixture(Input, Options0, Result) :-
    fixture_options(Options0, Options),
    call_det(parse_sentence(Input, Options, Result), true).

call_det(Goal, Det) :-
    call_cleanup(Goal, Done = true),
    ( Done == true -> Det = true ; Det = false ),
    !.

fixture_options([held_out], [extra_words(Rows)]) :- !, held_out_words(Rows).
fixture_options(Options, Options).

% ---------------------------------------------------------------------------
% A brute-force parser. It lays each pattern over the sentence slot by slot,
% trying every shape of noun phrase, and checks agreement at the end. It also
% has its own list of the refused constructions, so it settles every status.
% np(R) is a noun phrase named R. be(R) must agree with the noun of R.
% ---------------------------------------------------------------------------

pattern(transitive, [np(a), verb(past, transitive, v), np(p)]).
pattern(passive, [np(p), be(p), verb(participle, transitive, v), word(by), np(a)]).
pattern(motion, [np(a), verb(past, motion, v), word(to), np(d)]).
pattern(motion_purpose, [np(a), verb(past, motion, v), word(to), np(d) | Purpose]) :-
    purpose_slots(Purpose).

purpose_slots([word(to), verb(base, transitive, v2), np(g)]).

more_verb_slots(R, [verb(past, transitive, R), np(R)]).
more_verb_slots(R, [verb(past, motion, R), word(to), np(R)]).

% In the order in which the parser reports them.
refused(second_sentence, Slots) :-
    pattern(_, S), append(S, [word('.'), rest], Slots).
refused(negation, [np(a), word(did), word(not), verb(base, transitive, v), np(p)]).
refused(coordination, Slots) :-
    pattern(_, S),
    (   pattern(_, S0), maplist(second_copy, S0, S2) ; S2 = [np(x)] ),
    append(S, [word(and) | S2], Slots).
refused(coordination, [np(x), word(and), np(y) | V]) :- more_verb_slots(q, V).
refused(relative_clause, [np(x), word(that) | Slots]) :-
    more_verb_slots(q, V1), more_verb_slots(r, V2), append(V1, V2, Slots).
refused(relative_clause, Slots) :-
    pattern(_, S), more_verb_slots(q, V), append(S, [word(that) | V], Slots).
refused(with_phrase, Slots) :-
    pattern(_, S), append(S, [word(with), np(x)], Slots).
refused(with_phrase, [np(x), word(with), np(y) | V]) :- more_verb_slots(q, V).
refused(agentless_passive, [np(p), be(p), verb(participle, transitive, v)]).
refused(second_destination, Slots) :-
    pattern(motion, S), append(S, [word(to), np(x)], Slots).
refused(second_purpose, Slots) :-
    pattern(motion_purpose, S),
    append(S, [word(to), verb(base, transitive, v3), np(x)], Slots).
refused(purpose_without_destination, [np(a), verb(past, motion, v) | P]) :- purpose_slots(P).
refused(purpose_without_motion, Slots) :-
    member(Name, [transitive, passive]), pattern(Name, S), purpose_slots(P), append(S, P, Slots).
refused(too_many_adjectives, Slots) :-
    pattern(_, S),
    maplist(maybe_long, S, Slots),
    memberchk(long_np(_), Slots).

maybe_long(np(R), long_np(R)).
maybe_long(Slot, Slot).

second_copy(np(R), np(R-2)) :- !.
second_copy(be(R), be(R-2)) :- !.
second_copy(verb(Form, Frame, R), verb(Form, Frame, R-2)) :- !.
second_copy(Slot, Slot).

% lay(+Slots, +Words, +Position, -Items)
lay([], [], _, []).
lay([rest], [_ | _], _, []) :- !.
lay([np(R) | Slots], Words, I, Items) :-
    !,
    between(0, 2, Adjectives),
    lay_np(R, Adjectives, Slots, Words, I, Items).
lay([long_np(R) | Slots], Words, I, Items) :-
    !,
    between(3, 13, Adjectives),
    lay_np(R, Adjectives, Slots, Words, I, Items).
lay([Slot | Slots], [Word | Words], I, [Item | Items]) :-
    fill_slot(Slot, Word, I, Item),
    I1 is I + 1,
    lay(Slots, Words, I1, Items).

lay_np(R, Count, Slots, Words, I, Items) :-
    np_slots(R, Count, NP),
    append(NP, Slots, All),
    lay(All, Words, I, Items).

np_slots(R, Count, NP) :-
    length(Adjectives, Count),
    maplist(=(adjective(R)), Adjectives),
    append(Adjectives, [noun(R)], Bare),
    member(NP, [Bare, [determiner(R) | Bare]]).

fill_slot(word(W), W, _, skip).
fill_slot(be(R), was, _, be(R, singular)).
fill_slot(be(R), were, _, be(R, plural)).
fill_slot(verb(Form, Frame, R), W, I, R-verb(I, W, L)) :- lex(W, verb(L, Form, Frame)).
fill_slot(determiner(R), W, I, R-det(I, W, T)) :- lex(W, determiner(T)).
fill_slot(adjective(R), W, I, R-adj(I, W, L)) :- lex(W, adjective(L)).
fill_slot(noun(R), W, I, R-noun(I, W, L, N, C)) :- lex(W, noun(L, N, C)).

agreeing(Items) :-
    forall(member(be(R, Number), Items), memberchk(R-noun(_, _, _, Number, _), Items)),
    forall(member(R-noun(_, _, _, N, C), Items),
           (   memberchk(R-det(_, Det, _), Items) -> fits(Det, N-C) ; fits(none, N-C) )).

fits(the, _).
fits(a, singular-count).
fits(some, NC) :- memberchk(NC, [plural-count, singular-mass]).
fits(none, NC) :- memberchk(NC, [plural-count, singular-mass]).

% The slot rows, worked out once as row(Kind, Name, Least, Named, Slots). A
% sentence needs at least Least words and all the Named ones, which rules
% most rows out before they are laid.
:- dynamic row/5.
:- forall(( Kind = accepted, pattern(Name, Slots) ; Kind = refused, refused(Name, Slots) ),
          ( length(Slots, Least),
            findall(W, member(word(W), Slots), Named),
            assertz(row(Kind, Name, Least, Named, Slots)) )).

% lay_row(+Kind, +Words, -Name, -Items): one way to lay a row, with agreement.
lay_row(Kind, Words, Name, Items) :-
    length(Words, Length),
    row(Kind, Name, Least, Named, Slots),
    Least =< Length,
    subset(Named, Words),
    lay(Slots, Words, 0, Items),
    agreeing(Items).

% brute_force(+Words, -Trees, -Status): all derivations, sorted, repeats kept.
brute_force(Words, Trees, Status) :-
    findall(Tree,
            ( lay_row(accepted, Words, Pattern, Items), items_tree(Pattern, Items, Tree) ),
            Unsorted),
    msort(Unsorted, Trees),
    (   lay_row(refused, Words, Name, _)
    ->  Status = unsupported(Name)
    ;   Trees == [] -> Status = no_parse
    ;   Status = complete
    ).

items_tree(Pattern, Items, Tree) :-
    memberchk(v-V, Items),
    gather(a, Items, A),
    (   Pattern == motion -> gather(d, Items, D), Tree = motion(V, A, D)
    ;   Pattern == motion_purpose
    ->  gather(d, Items, D), gather(g, Items, G), memberchk(v2-V2, Items),
        Tree = motion_purpose(V, A, D, intended(V2, A, G))
    ;   gather(p, Items, P), Tree =.. [Pattern, V, A, P]
    ).

gather(R, Items, np(Det, Adjectives, noun(I, W, L))) :-
    memberchk(R-noun(I, W, L, _, _), Items),
    findall(adj(K, S, A), member(R-adj(K, S, A), Items), Adjectives),
    (   memberchk(R-det(J, DW, T), Items) -> Det = det(J, DW, T) ; Det = none ).

% ---------------------------------------------------------------------------
% Sentences to run it on
% ---------------------------------------------------------------------------

% Every sentence of 1 to 5 words over a small vocabulary. The first has the
% most ambiguous words, the second reaches the refused constructions.
short_sentences(Vocabulary, Sentences) :-
    vocabulary(Vocabulary, Choice),
    findall(Words,
            ( between(1, 5, N), length(Words, N),
              maplist(one_from(Choice), Words) ),
            Sentences).

one_from(Choice, Word) :- member(Word, Choice).

vocabulary(ambiguous, [the, giant, saw, cut, wood, sheep, axes]).
vocabulary(refused, [cats, cut, were, to, went, and, '.']).

% Sentences made from the patterns (or the refused ones) and the whole word
% table. A third of them have one word replaced, dropped or repeated.
random_sentences(Kind, Count, Sentences) :-
    set_random(seed(11)),
    (   Kind == accepted
    ->  findall(P-S, pattern(P, S), Pairs)
    ;   findall(P-S, refused(P, S), Pairs)
    ),
    pairs_keys(Pairs, Keys),
    sort(Keys, Names),
    findall(Slots, ( member(P, Names), findall(S, member(P-S, Pairs), Slots) ), ByName),
    length(Sentences, Count),
    maplist(random_sentence(ByName), Sentences).

random_sentence(ByName, Words) :-
    repeat,
    random_member(Choices, ByName),
    random_member(Slots, Choices),
    maplist(random_words, Slots, Parts),
    append(Parts, Words0),
    ( maybe(0.33) -> disturb(Words0, Words) ; Words = Words0 ),
    length(Words, Length),
    Length =< 16,
    !.

% Noun phrases agree, so that most sentences are close to valid ones.
random_words(rest, [W]) :- !, any_word(W).
random_words(Slot, Words) :-
    (   Slot = np(R) -> random_between(0, 2, Count)
    ;   Slot = long_np(R) -> random_between(3, 5, Count)
    ),
    !,
    findall(NP, np_slots(R, Count, NP), NPs),
    repeat,
    random_member(NP, NPs),
    maplist(random_word, NP, Words),
    lay(NP, Words, 0, Items),
    agreeing(Items),
    !.
random_words(Slot, [Word]) :- random_word(Slot, Word).

random_word(Slot, Word) :-
    findall(W, ( table_word(W), once(fill_slot(Slot, W, 0, _)) ), Ws),
    random_member(Word, Ws).

table_word(W) :- setof(X, C^lex(X, C), Xs), member(W, Xs).
any_word(W) :- findall(X, table_word(X), Xs), random_member(W, Xs).

disturb(Words0, Words) :-
    length(Words0, Length),
    random_between(1, Length, At),
    nth1(At, Words0, Word, Rest),
    random_member(How, [drop, repeat, replace]),
    (   How == drop    -> Words = Rest
    ;   How == repeat  -> nth1(At, Words, Word, Words0)
    ;   any_word(New), nth1(At, Words, New, Rest)
    ).

% Every sentence must get the brute-force trees, counts and exact status.
% Statuses counts how often each one came up.
check_against_brute_force(Sentences, Statuses) :-
    maplist(check_one, Sentences, All),
    msort(All, Sorted),
    clumped(Sorted, Statuses).

check_one(Words, Status) :-
    atomic_list_concat(Words, ' ', Text),
    ( append(Start, ['.'], Words) -> Read = Start ; Read = Words ),
    brute_force(Read, Trees, Status),
    length(Trees, Derivations),
    sort(Trees, Distinct),
    length(Distinct, Found),
    parse_sentence(Text, [max_parses(1000)], Result),
    (   Result = result(Status, none, counts(Found, Derivations), Parses),
        findall(T, member(parse(_, T, _), Parses), Got),
        length(Got, Found),
        sort(Got, Distinct)
    ->  true
    ;   format(user_error, "~w: want ~q ~q~n got ~q~n", [Text, Status, Trees, Result]),
        fail
    ).

% The two readings of the grammar must give the same derivations in the same
% order, and name the same unsupported constructions.
check_two_forms(Sentences) :-
    indexed_answers(Sentences, Answers),
    length(Sentences, N),
    length(Answers, N),
    maplist(same_as_dcg, Sentences, Answers).

same_as_dcg(Tokens, answer(Trees, Names)) :-
    findall(T, phrase(sentence(T), Tokens), WantTrees),
    findall(U, phrase(unsupported(U), Tokens), WantNames),
    (   Trees-Names == WantTrees-WantNames
    ->  true
    ;   format(user_error, "~q~n dcg ~q~n indexed ~q~n",
               [Tokens, WantTrees-WantNames, Trees-Names]),
        fail
    ).

classified(Words, Tokens) :-
    atomic_list_concat(Words, ' ', Text),
    tokenize(Text, Tokens0),
    classify(Tokens0, [], Tokens).

% ---------------------------------------------------------------------------

:- begin_tests(fixtures).

test(every_fixture_is_present_once) :-
    findall(Id, fixture(Id, _, _, _, _), Ids),
    length(Ids, Count),
    fixture_count(Want),
    assertion(Count == Want),
    sort(Ids, Distinct),
    assertion(same_length(Ids, Distinct)).

test(result, [forall(fixture(Id, _, Input, Options, Expected)), nondet]) :-
    expected_result(Expected, Want),
    parse_fixture(Input, Options, Got),
    assertion(Id-Got == Id-Want).

test(full_output, [forall(full_facts(Id, Want)), nondet]) :-
    fixture(Id, _, Input, Options, _),
    parse_fixture(Input, Options, result(complete, _, _, Parses)),
    findall(Facts, member(parse(_, _, Facts), Parses), Got),
    assertion(Got == Want).

test(leaves_no_choice_point) :-
    parse_sentence("The giant saw cut wood.", _).

test(every_status_is_covered) :-
    findall(Name, ( fixture(_, _, _, _, expect(S, _, _, _)),
                    ( S = unsupported(Name) -> true ; functor(S, F, _), Name = F ) ), Names0),
    sort(Names0, Names),
    findall(Name, grammar_rule((unsupported(Name) --> _)), Rules0),
    sort([complete, incomplete, invalid_candidate, malformed, no_parse, oov | Rules0], Want),
    assertion(Names == Want).

:- end_tests(fixtures).

:- begin_tests(meaning).

roles(Text, Roles) :-
    parse_sentence(Text, result(complete, _, counts(1, 1), [parse(_, _, Facts)])),
    findall(Role-Lemma, ( member(role(_, e1, Role, X), Facts),
                          member(entity(_, X, Lemma), Facts) ), Roles).

test(active_and_passive_agree) :-
    roles("The cat chased the dog.", R1),
    roles("The dog was chased by the cat.", R2),
    roles("The dog chased the cat.", R3),
    assertion(R1 == [agent-cat, theme-dog]),
    assertion(R2 == R1),
    assertion(R3 == [agent-dog, theme-cat]).

% The case that per-phrase counts get wrong (proposal, 5.1): "the giant saw"
% is a possible agent and "cut wood" a possible theme, in different parses.
test(agent_and_theme_never_together) :-
    parse_sentence("The giant saw cut wood.", result(complete, _, _, Parses)),
    Agent = has(agent, span(0, 3)),
    Theme = has(theme, span(3, 5)),
    parses_with([Agent], Parses, NA),
    parses_with([Theme], Parses, NT),
    parses_with([Agent, Theme], Parses, NBoth),
    assertion([NA, NT, NBoth] == [1, 1, 0]).

parses_with(Conditions, Parses, N) :-
    findall(H, ( member(parse(H, _, Facts), Parses),
                 forall(member(has(Role, Span), Conditions),
                        ( member(role(H, e1, Role, X), Facts),
                          memberchk(np(H, X, Span, _, _), Facts) )) ), Hs),
    length(Hs, N).

test(purpose_shares_the_agent_and_is_not_asserted) :-
    parse_sentence("The cool cat went to the store to buy some smokes.",
                   result(complete, _, _, [parse(_, _, Facts)])),
    memberchk(role(h1, e1, agent, X), Facts),
    assertion(memberchk(role(h1, e2, agent, X), Facts)),
    findall(M, member(event(_, _, buy, M), Facts), Modes),
    assertion(Modes == [intended]).

% h1, x1 and e1 start again in every sentence. Two sentences in one table
% need a key, or the agent of one is read as the agent of the other.
test(sentences_in_one_table_need_a_key) :-
    parse_sentence("The cat chased the dog.", R1),
    parse_sentence("The giant saw the axe.", R2),
    keyed_facts(s1, R1, Rows1),
    keyed_facts(s2, R2, Rows2),
    append(Rows1, Rows2, Rows),
    findall(Verb-Agent,
            ( member(fact(K, event(H, E, Verb, _)), Rows),
              member(fact(K, role(H, E, agent, X)), Rows),
              member(fact(K, entity(H, X, Agent)), Rows) ),
            WithKey),
    assertion(WithKey == [chase-cat, see-giant]),
    findall(Verb-Agent,
            ( member(fact(_, event(H, E, Verb, _)), Rows),
              member(fact(_, role(H, E, agent, X)), Rows),
              member(fact(_, entity(H, X, Agent)), Rows) ),
            WithoutKey),
    assertion(memberchk(chase-giant, WithoutKey)).

:- end_tests(meaning).

:- begin_tests(words).

test(table_rows_are_valid) :-
    findall(W-C, ( lex(W, C), \+ valid_class(C) ), Bad),
    assertion(Bad == []),
    findall(W-C, lex(W, C), Rows),
    sort(Rows, Distinct),
    assertion(same_length(Rows, Distinct)).

test(held_out_words_are_not_in_the_table) :-
    held_out_words(Rows),
    findall(W, ( member(lex(W, _), Rows), lex(W, _) ), Shared),
    assertion(Shared == []).

% Give every adjective, noun and verb a made-up spelling and lemma. The
% trees must be the same after the names are put back.
test(words_do_not_matter_only_classes_do) :-
    findall(lex(NewW, NewC),
            ( lex(W, C), content_class(C, NewC), atom_concat(zz_, W, NewW0),
              atomic_list_concat(Parts, '_', NewW0), atomic_list_concat(Parts, NewW) ),
            Rows),
    forall(( fixture(_, _, Input, [], expect(_, _, _, Readings)), Readings \== [] ),
           ( tokenize(Input, Tokens0),
             maplist(rename_token, Tokens0, Tokens1),
             parse_sentence(tokens(Tokens0), result(S, D, C, P0)),
             parse_sentence(tokens(Tokens1), [extra_words(Rows)], result(S1, D1, C1, P1)),
             assertion(s(S1, D1, C1) == s(S, D, C)),
             rename_back(P1, P2),
             assertion(P2 == P0) )).

content_class(adjective(L), adjective(N)) :- atom_concat(zz, L, N).
content_class(noun(L, A, B), noun(N, A, B)) :- atom_concat(zz, L, N).
content_class(verb(L, A, B), verb(N, A, B)) :- atom_concat(zz, L, N).

rename_token(token(I, W, S), token(I, N, S)) :-
    ( lex(W, C), content_class(C, _) -> atom_concat(zz, W, N) ; N = W ).

rename_back(Term, Back) :-
    (   atom(Term), atom_concat(zz, W, Term) -> Back = W
    ;   compound(Term) -> Term =.. [F | As], maplist(rename_back, As, Bs), Back =.. [F | Bs]
    ;   Back = Term
    ).

test(tokens_point_back_to_the_text) :-
    Text = "  The Cat's dog,ran.",
    tokenize(Text, Tokens),
    assertion(Tokens == [token(0, the, span(2, 5)), token(1, 'cat\'s', span(6, 11)),
                         token(2, dog, span(12, 15)), token(3, ',', span(15, 16)),
                         token(4, ran, span(16, 19))]).

test(bad_option_is_an_error, [throws(error(type_error(lex_row, cat), _))]) :-
    parse_sentence("The cat chased the dog.", [extra_words([cat])], _).

test(unbound_and_partial_input_is_malformed) :-
    parse_sentence(_, R1),
    parse_sentence(tokens([token(0, a, span(0, 1)) | _]), R2),
    parse_sentence(tokens([_]), R3),
    assertion(R1 == result(malformed, input, none, [])),
    assertion(R2 == result(malformed, input, none, [])),
    assertion(R3 == result(malformed, token(0), none, [])).

:- end_tests(words).

:- begin_tests(brute_force).

test(all_short_sentences, [forall(member(V-Count, [ambiguous-19607, refused-19607]))]) :-
    short_sentences(V, Sentences),
    length(Sentences, Length),
    assertion(Length == Count),
    check_against_brute_force(Sentences, Statuses),
    assertion(memberchk(complete-_, Statuses)),
    assertion(memberchk(no_parse-_, Statuses)).

test(random_sentences) :-
    random_sentences(accepted, 1500, Sentences),
    check_against_brute_force(Sentences, Statuses),
    memberchk(complete-N, Statuses),
    assertion(N > 500).

test(random_refused_sentences) :-
    random_sentences(refused, 1500, Sentences),
    check_against_brute_force(Sentences, Statuses),
    forall(refused(Name, _),
           ( memberchk(unsupported(Name)-N, Statuses), assertion(N > 20) )).

:- end_tests(brute_force).

% Each name against its own example in the README's tables.
example(transitive, "The cat chased the dog.").
example(passive, "The dog was chased by the cat.").
example(motion, "The cool cat went to the store.").
example(motion_purpose, "The cool cat went to the store to buy some smokes.").
example(second_sentence, "The cat chased the dog. The dog chased the cat.").
example(negation, "The cat did not chase the dog.").
example(coordination, "The cat and the dog chased the sheep.").
example(relative_clause, "The cat that chased the dog went to the store.").
example(with_phrase, "The cat saw the dog with the light.").
example(agentless_passive, "The dog was chased.").
example(second_destination, "The cat went to the store to the dog.").
example(second_purpose, "The cat went to the store to buy some smokes to see the dog.").
example(purpose_without_destination, "The cat went to cut wood.").
example(purpose_without_motion, "The cat chased the dog to see the store.").
example(too_many_adjectives, "The cool big old cat chased the dog.").

:- begin_tests(rules_left_out).

test(every_name_has_an_example) :-
    findall(N, rule_name(N, _), Names),
    findall(N, example(N, _), Examples),
    assertion(Names == Examples).

test(full_grammar, [forall(example(Name, Text)), nondet]) :-
    rule_name(Name, Kind),
    parse_sentence(Text, result(Status, _, _, _)),
    ( Kind == pattern -> assertion(Status == complete) ; assertion(Status == unsupported(Name)) ).

test(without_the_rule, [forall(example(Name, Text)), nondet]) :-
    parse_sentence(Text, [without([Name])], result(Status, _, _, _)),
    ( Name == purpose_without_destination -> assertion(Status == complete)   % the silent kind
    ; assertion(Status == no_parse)
    ).

% Some refusals are written as a pattern with more after it, so the patterns
% behind them stay.
test(the_others_can_go, [forall(example(Name, Text)), nondet]) :-
    parse_sentence(Text, Full),
    findall(N, ( rule_name(N, _),
                 \+ memberchk(N, [Name, transitive, motion, motion_purpose]) ), Others),
    parse_sentence(Text, [without(Others)], Result),
    assertion(Result == Full).

test(unknown_name, [throws(error(domain_error(grammar_rule_name, past), _))]) :-
    parse_sentence("The cat chased the dog.", [without([past])], _).

% Also where the sentence is stopped before any rule is used.
test(wrong_options_on_stopped_input,
     [forall(( member(Text, ["the cat ran zyx", "", 7]),
               member(Options-Error, [[without([past])]-grammar_rule_name,
                                      [without([passive]), rules(bounded_grammar_rules)]-rules_or_without]) )),
      throws(error(domain_error(Error, _), _))]) :-
    parse_sentence(Text, Options, _).

test(stopped_input_is_the_same_without_rules,
     [forall(member(Text, ["the cat ran zyx", 7, "cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat"]))]) :-
    parse_sentence(Text, Full),
    parse_sentence(Text, [without([passive, refusals])], Result),
    assertion(Result == Full).

test(identity) :-
    grammar_identity([], I0), assertion(I0 == full),
    grammar_identity([without([])], I1), assertion(I1 == full),
    grammar_identity([rules(bounded_grammar_rules)], I2), assertion(I2 == full),
    grammar_identity([without([negation, transitive, negation])], I3),
    assertion(I3.without == [negation, transitive]),
    assertion(I3.patterns == [passive, motion, motion_purpose]),
    assertion(\+ memberchk(negation, I3.refusals)),
    grammar_identity([without([transitive])], I4),
    assertion(I3.sha256 \== I4.sha256).

test(no_pattern_left, [throws(error(domain_error(grammar_with_a_pattern, _), _))]) :-
    parse_sentence("The cat chased the dog.",
                   [without([transitive, passive, motion, motion_purpose])], _).

:- end_tests(rules_left_out).

:- begin_tests(indexed_form).

test(same_answers_on_the_fixtures) :-
    findall(Tokens,
            ( fixture(_, _, Input, Options0, expect(_, _, Derivations, _)),
              Derivations \== none,
              fixture_options(Options0, Options),
              ( member(extra_words(Extra), Options) -> true ; Extra = [] ),
              tokenize(Input, Tokens0),
              classify(Tokens0, Extra, Tokens)
            ),
            Sentences),
    length(Sentences, Count),
    assertion(Count > 70),
    check_two_forms(Sentences).

test(same_answers_on_the_other_sentences) :-
    short_sentences(ambiguous, Short1),
    short_sentences(refused, Short2),
    random_sentences(accepted, 1500, Random1),
    random_sentences(refused, 1500, Random2),
    append([Short1, Short2, Random1, Random2], All),
    maplist(classified, All, Sentences),
    check_two_forms(Sentences).

test(rows_are_removed_afterwards) :-
    indexed_answers([], []),
    assertion(\+ indexed_grammar:tok(_, _)),
    assertion(\+ indexed_grammar:next(_, _)),
    assertion(\+ indexed_grammar:end_row(_)).

test(noun_phrase_clause) :-
    once(( grammar_rule(Rule), Rule = (np(_, _) --> _) )),
    indexed_clause(Rule, Clause),
    assertion(Clause =@= ( np(I, L, np(D, As, N), Num) :-
                               determiner(I, J, D), adjectives(J, K, As),
                               noun(K, L, N, Num, C), agrees(D, Num, C) )).

test(only_the_word_rule_reads_a_token) :-
    findall(Head, ( grammar_rule((Head --> Body)), sub_term(T, Body),
                          nonvar(T), T = [_] ), Heads),
    assertion(Heads = [word(_, _, _)]).

test(refused, [forall(member(Body, [!, \+ rest, (rest ; rest), (rest -> rest),
                                    {write(x)}, [a, b], "text", call(foo), missing])),
               throws(error(domain_error(indexed_grammar_body, _), _))]) :-
    indexed_clause((s --> Body), _).

test(refused_pushback, [throws(error(domain_error(indexed_grammar_head, _), _))]) :-
    indexed_clause((s, [a] --> rest), _).

:- end_tests(indexed_form).
